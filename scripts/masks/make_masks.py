#!/usr/bin/env python
"""Model-independent change / one-image cloud mask per LR-HR pair on the LR grid (codes 0 usable, 1 nodata, 2 change,
3 cloud in one image, 4 ring). Usage: python scripts/masks/make_masks.py --folder <raw folder> --out <dir> --k 3"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import rasterio  # noqa: E402

from pair_check import auto_pairs, phase_corr, zcomposite  # noqa: E402
from rs_common import md_table, stretch  # noqa: E402
from sr_pairs import (align_hr_to_lr, dilate, estimate_global_shift, load_pair_on_lr_grid,  # noqa: E402
                      remove_small)

def _gauss_fft(x, sigma):
    """Gaussian blur of a 2-D float array (zeros outside) via FFT with 3*sigma zero padding."""
    r = int(np.ceil(3 * sigma)) + 1
    h, w = x.shape
    H, W = h + 2 * r, w + 2 * r
    H2, W2 = [int(2 ** np.ceil(np.log2(n))) if n < 4096 else int(np.ceil(n / 512) * 512) for n in (H, W)]
    p = np.zeros((H2, W2), np.float32)
    p[r:r + h, r:r + w] = x
    fy = np.fft.fftfreq(H2)[:, None]
    fx = np.fft.rfftfreq(W2)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fy ** 2 + fx ** 2)).astype(np.float32)
    o = np.fft.irfft2(np.fft.rfft2(p) * g, s=(H2, W2))
    return o[r:r + h, r:r + w].astype(np.float32)


def gauss_blur(img, sigma):
    """Gaussian blur of (C,H,W) or (H,W), NaN-aware normalisation (numpy FFT, exact Gaussian)."""
    if sigma <= 0:
        return img
    squeeze = img.ndim == 2
    img3 = img[None] if squeeze else img
    out = np.empty(img3.shape, np.float32)
    for b in range(img3.shape[0]):
        fin = np.isfinite(img3[b])
        x = _gauss_fft(np.where(fin, img3[b], 0).astype(np.float32), sigma)
        if b > 0 and np.array_equal(fin, prev_fin):
            v = prev_v
        else:
            v = _gauss_fft(fin.astype(np.float32), sigma)
        prev_fin, prev_v = fin, v
        o = x / np.maximum(v, 1e-6)
        o[~fin] = np.nan
        out[b] = o
    return out[0] if squeeze else out


def dilate_sq(m, r):
    """Square (Chebyshev) dilation by r px via a box sum - fast for any r."""
    if r <= 0:
        return m.copy()
    return box_mean(m.astype(np.float32), r) > 0.5


VERSION = "v2.1"
CODES = {0: "usable", 1: "nodata", 2: "change", 3: "cloud_one_image", 4: "dilation_ring"}


def box_mean(x, r):
    """Sum over a (2r+1)^2 window via cumulative sums (zero padding)."""
    k = 2 * r + 1
    p = np.pad(x, ((r + 1, r), (r + 1, r)), mode="constant")
    c = p.cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def local_std(img, valid, win):
    r = win // 2
    x = np.where(valid, np.nan_to_num(img), 0).astype(np.float64)
    n = box_mean(valid.astype(np.float64), r)
    m1 = box_mean(x, r) / np.maximum(n, 1e-6)
    m2 = box_mean(x * x, r) / np.maximum(n, 1e-6)
    return np.sqrt(np.maximum(m2 - m1 * m1, 0)).astype(np.float32)


def _bandpass(x, valid, s_lo):
    """x minus its large-scale (sigma s_lo) background; invalid -> NaN."""
    y = np.where(valid, x, np.nan).astype(np.float32)
    return y - gauss_blur(y, s_lo)


def match_blur(lr, hrd, valid, sigmas=(0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0), s_lo=8.0, win=1024, n_win=4, rng=None):
    """Extra Gaussian sigma (LR px) for HR_down so that its fine detail matches the blurrier LR.
    Criterion: mean over bands of the Pearson correlation between band-passed LR and band-passed
    blur(HR_down, sigma) on valid pixels (the LR itself is never blurred). Returns (sigma, scores)."""
    rng = rng or np.random.default_rng(0)
    C = min(lr.shape[0], hrd.shape[0])
    # evaluate on up to n_win windows of win x win px: >=90% valid, highest LR texture (port / land)
    h, w = valid.shape
    win = min(win, h, w)
    cands = []
    for y0 in range(0, h - win + 1, win):
        for x0 in range(0, w - win + 1, win):
            sl = (slice(y0, y0 + win), slice(x0, x0 + win))
            if valid[sl].mean() >= 0.9:
                cands.append((float(np.nanstd(lr[0][sl])), sl))
    if not cands:
        cands = [(0.0, (slice(0, h), slice(0, w)))]
    cands.sort(key=lambda t: -t[0])
    wins = [sl for _, sl in cands[:n_win]]
    lbp, hw_ = [], []
    for sl in wins:
        vv = valid[sl].copy()
        vv[:12], vv[-12:], vv[:, :12], vv[:, -12:] = False, False, False, False
        lbp.append([_bandpass(lr[b][sl], valid[sl], s_lo)[vv] for b in range(C)])
        hw_.append((np.where(valid[sl], hrd[:C][(slice(None),) + sl], np.nan), valid[sl], vv))
    scores = {}
    for s in sigmas:
        cs = []
        for (hwin, vw, vv), lb in zip(hw_, lbp):
            hb = gauss_blur(hwin, s) if s > 0 else hwin
            for b in range(C):
                hbp = _bandpass(hb[b], vw, s_lo)[vv]
                ok = np.isfinite(hbp) & np.isfinite(lb[b])
                cs.append(float(np.corrcoef(lb[b][ok], hbp[ok])[0, 1]) if ok.sum() > 100 else np.nan)
        scores[str(s)] = float(np.nanmean(cs))
    best = max(scores, key=lambda k_: scores[k_] if np.isfinite(scores[k_]) else -9)
    return float(best), scores


def quantile_map(src, dst, fit, n_q=1000, n_max=3_000_000, seed=0):
    """Per band monotone mapping of src values onto the dst distribution, fitted on pixels 'fit'
    (rank / histogram matching). Handles any monotone radiometric difference (gain, offset, gamma,
    saturation) without assuming linearity. Values outside the fitted range are clamped."""
    q = np.linspace(0.05, 99.95, n_q)
    out = np.full(src.shape, np.nan, np.float32)
    idx = np.flatnonzero(fit)
    if idx.size > n_max:
        idx = np.random.default_rng(seed).choice(idx, n_max, replace=False)
    for b in range(src.shape[0]):
        xs = np.percentile(src[b].ravel()[idx], q)
        ys = np.percentile(dst[b].ravel()[idx], q)
        xs = xs + np.arange(n_q) * 1e-6 * max(1.0, float(np.abs(xs).max()))  # strictly increasing
        out[b] = np.interp(src[b], xs, ys).astype(np.float32)
    out[:, ~np.isfinite(src).all(axis=0)] = np.nan
    return out


def residual_map(lr, pred, valid, fit, tex_win=5, tex_alpha=1.0, shift_tol=1):
    """Normalised residual z_b = (LR - pred - med) / sqrt(MAD^2 + (alpha * T)^2), in LR units.
    MAD = robust scale of the residual on 'fit' pixels; T = min(local std LR, local std pred) in a
    tex_win window: structure present in BOTH images (edges, roofs) is tolerated, structure present
    in only one image (ship came/left, cloud) is not.
    shift_tol (LR px): rmax = min over integer shifts |dx|,|dy| <= shift_tol of max_b |z_b|, so local
    misregistration / relief displacement of tall structures (tanks, cranes) up to shift_tol LR px is
    not called change (patch registration corrects it later). A ship that is in one image only
    has no match within the window and stays flagged.
    Returns (rmax, scales, z at zero shift [signed, used by the cloud rule])."""
    C = pred.shape[0]
    z0 = np.zeros((C,) + valid.shape, np.float32)
    meds, scales, lstd = [], [], []
    for b in range(C):
        res = lr[b] - pred[b]
        rv = res[fit]
        if rv.size > 3_000_000:
            rv = rv[:: rv.size // 3_000_000]
        med = float(np.median(rv))
        gmad = float(np.median(np.abs(rv - med))) * 1.4826 + 1e-6
        meds.append(med)
        scales.append(gmad)
        lstd.append((local_std(lr[b], valid, tex_win), local_std(pred[b], valid, tex_win)))
        z0[b] = (res - med) / np.sqrt(gmad ** 2 + (tex_alpha * np.minimum(*lstd[b])) ** 2)
    z0[:, ~valid] = 0
    rmax = np.abs(z0).max(axis=0)
    for dy in range(-shift_tol, shift_tol + 1):
        for dx in range(-shift_tol, shift_tol + 1):
            if dx == 0 and dy == 0:
                continue
            m = np.zeros(valid.shape, np.float32)
            for b in range(C):
                ps = np.roll(pred[b], (dy, dx), axis=(0, 1))
                ts = np.roll(lstd[b][1], (dy, dx), axis=(0, 1))
                zb = (lr[b] - ps - meds[b]) / np.sqrt(scales[b] ** 2 + (tex_alpha * np.minimum(lstd[b][0], ts)) ** 2)
                np.maximum(m, np.abs(np.nan_to_num(zb, nan=np.inf)), out=m)
            np.minimum(rmax, m, out=rmax)
    rmax[~valid] = 0
    return rmax, scales, z0


def one_image_clouds(z, valid, z_thr=4.0, min_region=400):
    """Large regions much brighter in ONE image than the other in EVERY band (cloud / haze is bright
    and spectrally flat). z = signed per-band normalised residual LR - mapped(HR_down) from
    residual_map. LR-only bright: min_b z_b > z_thr; HR-only bright: max_b z_b < -z_thr.
    Regions < min_region LR px (400 px = 0.36 ha) are dropped. Bright roofs, tanks and berthed
    ships are bright in both images, so their residual is small and they are not called cloud.
    A very large ship present in one image only can also pass; it is masked either way."""
    lr_only = remove_small((z.min(axis=0) > z_thr) & valid, min_region)
    hr_only = remove_small((z.max(axis=0) < -z_thr) & valid, min_region)
    return lr_only, hr_only


def tile_shifts(lr, hrd, valid, tiles, lr_px, max_shift=15):
    A = zcomposite(np.nan_to_num(lr), valid)
    B = zcomposite(np.nan_to_num(hrd), valid)
    h, w = valid.shape
    th, tw = h // tiles, w // tiles
    rows = []
    for i in range(tiles):
        for j in range(tiles):
            sl = (slice(i * th, (i + 1) * th), slice(j * tw, (j + 1) * tw))
            vf = float(valid[sl].mean())
            row = {"tile": f"r{i}c{j}", "valid_fraction": vf}
            if vf >= 0.5 and A[sl][valid[sl]].std() > 0.05:
                dx, dy, _, psr = phase_corr(A[sl], B[sl], valid[sl], max_shift)
                row.update(east_m=dx * lr_px[0], north_m=-dy * lr_px[1], psr=psr)
            else:
                row["skipped"] = "<50% usable / no texture"
            rows.append(row)
    return rows


def overlay_png(path, lr, hrd, code, title, max_dim=1600):
    h, w = code.shape
    f = max(1, int(np.ceil(max(h, w) / max_dim)))
    sl = (slice(None, None, f), slice(None, None, f))
    valid_lr = np.isfinite(lr).all(axis=0)
    valid_hr = np.isfinite(hrd).all(axis=0)
    A = zcomposite(np.nan_to_num(lr), valid_lr)[sl]
    B = zcomposite(np.nan_to_num(hrd), valid_hr)[sl]
    A[~valid_lr[sl]] = np.nan
    B[~valid_hr[sl]] = np.nan
    a, _, _ = stretch(A)
    b, _, _ = stretch(B)
    c = code[sl]
    col = np.dstack([np.nan_to_num(a)] * 3)
    colors = {2: (1, 0.1, 0.1), 3: (0.1, 0.6, 1), 4: (1, 0.85, 0.1), 1: (1, 0, 1)}
    for k_, rgb in colors.items():
        m = c == k_
        col[m] = 0.45 * col[m] + 0.55 * np.array(rgb)
    fig, axes = plt.subplots(1, 3, figsize=(15, 15 * (c.shape[0] / c.shape[1]) / 3 + 1.2))
    for ax, img, t in ((axes[0], a, "LR (z-composite)"), (axes[1], b, "HR avg to 3 m, shifted (z-composite)"),
                       (axes[2], col, "LR + mask: red=change, blue=cloud (one image), yellow=ring, magenta=nodata")):
        ax.imshow(img if img.ndim == 3 else np.nan_to_num(img), cmap=None if img.ndim == 3 else "gray",
                  interpolation="nearest")
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    path = Path(path)
    try:
        fig.savefig(path, dpi=110)
    except OSError as e:  # e.g. old PNG still open in a Windows viewer (WSL /mnt/d returns EINVAL)
        alt = path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}.png")
        print(f"    [warn] cannot write {path.name} ({e}); writing {alt.name} instead")
        try:
            fig.savefig(alt, dpi=110)
        except OSError as e2:
            print(f"    [warn] overlay not written ({e2}); mask .tif is unaffected")
    plt.close(fig)


def mask_pair(lr_path, hr_path, out, k=3.0, dil=2, min_region=4, tiles=3, smooth=1.0, tex_win=5, tex_alpha=1.0,
              cloud_z=4.0, cloud_min_region=400, cloud_dilate=5, blur_sigma=None, passes=4, shift_tol=1):
    t0 = time.time()
    rng = np.random.default_rng(0)
    P = load_pair_on_lr_grid(lr_path, hr_path)
    rep = {"lr_file": str(lr_path), "hr_file": str(hr_path), "version": VERSION,
           "params": dict(k=k, dilate=dil, min_region=min_region, smooth=smooth, tex_win=tex_win, tex_alpha=tex_alpha,
                          cloud_z=cloud_z, cloud_min_region=cloud_min_region, cloud_dilate=cloud_dilate,
                          blur_sigma=blur_sigma, passes=passes, shift_tol=shift_tol)}
    rep["tile_shifts_unmasked"] = tile_shifts(P["lr"], P["hrd"], P["both"], tiles, P["lr_px"])
    dx, dy, psr = estimate_global_shift(P)
    rep["global_shift"] = {"dx_lr_px": dx, "dy_lr_px": dy, "psr": psr, "applied": bool(psr >= 8)}
    if psr >= 8:
        P = align_hr_to_lr(P, dx, dy)
    lr, hrd, valid = P["lr"], P["hrd"], P["both"]
    C = min(lr.shape[0], hrd.shape[0])
    lr, hrd = lr[:C], hrd[:C]

    # 1. make HR_down as blurry as LR (LR is blurrier than HR area-averaged to 3 m)
    if blur_sigma is None:
        blur_sigma, scores = match_blur(lr, hrd, valid, rng=rng)
        rep["blur_match_scores"] = scores
    rep["blur_sigma_hr_extra"] = blur_sigma
    hb = gauss_blur(np.where(valid, hrd, np.nan), blur_sigma)
    lrs, hbs = gauss_blur(np.where(valid, lr, np.nan), smooth), gauss_blur(hb, smooth)

    # 2. iterate (max --passes): quantile-map HR_down -> LR radiometry, residual, clouds; each pass refits
    #    the mapping without the previous pass's change (dilated 2 px) and cloud (dilated 2x cloud_dilate)
    fit = valid
    rep["change_fraction_by_pass"] = []
    for it in range(passes):
        pred = quantile_map(hbs, lrs, fit)
        rmax, scales, z = residual_map(lrs, pred, valid, fit, tex_win, tex_alpha, shift_tol)
        cl_lr, cl_hr = one_image_clouds(z, valid, cloud_z, cloud_min_region)
        cloud = cl_lr | cl_hr
        flagged = (rmax > k) & valid
        rep["change_fraction_by_pass"].append(float(flagged.sum() / max(valid.sum(), 1)))
        new_fit = valid & ~dilate_sq(cloud, 2 * cloud_dilate) & ~dilate_sq(flagged, 2)
        if new_fit.sum() < 0.3 * valid.sum():  # too much flagged: keep the larger fit set
            rep["fit_set_note"] = f"pass {it + 1}: <30% of valid left for the fit, stopped refitting"
            break
        if it > 0 and np.mean(new_fit != fit) < 0.002:
            break
        fit = new_fit
    rep["residual_scale_mad_lr_dn"] = scales
    rep["fit_fraction_of_valid"] = float(fit.sum() / max(valid.sum(), 1))
    rep["change_fraction_by_k"] = {str(kk): float(((rmax > kk) & valid & ~cloud).sum() / max(valid.sum(), 1))
                                   for kk in (2.5, 3.0, 4.0, 5.0)}
    change = remove_small((rmax > k) & valid & ~cloud, min_region)

    cloud_d = dilate_sq(cloud, cloud_dilate) & valid
    core = change | cloud_d
    ring = dilate_sq(core, dil) & ~core & valid

    code = np.zeros(valid.shape, np.uint8)
    code[ring] = 4
    code[change] = 2
    code[cloud_d] = 3
    code[~valid] = 1
    nv = max(int(valid.sum()), 1)
    rep["fractions_of_valid"] = {"change": float((code == 2).sum() / nv), "cloud": float((code == 3).sum() / nv),
                                 "cloud_lr_only_core": float((cl_lr & valid).sum() / nv),
                                 "cloud_hr_only_core": float((cl_hr & valid).sum() / nv),
                                 "dilation_ring": float((code == 4).sum() / nv), "usable": float((code == 0).sum() / nv)}
    rep["nodata_fraction_of_grid"] = float((code == 1).mean())

    usable = code == 0
    rep["tile_shifts_masked"] = tile_shifts(lr, hrd, usable, tiles, P["lr_px"])

    name = Path(lr_path).stem
    prof = dict(driver="GTiff", height=code.shape[0], width=code.shape[1], count=1, dtype="uint8",
                crs=P["crs"], transform=P["transform"], compress="deflate", tiled=True,
                blockxsize=256, blockysize=256)
    with rasterio.open(out / f"{name}_mask.tif", "w", **prof) as ds:
        ds.write(code, 1)
        ds.update_tags(CODES=json.dumps(CODES), PARAMS=json.dumps(rep["params"]), SOURCE=f"make_masks.py {VERSION}")
    overlay_png(out / f"{name}_overlay.png", lr, hrd, code,
                f"{name}  {VERSION}  k={k}  shift tol={shift_tol} LR px  HR extra blur={blur_sigma} LR px  cloud z>{cloud_z}")
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def fmt_shift(t):
    return t.get("skipped") or f"{t['east_m']:+.1f} E / {t['north_m']:+.1f} N (PSR {t['psr']:.0f})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--out", default="masks")
    ap.add_argument("--k", type=float, default=3.0, help="threshold on the normalised residual")
    ap.add_argument("--dilate", type=int, default=2, help="ring around change/cloud (LR px)")
    ap.add_argument("--min-region", type=int, default=4, help="drop change regions smaller than this (LR px)")
    ap.add_argument("--tex-win", type=int, default=5, help="window (LR px) for the texture tolerance")
    ap.add_argument("--tex-alpha", type=float, default=1.0, help="weight of the texture tolerance (0 = off)")
    ap.add_argument("--smooth", type=float, default=1.0, help="Gaussian sigma (LR px) on both images before the residual")
    ap.add_argument("--blur-sigma", type=float, default=None, help="extra blur of HR_down in LR px (default: estimated per pair)")
    ap.add_argument("--cloud-z", type=float, default=4.0, help="robust brightness z for cloud candidates")
    ap.add_argument("--cloud-min-region", type=int, default=400, help="min cloud region (LR px); 400 px = 0.36 ha")
    ap.add_argument("--cloud-dilate", type=int, default=5, help="extra dilation of clouds (LR px)")
    ap.add_argument("--shift-tol", type=int, default=1, help="tolerate local misregistration up to this many LR px (0 = off, v2 behaviour)")
    ap.add_argument("--tiles", type=int, default=3)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs, _ = auto_pairs(a.folder)
    reps = []
    for lr_p, hr_p in pairs:
        print(f"\n[make_masks {VERSION}] {lr_p.name}")
        r = mask_pair(lr_p, hr_p, out, a.k, a.dilate, a.min_region, a.tiles, a.smooth, a.tex_win, a.tex_alpha,
                      a.cloud_z, a.cloud_min_region, a.cloud_dilate, a.blur_sigma, shift_tol=a.shift_tol)
        fr = r["fractions_of_valid"]
        print(f"    blur {r['blur_sigma_hr_extra']}  change {fr['change']*100:.2f}%  cloud {fr['cloud']*100:.2f}%  "
              f"ring {fr['dilation_ring']*100:.2f}%  usable {fr['usable']*100:.2f}%  ({r['seconds']} s)")
        reps.append(r)
    (out / "masks.json").write_text(json.dumps(reps, indent=2, default=str), encoding="utf-8")
    md = [f"# make_masks report ({VERSION})", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
          "Mask codes: 0 usable, 1 nodata, 2 change, 3 cloud in one image only, 4 dilation ring.", "",
          md_table(["Pair", "HR extra blur (LR px)", "change %", "cloud % (LR-only / HR-only core)", "ring %", "usable %",
                    "change% k=2.5 / 3 / 4 / 5", "global shift (LR px)"],
                   [[Path(r["lr_file"]).stem[:22], f"{r['blur_sigma_hr_extra']}",
                     f"{r['fractions_of_valid']['change']*100:.2f}",
                     f"{r['fractions_of_valid']['cloud']*100:.2f} ({r['fractions_of_valid']['cloud_lr_only_core']*100:.2f} / "
                     f"{r['fractions_of_valid']['cloud_hr_only_core']*100:.2f})",
                     f"{r['fractions_of_valid']['dilation_ring']*100:.2f}",
                     f"{r['fractions_of_valid']['usable']*100:.2f}",
                     " / ".join(f"{v*100:.1f}" for v in r["change_fraction_by_k"].values()),
                     f"{r['global_shift']['dx_lr_px']:+.2f}, {r['global_shift']['dy_lr_px']:+.2f}"] for r in reps]), "",
          "Blur-match scores (mean band-pass correlation LR vs blur(HR_down, sigma)):", ""]
    for r in reps:
        if "blur_match_scores" in r:
            md.append(f"- {Path(r['lr_file']).stem[:22]}: " + ", ".join(f"s={k_}: {v:.3f}" for k_, v in r["blur_match_scores"].items()))
    md.append("")
    for r in reps:
        md += [f"## {Path(r['lr_file']).name}", "",
               "Tile shifts HR vs LR: unmasked (before global correction) vs masked residual (after global correction).", "",
               md_table(["Tile", "unmasked", "masked residual"],
                        [[u["tile"], fmt_shift(u), fmt_shift(m)] for u, m in zip(r["tile_shifts_unmasked"], r["tile_shifts_masked"])]),
               ""]
    (out / "masks_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote {out / 'masks_report.md'}")


if __name__ == "__main__":
    main()
