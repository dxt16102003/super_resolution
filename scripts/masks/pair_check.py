#!/usr/bin/env python
"""Geometry helpers for an LR (3 m) / HR (0.5 m) pair used by make_masks.py: auto-pairing, z-score composite, phase
correlation (dx > 0: feature further east in HR, dy > 0: further south)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import rasterio  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.warp import reproject, transform_bounds  # noqa: E402
from rasterio.windows import Window, from_bounds  # noqa: E402

from rs_common import find_tifs, fmt, md_table, rgb_image, stretch, verified_rgb_indices  # noqa: E402


# ------------------------------------------------------------------ geometry
def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersect(a, b):
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def bounds_in(ds, crs):
    b = tuple(ds.bounds)
    return b if ds.crs == crs else transform_bounds(ds.crs, crs, *b, densify_pts=21)


def inner_window(ds, bnds):
    """LR-pixel window lying fully inside bnds."""
    w = from_bounds(*bnds, transform=ds.transform)
    c0 = math.ceil(w.col_off - 1e-6)
    r0 = math.ceil(w.row_off - 1e-6)
    c1 = math.floor(w.col_off + w.width + 1e-6)
    r1 = math.floor(w.row_off + w.height + 1e-6)
    c0, r0 = max(c0, 0), max(r0, 0)
    c1, r1 = min(c1, ds.width), min(r1, ds.height)
    return Window(c0, r0, max(0, c1 - c0), max(0, r1 - r0))


# ------------------------------------------------------------- image helpers
def zcomposite(data, valid, bands=None):
    """Mean of z-scored bands (or one band). data (C,H,W) float, valid (H,W)."""
    idx = [b - 1 for b in bands] if bands else range(data.shape[0])
    acc = np.zeros(data.shape[1:], np.float64)
    n = 0
    for i in idx:
        v = data[i][valid]
        if v.size < 10 or v.std() == 0:
            continue
        acc += (data[i] - v.mean()) / v.std()
        n += 1
    acc = acc / max(n, 1)
    acc[~valid] = 0.0
    return acc.astype(np.float32)


def hann2d(h, w):
    return np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)


def phase_corr(a, b, valid, max_shift=None):
    """Displacement of b relative to a (pixels, sub-pixel), PSR. Peak searched within |d| <= max_shift."""
    a = np.where(valid, a, 0).astype(np.float32)
    b = np.where(valid, b, 0).astype(np.float32)
    win = hann2d(*a.shape)
    Fa = np.fft.fft2(a * win)
    Fb = np.fft.fft2(b * win)
    R = np.conj(Fa) * Fb
    R /= np.abs(R) + 1e-12
    r = np.real(np.fft.ifft2(R))
    h, w = r.shape
    rs = r
    if max_shift:
        yy = np.minimum(np.arange(h), h - np.arange(h))
        xx = np.minimum(np.arange(w), w - np.arange(w))
        rs = np.where((yy[:, None] <= max_shift) & (xx[None, :] <= max_shift), r, -np.inf)
    py, px = np.unravel_index(np.argmax(rs), r.shape)
    d0 = np.array([py if py <= h // 2 else py - h, px if px <= w // 2 else px - w], float)
    # sub-pixel refinement: matrix-multiply DFT upsampled x20 around the integer peak
    # (Guizar-Sicairos et al. 2008, same scheme as skimage.registration.phase_cross_correlation)
    uf = 20
    reg = int(np.ceil(uf * 1.5))
    dftshift = np.trunc(reg / 2.0)
    offs = dftshift - d0 * uf
    data = R.conj()
    for n_items, off in zip((w, h), (offs[1], offs[0])):
        kern = np.exp(-2j * np.pi * (np.arange(reg) - off)[:, None] * np.fft.fftfreq(n_items, uf)[None, :])
        data = np.tensordot(kern, data, axes=(1, -1))
    cc = np.abs(data.conj())
    my, mx = np.unravel_index(np.argmax(cc), cc.shape)
    dy = d0[0] + (my - dftshift) / uf
    dx = d0[1] + (mx - dftshift) / uf
    peak = float(r[py, px])
    mask = np.ones_like(r, bool)
    for yy in range(py - 5, py + 6):
        for xx in range(px - 5, px + 6):
            mask[yy % h, xx % w] = False
    side = r[mask]
    psr = float((peak - side.mean()) / (side.std() + 1e-12))
    return float(dx), float(dy), peak, psr


def ncc(a, b, valid):
    x, y = a[valid], b[valid]
    if x.size < 10:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-12))


def center_crop(arr, max_side):
    h, w = arr.shape[-2:]
    y0 = max(0, (h - max_side) // 2)
    x0 = max(0, (w - max_side) // 2)
    return (slice(y0, y0 + min(h, max_side)), slice(x0, x0 + min(w, max_side)))


# ------------------------------------------------------------------ main check
def check_pair(lr_path: Path, hr_path: Path, out: Path, tiles=3, lr_band=None, hr_band=None,
               zoom_xy=None, zoom_m=300.0, max_corr=4096, max_shift=15):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = {"lr_file": str(lr_path), "hr_file": str(hr_path)}
    with rasterio.open(lr_path) as lr, rasterio.open(hr_path) as hr:
        crs = lr.crs
        rep["crs_lr"] = crs.to_string() if crs else None
        rep["crs_hr"] = hr.crs.to_string() if hr.crs else None
        rep["crs_equal"] = bool(lr.crs == hr.crs)
        lt, ht = lr.transform, hr.transform
        rep["lr_pixel"] = [lt.a, lt.e]
        rep["hr_pixel"] = [ht.a, ht.e]
        rep["pixel_ratio_lr_over_hr"] = [abs(lt.a / ht.a), abs(lt.e / ht.e)]
        rep["lr_size"] = [lr.width, lr.height]
        rep["hr_size"] = [hr.width, hr.height]
        rep["size_ratio_hr_over_lr"] = [hr.width / lr.width, hr.height / lr.height]
        rep["lr_bands"], rep["hr_bands"] = lr.count, hr.count
        rep["lr_dtype"], rep["hr_dtype"] = lr.dtypes[0], hr.dtypes[0]
        rep["lr_origin"], rep["hr_origin"] = [lt.c, lt.f], [ht.c, ht.f]
        rep["origin_offset_hr_minus_lr_m"] = [ht.c - lt.c, ht.f - lt.f]
        for name, (x, y) in (("lr", (lt.c, lt.f)), ("hr", (ht.c, ht.f))):
            rep[f"{name}_origin_mod_0_5m"] = [x % 0.5, y % 0.5]
            rep[f"{name}_origin_mod_3m"] = [x % 3.0, y % 3.0]
        dxo, dyo = rep["origin_offset_hr_minus_lr_m"]
        rep["origin_offset_mod_0_5m"] = [dxo % 0.5, dyo % 0.5]
        rep["origin_offset_mod_3m"] = [dxo % 3.0, dyo % 3.0]
        # offset in HR pixels: an integer means HR pixel edges coincide with LR pixel edges
        off_hr_px = [dxo / abs(ht.a), dyo / abs(ht.e)]
        rep["origin_offset_in_hr_px"] = off_hr_px
        ratio_int = all(abs(r - round(r)) < 1e-6 for r in rep["pixel_ratio_lr_over_hr"])
        off_int = all(abs(o - round(o)) < 1e-3 for o in off_hr_px)
        rep["exact_grid_nesting"] = bool(ratio_int and off_int)
        # expected SR output size for two possible output-grid conventions
        ext_x = lr.width * abs(lt.a)
        ext_y = lr.height * abs(lt.e)
        rep["lr_extent_m"] = [ext_x, ext_y]
        rep["output_option_A_6x_size"] = {"size": [6 * lr.width, 6 * lr.height],
                                          "pixel": [abs(lt.a) / 6, abs(lt.e) / 6],
                                          "note": "keeps LR bounds exactly; pixel != 0.5 m if LR pixel != 3 m"}
        rep["output_option_B_0_5m"] = {"size": [ext_x / 0.5, ext_y / 0.5], "pixel": [0.5, 0.5],
                                       "note": "pixel exactly 0.5 m; size = LR extent / 0.5 (may be non-integer -> bounds change slightly)"}

        lb, hb = bounds_in(lr, crs), bounds_in(hr, crs)
        inter = intersect(lb, hb)
        rep["lr_bounds"], rep["hr_bounds"] = list(lb), list(hb)
        rep["intersection_bounds"] = list(inter)
        rep["bbox_iou"] = box_area(inter) / box_area(union(lb, hb)) if box_area(union(lb, hb)) else 0.0
        rep["intersection_fraction_of_lr"] = box_area(inter) / box_area(lb)
        rep["intersection_fraction_of_hr"] = box_area(inter) / box_area(hb)
        if box_area(inter) <= 0:
            rep["error"] = "no overlap between LR and HR bounds"
            write_reports(rep, out)
            return rep

        # ---- common LR grid
        win = inner_window(lr, inter)
        h, w = int(win.height), int(win.width)
        if h < 16 or w < 16:
            rep["error"] = f"overlap too small on the LR grid ({w}x{h} px)"
            write_reports(rep, out)
            return rep
        dst_t = lr.window_transform(win)
        rep["common_lr_window"] = {"col_off": int(win.col_off), "row_off": int(win.row_off), "width": w, "height": h}
        lr_data = lr.read(window=win).astype(np.float32)
        lr_valid_b = lr.read_masks(window=win) > 0
        lr_data[~lr_valid_b] = np.nan

        hr_down = np.full((hr.count, h, w), np.nan, np.float32)
        for b in range(1, hr.count + 1):
            reproject(source=rasterio.band(hr, b), destination=hr_down[b - 1],
                      src_transform=hr.transform, src_crs=hr.crs, src_nodata=hr.nodata,
                      dst_transform=dst_t, dst_crs=crs, dst_nodata=np.nan,
                      resampling=Resampling.average)
        # HR mask (alpha / internal mask) read at LR resolution
        cb = rasterio.windows.bounds(win, lr.transform)
        hb_c = cb if hr.crs == crs else transform_bounds(crs, hr.crs, *cb)
        hrwin = from_bounds(*hb_c, transform=hr.transform)
        hr_mask = hr.dataset_mask(window=hrwin, out_shape=(h, w), boundless=True) > 0
        hr_down[:, ~hr_mask] = np.nan

        lr_valid = np.isfinite(lr_data).all(axis=0)
        hr_valid = np.isfinite(hr_down).all(axis=0)
        both = lr_valid & hr_valid
        rep["valid_fraction_lr_in_common"] = float(lr_valid.mean())
        rep["valid_fraction_hr_in_common"] = float(hr_valid.mean())
        u = (lr_valid | hr_valid).sum()
        rep["valid_footprint_iou_common_grid"] = float(both.sum() / u) if u else 0.0
        rep["band_composite"] = {"lr": f"band {lr_band}" if lr_band else "mean of z-scored bands",
                                 "hr": f"band {hr_band}" if hr_band else "mean of z-scored bands"}
        A = zcomposite(np.nan_to_num(lr_data), both, [lr_band] if lr_band else None)
        B = zcomposite(np.nan_to_num(hr_down), both, [hr_band] if hr_band else None)
        rep["ncc_zero_shift"] = ncc(A, B, both)

        # ---- global shift (central crop if huge)
        sl = center_crop(A, max_corr)
        dx, dy, peak, psr = phase_corr(A[sl], B[sl], both[sl], max_shift)
        rep["max_shift_searched_lr_px"] = max_shift
        ax_, ay_ = abs(lt.a), abs(lt.e)
        rep["shift_global"] = {
            "dx_lr_px": dx, "dy_lr_px": dy, "east_m": dx * ax_, "north_m": -dy * ay_,
            "dx_hr_px": dx * ax_ / abs(ht.a), "dy_hr_px": dy * ay_ / abs(ht.e),
            "peak": peak, "psr": psr, "area_lr_px": [int(sl[1].stop - sl[1].start), int(sl[0].stop - sl[0].start)],
        }
        sx, sy = int(round(dx)), int(round(dy))
        Bs = np.roll(B, (-sy, -sx), axis=(0, 1))
        vs = both & np.roll(both, (-sy, -sx), axis=(0, 1))
        rep["ncc_after_integer_shift"] = ncc(A, Bs, vs)

        # ---- per-tile shifts
        tl = []
        th, tw = h // tiles, w // tiles
        for i in range(tiles):
            for j in range(tiles):
                ys, xs = slice(i * th, (i + 1) * th), slice(j * tw, (j + 1) * tw)
                vf = float(both[ys, xs].mean()) if th and tw else 0.0
                row = {"tile": f"r{i}c{j}", "rows": [ys.start, ys.stop], "cols": [xs.start, xs.stop], "valid_fraction": vf}
                if th >= 48 and tw >= 48 and vf >= 0.5 and A[ys, xs][both[ys, xs]].std() > 0.05:
                    sl2 = (ys, xs)
                    tdx, tdy, tpk, tpsr = phase_corr(A[sl2][center_crop(A[sl2], max_corr)],
                                                     B[sl2][center_crop(B[sl2], max_corr)],
                                                     both[sl2][center_crop(both[sl2], max_corr)], max_shift)
                    row.update(dx_lr_px=tdx, dy_lr_px=tdy, east_m=tdx * ax_, north_m=-tdy * ay_, psr=tpsr,
                               differs_from_global_gt_1px=bool(abs(tdx - dx) > 1 or abs(tdy - dy) > 1))
                else:
                    row["skipped"] = "too small / <50% valid / no texture"
                tl.append(row)
        rep["shift_tiles"] = tl
        good = [t for t in tl if "dx_lr_px" in t and t["psr"] > 8]
        if good:
            dxs = np.array([t["dx_lr_px"] for t in good])
            dys = np.array([t["dy_lr_px"] for t in good])
            rep["tile_shift_spread_lr_px"] = {"dx_min": float(dxs.min()), "dx_max": float(dxs.max()),
                                              "dy_min": float(dys.min()), "dy_max": float(dys.max()),
                                              "n_tiles_psr_gt_8": len(good)}

        # ---- figures
        overview_png(out, lr_path, hr_path, A, B, both, rep)
        zoom_png(out, lr, hr, lr_path, hr_path, inter, zoom_xy, zoom_m, rep)
    rep["seconds"] = round(time.time() - t0, 1)
    write_reports(rep, out)
    return rep


def _st(x, valid):
    y = np.where(valid, x, np.nan)
    s, _, _ = stretch(y)
    return np.nan_to_num(s, nan=0.0)


def overview_png(out, lr_path, hr_path, A, B, both, rep):
    a, b = _st(A, both), _st(B, both)
    overlay = np.dstack([a, b, a])  # LR magenta, HR green; grey where they agree
    n = max(8, min(A.shape) // 12)
    yy, xx = np.indices(A.shape)
    checker = np.where(((yy // n) + (xx // n)) % 2 == 0, a, b)
    diff = np.abs(A - B)
    diff[~both] = np.nan
    g = rep["shift_global"]
    asp = A.shape[0] / A.shape[1]
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.6 * asp + 1.2))
    titles = ["LR (3 m) composite", "HR area-averaged to LR grid", "Overlay: LR=magenta, HR=green",
              f"Checkerboard ({n} px blocks)", "|LR - HR| (z-units); bright = change / misfit"]
    for ax, img, t in zip(axs, [a, b, overlay, checker, diff], titles):
        if img.ndim == 2 and t.startswith("|"):
            ax.imshow(img, cmap="inferno", vmin=0, vmax=np.nanpercentile(diff, 99), interpolation="nearest")
        else:
            ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"LR: {lr_path.name}\nHR: {hr_path.name}\nGlobal shift HR vs LR: dx={g['dx_lr_px']:+.2f} LR px "
                 f"({g['east_m']:+.2f} m E), dy={g['dy_lr_px']:+.2f} LR px ({g['north_m']:+.2f} m N), "
                 f"= ({g['dx_hr_px']:+.1f}, {g['dy_hr_px']:+.1f}) HR px; PSR={g['psr']:.1f}; "
                 f"NCC zero-shift={rep['ncc_zero_shift']:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "pair_overview.png", dpi=110)
    plt.close(fig)


def zoom_png(out, lr, hr, lr_path, hr_path, inter, zoom_xy, zoom_m, rep):
    if zoom_xy is None:
        zx, zy = (inter[0] + inter[2]) / 2, (inter[1] + inter[3]) / 2
    else:
        zx, zy = zoom_xy
    half = zoom_m / 2
    zb = (zx - half, zy - half, zx + half, zy + half)
    zb = intersect(zb, inter)
    hr_px = (max(8, int(round((zb[2] - zb[0]) / abs(hr.transform.a)))), max(8, int(round((zb[3] - zb[1]) / abs(hr.transform.e)))))
    wl = from_bounds(*zb, transform=lr.transform)
    wh = from_bounds(*zb, transform=hr.transform)
    out_shape_l = (lr.count, hr_px[1], hr_px[0])
    lr_z = lr.read(window=wl, out_shape=out_shape_l, resampling=Resampling.nearest, boundless=True).astype(np.float32)
    lr_m = lr.read_masks(window=wl, out_shape=out_shape_l, boundless=True) > 0
    hr_z = hr.read(window=wh, out_shape=(hr.count, hr_px[1], hr_px[0]), boundless=True).astype(np.float32)
    hr_m = hr.read_masks(window=wh, out_shape=(hr.count, hr_px[1], hr_px[0]), boundless=True) > 0
    lr_z[~lr_m] = np.nan
    hr_z[~hr_m] = np.nan
    rgb_l, src_l = verified_rgb_indices(lr)
    rgb_h, src_h = verified_rgb_indices(hr)
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.4))
    for ax, data, rgb, name, src in ((axs[0], lr_z, rgb_l, "LR 3 m (nearest, each block = 1 LR pixel)", src_l),
                                     (axs[1], hr_z, rgb_h, "HR 0.5 m (native)", src_h)):
        if rgb:
            img, _ = rgb_image(data[[rgb[0] - 1, rgb[1] - 1, rgb[2] - 1]])
            ax.imshow(img, interpolation="nearest")
            ax.set_title(f"{name}\nRGB bands {rgb} ({src})", fontsize=9)
        else:
            v = np.isfinite(data).all(axis=0)
            comp = zcomposite(np.nan_to_num(data), v)
            ax.imshow(_st(comp, v), cmap="gray", interpolation="nearest")
            ax.set_title(f"{name}\nmean of z-scored bands (band order not declared in file)", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Zoom {zb[2]-zb[0]:.0f} x {zb[3]-zb[1]:.0f} m centred at ({zx:.1f}, {zy:.1f})\n"
                 f"{lr_path.name}  |  {hr_path.name}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "pair_zoom.png", dpi=110)
    plt.close(fig)
    rep["zoom_bounds"] = list(zb)


def write_reports(rep, out):
    (out / "pair_report.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    f6 = lambda v: ", ".join(fmt(x, 6) for x in v)  # noqa: E731
    rows = [
        ("LR file", Path(rep["lr_file"]).name), ("HR file", Path(rep["hr_file"]).name),
        ("CRS equal", rep.get("crs_equal")), ("CRS LR / HR", f"{rep.get('crs_lr')} / {rep.get('crs_hr')}"),
        ("LR pixel (x, y)", f6(rep["lr_pixel"])), ("HR pixel (x, y)", f6(rep["hr_pixel"])),
        ("Pixel ratio LR/HR (x, y)", f6(rep["pixel_ratio_lr_over_hr"])),
        ("LR size / HR size (px)", f"{rep['lr_size']} / {rep['hr_size']}"),
        ("Size ratio HR/LR (x, y)", f6(rep["size_ratio_hr_over_lr"])),
        ("Bands LR / HR", f"{rep['lr_bands']} / {rep['hr_bands']}"), ("dtype LR / HR", f"{rep['lr_dtype']} / {rep['hr_dtype']}"),
        ("LR origin", f6(rep["lr_origin"])), ("HR origin", f6(rep["hr_origin"])),
        ("Origin offset HR-LR (m)", f6(rep["origin_offset_hr_minus_lr_m"])),
        ("Origin offset in HR px", f6(rep["origin_offset_in_hr_px"])),
        ("Origin offset mod 0.5 m / mod 3 m", f"{f6(rep['origin_offset_mod_0_5m'])} / {f6(rep['origin_offset_mod_3m'])}"),
        ("LR origin mod 0.5 / mod 3", f"{f6(rep['lr_origin_mod_0_5m'])} / {f6(rep['lr_origin_mod_3m'])}"),
        ("HR origin mod 0.5 / mod 3", f"{f6(rep['hr_origin_mod_0_5m'])} / {f6(rep['hr_origin_mod_3m'])}"),
        ("Exact grid nesting (integer ratio and offset)", rep["exact_grid_nesting"]),
        ("LR extent (m)", f6(rep["lr_extent_m"])),
        ("Output option A (6x size)", json.dumps(rep["output_option_A_6x_size"])),
        ("Output option B (0.5 m pixel)", json.dumps(rep["output_option_B_0_5m"])),
        ("Bounds LR", f6(rep["lr_bounds"])), ("Bounds HR", f6(rep["hr_bounds"])),
        ("Intersection", f6(rep["intersection_bounds"])), ("BBox IoU", fmt(rep["bbox_iou"], 4)),
        ("Intersection / LR area, / HR area", f"{rep['intersection_fraction_of_lr']:.4f}, {rep['intersection_fraction_of_hr']:.4f}"),
    ]
    if "error" in rep:
        rows.append(("ERROR", rep["error"]))
    else:
        g = rep["shift_global"]
        rows += [
            ("Common LR window", json.dumps(rep["common_lr_window"])),
            ("Valid fraction LR / HR in common area", f"{rep['valid_fraction_lr_in_common']:.4f} / {rep['valid_fraction_hr_in_common']:.4f}"),
            ("Valid-footprint IoU (common LR grid)", fmt(rep["valid_footprint_iou_common_grid"], 4)),
            ("Composite used", json.dumps(rep["band_composite"])),
            ("NCC at zero shift / after integer shift", f"{rep['ncc_zero_shift']:.4f} / {rep['ncc_after_integer_shift']:.4f}"),
            ("Global shift HR vs LR (LR px)", f"dx={g['dx_lr_px']:+.3f}, dy={g['dy_lr_px']:+.3f}"),
            ("Global shift (m)", f"east={g['east_m']:+.2f}, north={g['north_m']:+.2f}"),
            ("Global shift (HR px)", f"dx={g['dx_hr_px']:+.2f}, dy={g['dy_hr_px']:+.2f}"),
            ("Peak / PSR (PSR > ~8 = reliable)", f"{g['peak']:.4f} / {g['psr']:.1f}"),
        ]
        if "tile_shift_spread_lr_px" in rep:
            rows.append(("Tile shift spread (LR px)", json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                                                  for k, v in rep["tile_shift_spread_lr_px"].items()})))
    md = ["# Pair check", "", md_table(["Item", "Value"], rows), ""]
    if "shift_tiles" in rep:
        md += ["## Per-tile shift (HR vs LR, LR pixels)", "",
               md_table(["Tile", "rows", "cols", "valid", "dx", "dy", "east m", "north m", "PSR", ">1 px from global"],
                        [[t["tile"], t["rows"], t["cols"], f"{t['valid_fraction']:.2f}",
                          *( [f"{t['dx_lr_px']:+.2f}", f"{t['dy_lr_px']:+.2f}", f"{t['east_m']:+.2f}", f"{t['north_m']:+.2f}", f"{t['psr']:.1f}", t["differs_from_global_gt_1px"]]
                             if "dx_lr_px" in t else [t.get("skipped", ""), "", "", "", "", ""])] for t in rep["shift_tiles"]]),
               "", "Figures: `pair_overview.png`, `pair_zoom.png`"]
    (out / "pair_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ auto pairing
def auto_pairs(folder):
    files = find_tifs([folder])
    info = []
    for f in files:
        try:
            with rasterio.open(f) as ds:
                res = (abs(ds.transform.a) + abs(ds.transform.e)) / 2
                info.append((f, res, ds.crs, tuple(ds.bounds)))
        except Exception as e:
            print(f"[warn] cannot open {f}: {e}")
    if len(info) < 2:
        sys.exit("Need at least two readable GeoTIFFs in the folder.")
    rmin, rmax = min(i[1] for i in info), max(i[1] for i in info)
    if rmax / rmin < 2:
        sys.exit(f"All files have similar pixel size ({rmin:.4f}..{rmax:.4f} m); cannot split coarse/fine. Use --lr/--hr.")
    thr = math.sqrt(rmin * rmax)
    coarse = [i for i in info if i[1] > thr]
    fine = [i for i in info if i[1] <= thr]
    print(f"Pixel-size threshold {thr:.4f} m -> {len(coarse)} coarse file(s), {len(fine)} fine file(s)")
    pairs, unpaired = [], []
    for c in coarse:
        best, best_a = None, 0.0
        for fn in fine:
            fb = fn[3] if fn[2] == c[2] else transform_bounds(fn[2], c[2], *fn[3])
            a = box_area(intersect(c[3], fb))
            if a > best_a:
                best, best_a = fn, a
        if best:
            frac = best_a / box_area(c[3])
            pairs.append((c[0], best[0]))
            print(f"  PAIR  {c[0].name} ({c[1]:.4f} m)  <->  {best[0].name} ({best[1]:.4f} m), overlap = {frac*100:.1f}% of coarse bounds")
        else:
            unpaired.append(c[0])
            print(f"  NO HR {c[0].name} ({c[1]:.4f} m): no overlapping fine-resolution file (candidate test LR)")
    used = {p[1] for p in pairs}
    for fn in fine:
        if fn[0] not in used:
            print(f"  UNUSED fine file: {fn[0].name}")
    return pairs, unpaired


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lr")
    ap.add_argument("--hr")
    ap.add_argument("--folder", help="auto-pair all GeoTIFFs under this folder")
    ap.add_argument("--out", default="pair_report")
    ap.add_argument("--tiles", type=int, default=3, help="tiles per side for local shift estimates (default 3)")
    ap.add_argument("--lr-band", type=int, help="correlate this LR band only (1-based)")
    ap.add_argument("--hr-band", type=int, help="correlate this HR band only (1-based)")
    ap.add_argument("--zoom", help="zoom centre 'x,y' in the LR CRS (metres); default = centre of overlap")
    ap.add_argument("--max-shift", type=int, default=15, help="largest shift searched, in LR pixels (default 15 = 45 m)")
    ap.add_argument("--zoom-m", type=float, default=300.0, help="zoom window size in metres (default 300)")
    a = ap.parse_args(argv)
    zoom = tuple(float(v) for v in a.zoom.split(",")) if a.zoom else None
    if a.folder:
        pairs, _ = auto_pairs(a.folder)
    elif a.lr and a.hr:
        pairs = [(Path(a.lr), Path(a.hr))]
    else:
        ap.error("give --lr and --hr, or --folder")
    summary = []
    for lr_p, hr_p in pairs:
        sub = Path(a.out) / f"{lr_p.stem}__vs__{hr_p.stem}" if a.folder else Path(a.out)
        print(f"\nChecking {lr_p.name}  vs  {hr_p.name}")
        rep = check_pair(lr_p, hr_p, sub, a.tiles, a.lr_band, a.hr_band, zoom, a.zoom_m, max_shift=a.max_shift)
        if "error" in rep:
            print(f"    ERROR: {rep['error']}")
        else:
            g = rep["shift_global"]
            print(f"    pixel ratio {rep['pixel_ratio_lr_over_hr'][0]:.6f} x {rep['pixel_ratio_lr_over_hr'][1]:.6f}, "
                  f"bbox IoU {rep['bbox_iou']:.3f}, exact nesting {rep['exact_grid_nesting']}")
            print(f"    shift HR vs LR: {g['east_m']:+.2f} m E, {g['north_m']:+.2f} m N "
                  f"(= {g['dx_hr_px']:+.1f}, {g['dy_hr_px']:+.1f} HR px), PSR {g['psr']:.1f}"
                  + ("" if g["psr"] >= 8 else "  <-- PSR < 8: estimate UNRELIABLE, check pair_overview.png"))
        print(f"    report: {sub / 'pair_report.md'}")
        summary.append(rep)
    if a.folder:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "all_pairs.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
