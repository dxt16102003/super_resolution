"""Bicubic baseline on the val scene of every fold, with g = identity and g = pooled radiometry of the training
scenes. The SR is written to a native GeoTIFF and every metric is computed from that file.

Metrics are accumulated over LR-aligned blocks on mask code 0 & HR valid & SR valid, with HR read at +D (the val
scene's integer global shift), 0 and -D. Pass 1: moments (PSNR, PSNR-bc, ERGAS), cPSNR, SAM, floor ratios.
Pass 2: SSIM of the SR after the per-band bias correction fitted in pass 1. Block moments are saved for the
bootstrap comparison with a trained model. Usage, from the super_resolution folder:
    python evaluate.py [--folds F0330 F0727 ...] [--run-id NAME]
"""
import argparse
import csv
import json
from functools import partial

import numpy as np

from satsr.data.config.evaluation_configs import (BOOT_MIN_FRACTION, CPSNR_MAX_SHIFT, CPSNR_WARNING, ERGAS_RATIO,
                                                  EVAL_BLOCK_LR, EVAL_HALO_HR, EVAL_RUNS_DIR, HR_HIST_BINS,
                                                  INFER_OVERLAP_LR, INFER_TILE_LR, METRICS_CSV_FIELDS, R_PERCENTILE,
                                                  SCENE_NOTES, SHIFT_KEYS, SHIFT_SIGN, SSIM_RADIUS)
from satsr.data.config.general_configs import (BANDS, GLOBAL_SHIFTS_PATH, HR_HIST_DIR, HR_PIXEL_SIZE, MASK_USABLE,
                                               PAIRED_SCENES, RADIOMETRY_PATH, SCALE)
from satsr.inference.tiled import bicubic_upsample, predict_tiled
from satsr.metrics.bootstrap import percentile_from_histogram, psnr_bc_mean
from satsr.metrics.image_metrics import (cpsnr_from_moments, cpsnr_moments, ergas, false_floor_counts, floor_counts,
                                         parabola_peak, sam_sums, ssim_map, summary)
from satsr.metrics.moments import N, combine, moments
from satsr.utils.arrays import valid_from_bands
from satsr.utils.io.grid import hr_offset, lookup_lr
from satsr.utils.io.rasters import iter_row_chunks, raster_env, read_grid, read_window
from satsr.utils.json_logs import new_run_dir, read_json, write_json
from satsr.utils.scenes import paired_scenes, scene_mask, train_scenes


def hr_histogram(scene):
    """Per-band full histogram of valid HR pixels, cached in data/processed/hr_hist (delete if HR changes)."""
    path = HR_HIST_DIR / f"{scene.stem}.npy"
    if path.exists():
        return np.load(path)
    hist = np.zeros((BANDS, HR_HIST_BINS), np.int64)
    for _, chunk in iter_row_chunks(scene.hr_path, 512):
        valid = valid_from_bands(chunk)
        for b in range(chunk.shape[0]):
            hist[b] += np.bincount(chunk[b][valid], minlength=HR_HIST_BINS)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, hist)
    return hist


def data_range(scenes, train):
    """R_b per band: exact R_PERCENTILE of the valid HR pixels of the training scenes."""
    hist = sum(hr_histogram(scenes[name]) for name in train)
    return np.array([percentile_from_histogram(hist[b], R_PERCENTILE) for b in range(BANDS)], float)


def g_options(radiometry, scenes, train):
    """Output mapping g(x) = a*x + b: identity, or the mean per-band (a, b) of the training scenes."""
    fits = [radiometry[scenes[name].stem]["bands"] for name in train]
    return {"identity": (np.ones(BANDS), np.zeros(BANDS)),
            "pooled": (np.mean([[f["a"] for f in bands] for bands in fits], 0),
                       np.mean([[f["b"] for f in bands] for bands in fits], 0))}


def block_grid(lr_size, out_size, lr_pixel):
    """EVAL_BLOCK_LR blocks aligned to the LR origin, as (start, stop) on the output grid; the last block runs
    to the output edge."""
    edges = [hr_offset(i, lr_pixel, HR_PIXEL_SIZE) for i in range(0, lr_size, EVAL_BLOCK_LR)]
    return list(zip(edges, edges[1:] + [out_size]))


def read_block(scene, sr_path, code0, lr_pixel, rows, cols, offsets):
    """SR, code-0 & SR-valid mask and HR windows (HR read at output position + offset) with EVAL_HALO_HR on
    each side. Pixels outside a raster read as 0 (nodata)."""
    halo = EVAL_HALO_HR
    r0, c0 = rows[0] - halo, cols[0] - halo
    h, w = rows[1] - rows[0] + 2 * halo, cols[1] - cols[0] + 2 * halo
    sr = read_window(sr_path, r0, c0, h, w).astype(np.float64)
    mask0 = lookup_lr(code0, r0, h, c0, w, HR_PIXEL_SIZE, lr_pixel, False) & valid_from_bands(sr)
    hrs = {key: read_window(scene.hr_path, r0 + dy, c0 + dx, h, w) for key, (dx, dy) in offsets.items()}
    return sr, mask0, hrs


def first_pass(blocks, read, offsets):
    """Per shift key: block moments, SAM sums and floor counts; plus merged cPSNR moments on unshifted HR."""
    halo, s = EVAL_HALO_HR, CPSNR_MAX_SHIFT
    core = (slice(None), slice(halo, -halo), slice(halo, -halo))
    pad = slice(halo - s, -(halo - s))
    acc = {key: {"blocks": [], "sam_sum": 0.0, "sam_count": 0,
                 "hr_at_floor": np.zeros(BANDS, np.int64), "sr_at_floor": np.zeros(BANDS, np.int64),
                 "hr_above_floor": np.zeros(BANDS, np.int64), "sr_false_floor": np.zeros(BANDS, np.int64)}
           for key in SHIFT_KEYS}
    cpsnr = None
    pixels = []
    for rows, cols in blocks:
        sr, mask0, hrs = read(rows, cols, offsets)
        pixels.append((rows[1] - rows[0]) * (cols[1] - cols[0]))
        for key in SHIFT_KEYS:
            hr, a = hrs[key], acc[key]
            mask = (mask0 & valid_from_bands(hr))[halo:-halo, halo:-halo]
            a["blocks"].append(moments(sr[core], hr[core], mask))
            total, count = sam_sums(sr[core], hr[core], mask)
            a["sam_sum"] += total
            a["sam_count"] += count
            at_floor, sr_low = floor_counts(sr[core], hr[core], mask)
            a["hr_at_floor"] += at_floor
            a["sr_at_floor"] += sr_low
            above, clipped = false_floor_counts(sr[core], hr[core], mask)
            a["hr_above_floor"] += above
            a["sr_false_floor"] += clipped
        clear = mask0 & valid_from_bands(hrs["zero"])
        m = cpsnr_moments(sr[core], hrs["zero"][:, pad, pad], clear[halo:-halo, halo:-halo], clear[pad, pad], s)
        cpsnr = m if cpsnr is None else combine([cpsnr, m])
    return acc, cpsnr, np.array(pixels)


def ssim_pass(blocks, read, offsets, fits, r_b):
    """Mean SSIM per band, per shift key, of the bias-corrected SR on the masked core pixels."""
    halo = EVAL_HALO_HR
    sums = {key: [np.zeros(BANDS), np.zeros(BANDS)] for key in offsets}
    for rows, cols in blocks:
        sr, mask0, hrs = read(rows, cols, offsets)
        for key, hr in hrs.items():
            mask = (mask0 & valid_from_bands(hr))[halo:-halo, halo:-halo]
            if not mask.any():
                continue
            for b in range(BANDS):
                corrected = fits[key]["bc_a"][b] * sr[b] + fits[key]["bc_b"][b]
                smap = ssim_map(corrected, hr[b], r_b[b], radius=SSIM_RADIUS)[halo:-halo, halo:-halo]
                sums[key][0][b] += smap[mask].sum()
                sums[key][1][b] += mask.sum()
    return {key: total / np.maximum(count, 1) for key, (total, count) in sums.items()}


def evaluate_scene(scene, sr_path, global_shift, r_b):
    """All metrics of one SR file against the HR of its scene. Detailed metrics are reported at +D ("plus",
    the main result) and 0 ("zero"); PSNR-bc is also computed at -D for the shift-sign diagnostic."""
    lr_grid, hr_grid, sr_grid = read_grid(scene.lr_path), read_grid(scene.hr_path), read_grid(sr_path)
    if (sr_grid.width, sr_grid.height) != (hr_grid.width, hr_grid.height) or \
            max(abs(a - b) for a, b in zip(tuple(sr_grid.transform)[:6], tuple(hr_grid.transform)[:6])) > 1e-6:
        raise ValueError(f"SR grid of {sr_path.name} differs from the HR grid")
    lr_pixel = (abs(lr_grid.transform.a), abs(lr_grid.transform.e))
    dx, dy = SHIFT_SIGN * global_shift["Dx_hr"], SHIFT_SIGN * global_shift["Dy_hr"]
    offsets = {"plus": (dx, dy), "zero": (0, 0), "minus": (-dx, -dy)}
    blocks = [(rows, cols) for rows in block_grid(lr_grid.height, hr_grid.height, lr_pixel[1])
              for cols in block_grid(lr_grid.width, hr_grid.width, lr_pixel[0])]
    read = partial(read_block, scene, sr_path, scene_mask(scene) == MASK_USABLE, lr_pixel)

    acc, cpsnr, pixels = first_pass(blocks, read, offsets)
    totals = {key: combine(acc[key]["blocks"]) for key in SHIFT_KEYS}
    bc = {key: psnr_bc_mean(totals[key], r_b) for key in SHIFT_KEYS}
    reported = ("plus", "zero")
    fits = {key: summary(totals[key], r_b) for key in reported}
    ssim = ssim_pass(blocks, read, {key: offsets[key] for key in reported}, fits, r_b)

    block_moments = np.stack(acc["plus"]["blocks"])
    out = {"sign_check_ok": bool(bc["plus"] >= bc["zero"]), "minus_beats_plus": bool(bc["minus"] > bc["plus"]),
           "parabola_peak_D": parabola_peak(bc), "psnr_bc_mean_by_shift": bc,
           "cpsnr": cpsnr_from_moments(cpsnr, r_b), "cpsnr_moments": cpsnr,
           "block_moments": block_moments, "block_pixels": pixels,
           "bootstrap_blocks": int((block_moments[:, 0, N] >= BOOT_MIN_FRACTION * pixels).sum())}
    for key in reported:
        a = acc[key]
        out[key] = {**fits[key], "ssim": ssim[key], "sam": a["sam_sum"] / max(a["sam_count"], 1),
                    "ergas": ergas(totals[key], ERGAS_RATIO),
                    "floor_ratio": a["sr_at_floor"] / np.maximum(a["hr_at_floor"], 1),
                    "false_floor_ratio": a["sr_false_floor"] / np.maximum(a["hr_above_floor"], 1),
                    "n_pixels": totals[key][:, N].astype(int)}
    return out


def metric_rows(base, res):
    """Long-format CSV rows: one per (shifted, metric, band)."""
    rows = []
    for key, shifted in (("plus", "yes"), ("zero", "no")):
        r = res[key]
        per_band = {"psnr_raw": ("DN after g", r["psnr_raw"]), "psnr_bc": ("DN after bias correction", r["psnr_bc"]),
                    "ssim": ("DN after bias correction", r["ssim"]), "floor_ratio": ("DN after g", r["floor_ratio"]),
                    "false_floor_ratio": ("DN after g; share of HR > 1 pixels with SR = 1", r["false_floor_ratio"])}
        for metric, (domain, values) in per_band.items():
            for b in range(BANDS):
                rows.append({**base, "shifted": shifted, "metric": metric, "band": b + 1, "value": values[b],
                             "domain": domain, "R_b": base["R_b"][b], "n_pixels": r["n_pixels"][b]})
            if metric not in ("floor_ratio", "false_floor_ratio"):
                rows.append({**base, "shifted": shifted, "metric": metric, "band": "mean",
                             "value": float(np.mean(values)), "domain": domain, "n_pixels": int(r["n_pixels"].min())})
        for metric in ("sam", "ergas"):
            rows.append({**base, "shifted": shifted, "metric": metric, "band": "all", "value": r[metric],
                         "domain": "DN after g", "n_pixels": int(r["n_pixels"].min())})
    cp = res["cpsnr"]
    note = "; ".join(x for x in (base["note"], CPSNR_WARNING) if x)
    domain = "DN after g, bias per band, u,v = %d,%d" % cp["shift_uv"]
    shifted = "self (+-3 px HR on unshifted HR)"
    for b in range(BANDS):
        rows.append({**base, "shifted": shifted, "metric": "cpsnr", "band": b + 1, "value": cp["cpsnr"][b],
                     "domain": domain, "R_b": base["R_b"][b], "note": note})
    rows.append({**base, "shifted": shifted, "metric": "cpsnr", "band": "mean", "value": float(np.mean(cp["cpsnr"])),
                 "domain": domain, "note": note})
    for row in rows:
        row["R_b"] = json.dumps(row["R_b"]) if isinstance(row["R_b"], list) else row["R_b"]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", default=["F" + name for name in PAIRED_SCENES])
    parser.add_argument("--run-id", default=None, help="run folder name (default: timestamp)")
    args = parser.parse_args()

    scenes = paired_scenes()
    global_shifts = read_json(GLOBAL_SHIFTS_PATH)
    radiometry = read_json(RADIOMETRY_PATH)
    run_dir = new_run_dir(EVAL_RUNS_DIR) if args.run_id is None else EVAL_RUNS_DIR / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log, rows = {"folds": {}}, []
    with raster_env():
        for fold in args.folds:
            val = fold[1:]
            train = train_scenes(val)
            scene = scenes[val]
            r_b = data_range(scenes, train)
            options = g_options(radiometry, scenes, train)
            shift = global_shifts[scene.stem]
            log["folds"][fold] = {"train": train, "val": val, "R_b": r_b, "global_shift": shift, "g": options}
            for g_name, (g_a, g_b) in options.items():
                sr_path = run_dir / "sr" / f"{scene.stem}_{g_name}_sr_native.tif"
                predict_tiled(scene.lr_path, sr_path, partial(bicubic_upsample, scale=SCALE), g_a, g_b, SCALE,
                              HR_PIXEL_SIZE, INFER_TILE_LR, INFER_OVERLAP_LR)
                res = evaluate_scene(scene, sr_path, shift, r_b)
                np.savez(run_dir / f"blocks_{fold}_{g_name}.npz", moments=res["block_moments"],
                         pixels=res["block_pixels"], cpsnr_moments=res["cpsnr_moments"])
                base = {"run_id": run_dir.name, "exp": "bicubic_baseline", "fold": fold, "val_scene": val,
                        "method": "bicubic", "g": g_name, "R_b": r_b.tolist(),
                        "mask": "approved mask code 0 (looked up by coordinates) & HR valid & SR valid",
                        "dx_lr": shift["dx_lr"], "dy_lr": shift["dy_lr"], "Dx_hr": shift["Dx_hr"] * SHIFT_SIGN,
                        "Dy_hr": shift["Dy_hr"] * SHIFT_SIGN, "shift_sign": SHIFT_SIGN,
                        "sign_check_ok": res["sign_check_ok"], "note": SCENE_NOTES.get(val, ""),
                        "bootstrap_blocks": res["bootstrap_blocks"]}
                rows.extend(metric_rows(base, res))
                bc = res["psnr_bc_mean_by_shift"]
                log["folds"][fold][g_name] = {
                    "shift_sign": SHIFT_SIGN, "sign_check_ok": res["sign_check_ok"],
                    "minus_beats_plus": res["minus_beats_plus"], "parabola_peak_D": res["parabola_peak_D"],
                    "psnr_bc_mean_by_shift": bc, "false_floor_ratio_by_band": res["plus"]["false_floor_ratio"],
                    "cpsnr_shift_uv": res["cpsnr"]["shift_uv"],
                    "cpsnr_per_band_best_shift_uv": res["cpsnr"]["per_band_best_shift_uv"],
                    "bootstrap_blocks": res["bootstrap_blocks"]}
                print("bicubic", fold, g_name, "PSNR-bc -D/0/+D", [round(bc[k], 3) for k in ("minus", "zero", "plus")],
                      "cPSNR", round(float(np.mean(res["cpsnr"]["cpsnr"])), 3),
                      "SSIM", round(float(np.mean(res["plus"]["ssim"])), 4))

    with open(run_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(run_dir / "log.json", log)
    print("written", run_dir / "metrics.csv")


if __name__ == "__main__":
    main()
