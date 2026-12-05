"""Metrics of bicubic (all folds) or of a trained network (--weights, its own fold) on the val scene, from the written
SR GeoTIFF, with g = identity and pooled; --reference adds the "SR beats bicubic" bootstrap test (see README)."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from satsr.archs.swinir_arch import load_trained_weights
from satsr.data.config.evaluation_configs import (BOOT_ITERATIONS, BOOT_MIN_FRACTION, C_SR_MIN_DELTA, CPSNR_MAX_SHIFT,
                                                  CPSNR_WARNING, ERGAS_RATIO, EVAL_BLOCK_LR, EVAL_HALO_HR,
                                                  EVAL_RUNS_DIR, HR_HIST_BINS, INFER_OVERLAP_LR, INFER_TILE_LR,
                                                  LFA_SIGMA_LR, METRICS_CSV_FIELDS, R_PERCENTILE, SCENE_NOTES,
                                                  SHIFT_KEYS, SHIFT_SIGN, SR_EVAL_RUNS_DIR, SSIM_RADIUS)
from satsr.data.config.general_configs import (BANDS, GLOBAL_SHIFTS_PATH, HR_HIST_DIR, HR_PIXEL_SIZE, MASK_USABLE,
                                               PAIRED_SCENES, RADIOMETRY_PATH, SCALE, SEED)
from satsr.data.config.training_configs import AUTOCAST_DTYPE
from satsr.inference.low_freq import lfa_tile_fn
from satsr.inference.tiled import bicubic_upsample, model_batch_fn, predict_tiled
from satsr.metrics.bootstrap import bootstrap_delta, psnr_bc_mean, sr_beats_reference
from satsr.metrics.data_range import hr_data_range
from satsr.metrics.image_metrics import cpsnr_from_moments, cpsnr_moments, ergas, sam_sums, ssim_map, summary
from satsr.metrics.moments import N, combine, moments
from satsr.utils.arrays import valid_from_bands
from satsr.utils.csv_logs import write_csv
from satsr.utils.io.grid import hr_offset, lookup_lr
from satsr.utils.io.rasters import raster_env, read_grid, read_window
from satsr.utils.json_logs import new_run_dir, read_json, write_json
from satsr.utils.scenes import paired_scenes, scene_mask, train_scenes

ALL_FOLDS = ["F" + name for name in PAIRED_SCENES]


def g_options(radiometry, scenes, train):
    """Output mapping g(x) = a*x + b: identity, or the mean per-band (a, b) of the training scenes."""
    fits = [radiometry[scenes[name].stem]["bands"] for name in train]
    return {"identity": (np.ones(BANDS), np.zeros(BANDS)),
            "pooled": (np.mean([[f["a"] for f in bands] for bands in fits], 0),
                       np.mean([[f["b"] for f in bands] for bands in fits], 0))}


def block_grid(lr_size, out_size, lr_pixel):
    """EVAL_BLOCK_LR blocks aligned to the LR origin as (start, stop) on the output grid; the last ends at the edge."""
    edges = [hr_offset(i, lr_pixel, HR_PIXEL_SIZE) for i in range(0, lr_size, EVAL_BLOCK_LR)]
    return list(zip(edges, edges[1:] + [out_size]))


def read_block(scene, sr_path, code0, lr_pixel, rows, cols, offsets):
    """SR, code-0 & SR-valid mask and HR windows (HR at output position + offset) with EVAL_HALO_HR on each side;
    pixels outside a raster read as 0."""
    halo = EVAL_HALO_HR
    r0, c0 = rows[0] - halo, cols[0] - halo
    h, w = rows[1] - rows[0] + 2 * halo, cols[1] - cols[0] + 2 * halo
    sr = read_window(sr_path, r0, c0, h, w).astype(np.float64)
    mask0 = lookup_lr(code0, r0, h, c0, w, HR_PIXEL_SIZE, lr_pixel, False) & valid_from_bands(sr)
    hrs = {key: read_window(scene.hr_path, r0 + dy, c0 + dx, h, w) for key, (dx, dy) in offsets.items()}
    return sr, mask0, hrs


def first_pass(blocks, read, offsets):
    """Per shift key: block moments and SAM sums; plus merged cPSNR moments on unshifted HR."""
    halo, s = EVAL_HALO_HR, CPSNR_MAX_SHIFT
    core = (slice(None), slice(halo, -halo), slice(halo, -halo))
    pad = slice(halo - s, -(halo - s))
    acc = {key: {"blocks": [], "sam_sum": 0.0, "sam_count": 0} for key in SHIFT_KEYS}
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
    """All metrics of one SR file against the HR of its scene, at +D ("plus", main result) and 0 ("zero")."""
    lr_grid, hr_grid, sr_grid = read_grid(scene.lr_path), read_grid(scene.hr_path), read_grid(sr_path)
    if (sr_grid.width, sr_grid.height) != (hr_grid.width, hr_grid.height) or \
            max(abs(a - b) for a, b in zip(tuple(sr_grid.transform)[:6], tuple(hr_grid.transform)[:6])) > 1e-6:
        raise ValueError(f"SR grid of {sr_path.name} differs from the HR grid")
    lr_pixel = (abs(lr_grid.transform.a), abs(lr_grid.transform.e))
    dx, dy = SHIFT_SIGN * global_shift["Dx_hr"], SHIFT_SIGN * global_shift["Dy_hr"]
    offsets = {"plus": (dx, dy), "zero": (0, 0)}
    blocks = [(rows, cols) for rows in block_grid(lr_grid.height, hr_grid.height, lr_pixel[1])
              for cols in block_grid(lr_grid.width, hr_grid.width, lr_pixel[0])]
    read = partial(read_block, scene, sr_path, scene_mask(scene) == MASK_USABLE, lr_pixel)

    acc, cpsnr, pixels = first_pass(blocks, read, offsets)
    totals = {key: combine(acc[key]["blocks"]) for key in SHIFT_KEYS}
    fits = {key: summary(totals[key], r_b) for key in SHIFT_KEYS}
    ssim = ssim_pass(blocks, read, offsets, fits, r_b)

    block_moments = np.stack(acc["plus"]["blocks"])
    out = {"psnr_bc_mean_by_shift": {key: psnr_bc_mean(totals[key], r_b) for key in SHIFT_KEYS},
           "cpsnr": cpsnr_from_moments(cpsnr, r_b), "cpsnr_moments": cpsnr,
           "block_moments": block_moments, "block_pixels": pixels,
           "bootstrap_blocks": int((block_moments[:, 0, N] >= BOOT_MIN_FRACTION * pixels).sum())}
    for key in SHIFT_KEYS:
        a = acc[key]
        out[key] = {**fits[key], "ssim": ssim[key], "sam": a["sam_sum"] / max(a["sam_count"], 1),
                    "ergas": ergas(totals[key], ERGAS_RATIO), "n_pixels": totals[key][:, N].astype(int)}
    return out


def metric_rows(base, res):
    """Long-format CSV rows: one per (shifted, metric, band)."""
    rows = []
    for key, shifted in (("plus", "yes"), ("zero", "no")):
        r = res[key]
        n_min = int(r["n_pixels"].min())
        per_band = {"psnr_raw": "DN after g", "psnr_bc": "DN after bias correction", "ssim": "DN after bias correction"}
        for metric, domain in per_band.items():
            for b in range(BANDS):
                rows.append({**base, "shifted": shifted, "metric": metric, "band": b + 1, "value": r[metric][b],
                             "domain": domain, "R_b": base["R_b"][b], "n_pixels": r["n_pixels"][b]})
            rows.append({**base, "shifted": shifted, "metric": metric, "band": "mean",
                         "value": float(np.mean(r[metric])), "domain": domain, "n_pixels": n_min})
        for metric in ("sam", "ergas"):
            rows.append({**base, "shifted": shifted, "metric": metric, "band": "all", "value": r[metric],
                         "domain": "DN after g", "n_pixels": n_min})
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


def c_sr(block_moments, block_pixels, reference, r_b):
    """Delta PSNR-bc against a reference run's blocks_<fold>_<g>.npz with its block-bootstrap CI; both runs must share
    the blocks and, block by block, the masked pixel count (same mask)."""
    if not (np.array_equal(reference["pixels"], block_pixels)
            and np.array_equal(reference["moments"][:, :, N], block_moments[:, :, N])):
        raise ValueError("reference blocks differ from this run in layout or masked pixel counts")
    result = bootstrap_delta(block_moments, reference["moments"], block_pixels, r_b, BOOT_ITERATIONS, SEED,
                             BOOT_MIN_FRACTION)
    return {**result, "min_delta": C_SR_MIN_DELTA, "passes": sr_beats_reference(result, C_SR_MIN_DELTA)}


def network_method(weights, use_params, lfa):
    """(method name, tile predict_fn, fold, log entry) of a trained network, optionally with the splice."""
    net, meta = load_trained_weights(weights, use_ema=not use_params)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, AUTOCAST_DTYPE) if device.type == "cuda" else None
    batch_fn = model_batch_fn(net.to(device), meta["norm"]["s_b"], meta["norm"]["mu_b"], device, dtype)
    predict_fn = lambda tile: batch_fn(tile[None])[0]  # noqa: E731
    if lfa:
        predict_fn = lfa_tile_fn(predict_fn, LFA_SIGMA_LR)
    name = f"{meta['arch']['name']}_{'params' if use_params else 'ema'}{'_lfa' if lfa else ''}"
    entry = {"weights": str(weights), "weights_key": "params" if use_params else "params_ema", "iter": meta["iter"],
             "norm": meta["norm"], "device": str(device), "autocast": str(dtype),
             "lfa_sigma_lr": LFA_SIGMA_LR if lfa else None}
    return name, predict_fn, meta["fold"], entry


def evaluate_fold(fold, run_dir, method, predict_fn, reference):
    """SR of the fold's val scene for each g, its metric rows, log entry and blocks file; bootstrap test if asked."""
    val = fold[1:]
    train = train_scenes(val)
    scenes = paired_scenes()
    scene = scenes[val]
    r_b = hr_data_range([scenes[name] for name in train], HR_HIST_DIR, HR_HIST_BINS, R_PERCENTILE)
    options = g_options(read_json(RADIOMETRY_PATH), scenes, train)
    shift = read_json(GLOBAL_SHIFTS_PATH)[scene.stem]
    log, rows = {"train": train, "val": val, "R_b": r_b, "global_shift": shift, "g": options}, []
    for g_name, (g_a, g_b) in options.items():
        sr_path = run_dir / "sr" / f"{scene.stem}_{g_name}_sr_native.tif"
        predict_tiled(scene.lr_path, sr_path, predict_fn, g_a, g_b, SCALE, HR_PIXEL_SIZE, INFER_TILE_LR,
                      INFER_OVERLAP_LR)
        res = evaluate_scene(scene, sr_path, shift, r_b)
        np.savez(run_dir / f"blocks_{fold}_{g_name}.npz", moments=res["block_moments"],
                 pixels=res["block_pixels"], cpsnr_moments=res["cpsnr_moments"])
        base = {"run_id": run_dir.name, "exp": run_dir.parent.name, "fold": fold, "val_scene": val,
                "method": method, "g": g_name, "R_b": r_b.tolist(),
                "mask": "approved mask code 0 (looked up by coordinates) & HR valid & SR valid",
                "dx_lr": shift["dx_lr"], "dy_lr": shift["dy_lr"], "Dx_hr": shift["Dx_hr"] * SHIFT_SIGN,
                "Dy_hr": shift["Dy_hr"] * SHIFT_SIGN, "shift_sign": SHIFT_SIGN, "note": SCENE_NOTES.get(val, ""),
                "bootstrap_blocks": res["bootstrap_blocks"]}
        rows.extend(metric_rows(base, res))
        bc = res["psnr_bc_mean_by_shift"]
        log[g_name] = {"psnr_bc_mean_by_shift": bc, "cpsnr_shift_uv": res["cpsnr"]["shift_uv"],
                       "bootstrap_blocks": res["bootstrap_blocks"]}
        print(method, fold, g_name, "PSNR-bc 0/+D", [round(bc[k], 3) for k in ("zero", "plus")],
              "cPSNR", round(float(np.mean(res["cpsnr"]["cpsnr"])), 3),
              "SSIM", round(float(np.mean(res["plus"]["ssim"])), 4))
        if reference is not None:
            ref = np.load(EVAL_RUNS_DIR / reference / f"blocks_{fold}_{g_name}.npz")
            result = c_sr(res["block_moments"], res["block_pixels"], ref, r_b)
            log[g_name]["c_sr"] = result
            print("SR vs bicubic", fold, g_name, "reference", reference, "delta", round(result["delta"], 4),
                  "CI 95 %", [round(result["ci_low"], 4), round(result["ci_high"], 4)], "blocks",
                  result["blocks_used"], "passes", result["passes"])
    return rows, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", default=None, help="bicubic only; default: all four folds")
    parser.add_argument("--run-id", default=None, help="run folder name (default: timestamp)")
    parser.add_argument("--weights", type=Path, default=None, help="trained network instead of bicubic")
    parser.add_argument("--params", action="store_true", help="use the trained weights, not the moving average")
    parser.add_argument("--lfa", action="store_true", help="splice each network tile with bicubic low frequencies")
    parser.add_argument("--reference", default=None, help="bicubic run id for the SR-beats-bicubic bootstrap test")
    args = parser.parse_args()

    if args.weights is None:
        method, predict_fn, folds, runs_dir, entry = ("bicubic", partial(bicubic_upsample, scale=SCALE),
                                                      args.folds or ALL_FOLDS, EVAL_RUNS_DIR, {})
    else:
        method, predict_fn, fold, entry = network_method(args.weights, args.params, args.lfa)
        if fold not in ALL_FOLDS or args.folds not in (None, [fold]):
            raise ValueError(f"weights of fold {fold} can only be evaluated on that fold's val scene")
        folds, runs_dir = [fold], SR_EVAL_RUNS_DIR
    run_dir = runs_dir / args.run_id if args.run_id else new_run_dir(runs_dir, "lfa_" if args.lfa else "")
    run_dir.mkdir(parents=True, exist_ok=True)
    log, rows = {"method": method, **entry, "reference": args.reference, "folds": {}}, []
    with raster_env():
        for fold in folds:
            fold_rows, log["folds"][fold] = evaluate_fold(fold, run_dir, method, predict_fn, args.reference)
            rows.extend(fold_rows)
    write_csv(run_dir / "metrics.csv", METRICS_CSV_FIELDS, rows)
    write_json(run_dir / "log.json", log)
    print("written", run_dir / "metrics.csv")


if __name__ == "__main__":
    main()
