"""Registration of each paired scene: one global LR -> HR shift, applied to every patch.

LR and HR (area-averaged onto the LR grid) are compared as per-band z-score composites. The global shift is the
phase correlation of a central crop. Each patch with enough usable pixels also gets its own estimate on a
context window; it is only used to flag patches whose reliable estimate disagrees with the global shift.
Writes global_shifts.json and one shifts_<stem>.parquet per scene, plus a flag map PNG for review."""
import numpy as np
import pandas as pd

from satsr.data.config.data_configs import PATCH_LR, PATCH_MIN_USABLE, PATCH_STRIDE
from satsr.data.config.general_configs import (GLOBAL_SHIFTS_PATH, HR_PIXEL_SIZE, MASK_NODATA, MASK_USABLE,
                                               PREPROCESS_RUNS_DIR, SHIFTS_DIR)
from satsr.data.config.preprocessing_configs import (REG_GLOBAL_MAX_CROP, REG_GLOBAL_MAX_SHIFT, REG_MAX_PATCH_GLOBAL_DIST,
                                                     REG_MAX_SHIFT, REG_MIN_PSR, REG_PSR_EXCLUDE_HALF,
                                                     REG_RESIDUAL_LIMIT_HR, REG_UPSAMPLE, REG_WINDOW)
from satsr.preprocessing.registration import center_crop, drop_flags, patch_grid, phase_corr, residual_hr, to_hr_px
from satsr.utils.arrays import scene_zscore_composite
from satsr.utils.io.rasters import raster_env, read_array, read_grid, read_hr_down, write_png
from satsr.utils.json_logs import new_run_dir, write_json
from satsr.utils.scenes import paired_scenes, scene_mask
from satsr.visualization.overlays import patch_flag_map


def patch_estimates(mask, lr_comp, hr_comp, valid):
    """Phase correlation of every usable patch on a REG_WINDOW context window centred on it."""
    pad = (REG_WINDOW - PATCH_LR) // 2
    lr_p, hr_p, valid_p = np.pad(lr_comp, pad), np.pad(hr_comp, pad), np.pad(valid, pad)
    rows = []
    for r, c in patch_grid(*mask.shape, PATCH_LR, PATCH_STRIDE):
        usable = float((mask[r:r + PATCH_LR, c:c + PATCH_LR] == MASK_USABLE).mean())
        if usable < PATCH_MIN_USABLE:
            continue
        win = (slice(r, r + REG_WINDOW), slice(c, c + REG_WINDOW))
        dx, dy, _, psr = phase_corr(lr_p[win], hr_p[win], valid_p[win], REG_MAX_SHIFT, REG_UPSAMPLE,
                                    REG_PSR_EXCLUDE_HALF)
        rows.append({"row": r, "col": c, "usable_fraction": usable,
                     "window_valid_fraction": float(valid_p[win].mean()), "est_dx_lr": dx, "est_dy_lr": dy,
                     "psr": psr})
    return pd.DataFrame(rows)


def register_scene(scene):
    """Returns (global shift dict, per-patch table, mask shape)."""
    mask = scene_mask(scene)
    grid = read_grid(scene.lr_path)
    lr = read_array(scene.lr_path)
    hr_down = read_hr_down(scene.hr_path, grid)
    valid = (mask != MASK_NODATA) & np.isfinite(hr_down).all(axis=0)
    lr_comp = scene_zscore_composite(lr, mask != MASK_NODATA)
    hr_comp = scene_zscore_composite(hr_down, valid)
    del lr, hr_down

    crop = center_crop(mask.shape, REG_GLOBAL_MAX_CROP)
    gdx, gdy, _, gpsr = phase_corr(lr_comp[crop], hr_comp[crop], valid[crop], REG_GLOBAL_MAX_SHIFT, REG_UPSAMPLE,
                                   REG_PSR_EXCLUDE_HALF)
    df = patch_estimates(mask, lr_comp, hr_comp, valid)

    lr_pixel = np.array([abs(grid.transform.a), abs(grid.transform.e)])
    _, global_hr = to_hr_px(np.array([gdx, gdy]), lr_pixel, HR_PIXEL_SIZE)
    estimate_hr, _ = to_hr_px(df[["est_dx_lr", "est_dy_lr"]].to_numpy(), lr_pixel, HR_PIXEL_SIZE)
    df["global_dx_lr"], df["global_dy_lr"] = gdx, gdy
    df["patch_minus_global_lr"] = np.hypot(df["est_dx_lr"] - gdx, df["est_dy_lr"] - gdy)
    df["drop_flag"] = drop_flags(df["psr"].to_numpy(), df["patch_minus_global_lr"].to_numpy(), REG_MIN_PSR,
                                 REG_MAX_PATCH_GLOBAL_DIST)
    df["source"] = "global"
    df["applied_dx_hr"], df["applied_dy_hr"] = int(global_hr[0]), int(global_hr[1])
    df["applied_east_m"] = global_hr[0] * HR_PIXEL_SIZE
    df["applied_south_m"] = global_hr[1] * HR_PIXEL_SIZE
    df["residual_hr"] = residual_hr(estimate_hr, global_hr, df["psr"].to_numpy(), REG_MIN_PSR)
    shift = {"dx_lr": gdx, "dy_lr": gdy, "psr": gpsr, "Dx_hr": int(global_hr[0]), "Dy_hr": int(global_hr[1])}
    return shift, df, mask.shape


def main():
    out_dir = new_run_dir(PREPROCESS_RUNS_DIR, "registration_")
    global_shifts, reports = {}, {}
    with raster_env():
        for name, scene in paired_scenes().items():
            shift, df, shape = register_scene(scene)
            SHIFTS_DIR.mkdir(parents=True, exist_ok=True)
            df.to_parquet(SHIFTS_DIR / f"shifts_{scene.stem}.parquet", index=False)
            write_png(out_dir / f"patch_flags_{scene.stem}.png",
                      patch_flag_map(df, shape, PATCH_STRIDE, REG_MIN_PSR, REG_MAX_PATCH_GLOBAL_DIST))
            reliable = df[df["psr"] >= REG_MIN_PSR]
            global_shifts[scene.stem] = shift
            reports[scene.stem] = {
                "global": shift, "patches": len(df), "reliable_patches": len(reliable),
                "patch_minus_global_lr_p50_p75_p90": np.percentile(reliable["patch_minus_global_lr"], [50, 75, 90]),
                "residual_over_limit_fraction": float((reliable["residual_hr"] > REG_RESIDUAL_LIMIT_HR).mean()),
                "flagged_fraction": float(df["drop_flag"].mean())}
            print("registration", name, "global dx,dy LR", round(shift["dx_lr"], 3), round(shift["dy_lr"], 3),
                  "psr", round(shift["psr"], 1), "Dx,Dy HR", shift["Dx_hr"], shift["Dy_hr"],
                  "flagged", round(reports[scene.stem]["flagged_fraction"], 4))
    write_json(GLOBAL_SHIFTS_PATH, global_shifts)
    write_json(out_dir / "registration.json", reports)


if __name__ == "__main__":
    main()
