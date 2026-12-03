"""Patch index of each paired scene: LR 64 x 64 patches and their HR 384 x 384 windows, located by the LR
corner in map coordinates plus the global shift (no HR resampling), with the patch region class. Flagged
patches are dropped when the flag filter decision says so; windows reaching outside HR are dropped.
Pixels are read later, at training time, from the tiled files."""
import pandas as pd

from satsr.data.config.data_configs import MIN_LAND_PATCH_FRACTION, PATCH_LR, REGION_LAND_PATCH, REGION_WATER_PATCH
from satsr.data.config.general_configs import (FLAG_DECISION_PATH, HR_PIXEL_SIZE, PATCHES_DIR, PREPROCESS_RUNS_DIR,
                                               REGIONS_DIR, SCALE, SHIFTS_DIR)
from satsr.data.patches import hr_window_origin, patch_water_fraction, region_class, window_inside
from satsr.utils.io.rasters import raster_env, read_array, read_grid
from satsr.utils.json_logs import new_run_dir, read_json, write_json
from satsr.utils.scenes import paired_scenes


def scene_patches(name, scene, apply_filter):
    """Returns (patch table, number of windows dropped for reaching outside HR)."""
    shifts = pd.read_parquet(SHIFTS_DIR / f"shifts_{scene.stem}.parquet")
    if apply_filter:
        shifts = shifts[~shifts["drop_flag"]]
    lr_grid, hr_grid = read_grid(scene.lr_path), read_grid(scene.hr_path)
    regions = read_array(REGIONS_DIR / f"{scene.stem}_regions_lr.tif")[0]
    hr_size = PATCH_LR * SCALE
    rows, outside = [], 0
    for p in shifts.itertuples():
        hr_row, hr_col = hr_window_origin(lr_grid.transform, hr_grid.transform, p.row, p.col, p.applied_east_m,
                                          p.applied_south_m, HR_PIXEL_SIZE)
        if not window_inside(hr_row, hr_col, hr_size, hr_grid.height, hr_grid.width):
            outside += 1
            continue
        water = patch_water_fraction(regions, p.row, p.col, PATCH_LR)
        rows.append({"scene": name, "row": p.row, "col": p.col, "hr_row": hr_row, "hr_col": hr_col,
                     "usable_fraction": p.usable_fraction, "water_fraction": water,
                     "region": region_class(water, REGION_WATER_PATCH, REGION_LAND_PATCH), "shift_source": p.source})
    return pd.DataFrame(rows), outside


def main():
    apply_filter = read_json(FLAG_DECISION_PATH)["apply_flag_filter"]
    PATCHES_DIR.mkdir(parents=True, exist_ok=True)
    table = {}
    with raster_env():
        for name, scene in paired_scenes().items():
            df, outside = scene_patches(name, scene, apply_filter)
            df.to_parquet(PATCHES_DIR / f"patches_{scene.stem}.parquet", index=False)
            counts = {k: int(v) for k, v in df["region"].value_counts().items()}
            land_fraction = counts.get("land", 0) / len(df)
            table[name] = {"kept": len(df), "dropped_hr_outside": outside, "flag_filter_applied": apply_filter,
                           "regions": counts, "land_fraction": land_fraction}
            print("patches", name, "kept", len(df), "dropped_hr_outside", outside, "regions", counts)
            if land_fraction < MIN_LAND_PATCH_FRACTION:
                print("warning: few land patches", name, round(land_fraction, 4))
    write_json(new_run_dir(PREPROCESS_RUNS_DIR, "patches_") / "patches.json", table)


if __name__ == "__main__":
    main()
