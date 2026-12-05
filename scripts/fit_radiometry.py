"""Per-scene, per-band Theil-Sen line HR_down = a * LR + b on usable pixels (HR moved by the global shift and
area-averaged onto the LR grid), from a water / non-water balanced sample; writes radiometry.json."""
import numpy as np

from satsr.data.config.general_configs import (GLOBAL_SHIFTS_PATH, HR_PIXEL_SIZE, MASK_USABLE, RADIOMETRY_PATH,
                                               REGIONS_DIR, SEED)
from satsr.data.config.preprocessing_configs import FIT_PAIRS, FIT_SAMPLES_PER_CLASS, FIT_TRIM, WATER
from satsr.preprocessing.radiometry import balanced_sample, fit_bands
from satsr.utils.arrays import valid_from_bands
from satsr.utils.io.rasters import raster_env, read_array, read_grid, read_hr_down
from satsr.utils.json_logs import read_json, write_json
from satsr.utils.scenes import paired_scenes, scene_mask


def main():
    global_shifts = read_json(GLOBAL_SHIFTS_PATH)
    out = {}
    with raster_env():
        for name, scene in paired_scenes().items():
            shift = global_shifts[scene.stem]
            lr = read_array(scene.lr_path)
            hr_down = read_hr_down(scene.hr_path, read_grid(scene.lr_path),
                                   shift["Dx_hr"] * HR_PIXEL_SIZE, shift["Dy_hr"] * HR_PIXEL_SIZE)
            usable = (scene_mask(scene) == MASK_USABLE) & np.isfinite(hr_down).all(axis=0) & valid_from_bands(lr)
            water = read_array(REGIONS_DIR / f"{scene.stem}_regions_lr.tif")[0] == WATER
            rng = np.random.default_rng(SEED)
            idx = balanced_sample(usable, water, FIT_SAMPLES_PER_CLASS, rng)
            fits = fit_bands(lr, hr_down, idx, water.ravel()[idx], FIT_PAIRS, FIT_TRIM, rng)
            out[scene.stem] = {"Dx_hr": shift["Dx_hr"], "Dy_hr": shift["Dy_hr"], "usable_pixels": int(usable.sum()),
                               "samples_per_class": int(idx.size // 2), "bands": fits}
            print("radiometry", name, "a", [round(f["a"], 4) for f in fits], "b", [round(f["b"], 1) for f in fits])
    write_json(RADIOMETRY_PATH, out)
    print("written", RADIOMETRY_PATH)


if __name__ == "__main__":
    main()
