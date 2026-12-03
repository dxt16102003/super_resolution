"""Region map (invalid / water / land / ship) of each paired scene, fitted on that scene's own LR image.
Writes the map raster on the LR grid plus an overlay PNG for visual review."""
import numpy as np

from satsr.data.config.general_configs import MASK_NODATA, PREPROCESS_RUNS_DIR, REGIONS_DIR
from satsr.data.config.preprocessing_configs import (INVALID, LAND, NIR_BAND_INDEX, REGION_MIN_ETA, REGION_MORPH_SIZE,
                                                     REGION_SHIP_AREA, REGION_TEXTURE_EPS, REGION_TEXTURE_WINDOW,
                                                     REGION_WATER_RANGE, SHIP, WATER)
from satsr.preprocessing.regions import classify_regions
from satsr.utils.arrays import scene_zscore_composite
from satsr.utils.io.rasters import raster_env, read_array, read_grid, write_png, write_raster
from satsr.utils.json_logs import new_run_dir, write_json
from satsr.utils.scenes import paired_scenes, scene_mask
from satsr.visualization.overlays import region_overlay


def main():
    out_dir = new_run_dir(PREPROCESS_RUNS_DIR, "regions_")
    reports = {}
    with raster_env():
        for name, scene in paired_scenes().items():
            valid = scene_mask(scene) != MASK_NODATA
            lr = read_array(scene.lr_path)
            band4 = lr[NIR_BAND_INDEX].astype(np.float32)
            classes, info = classify_regions(
                band4, valid, scene_zscore_composite(lr, valid), REGION_MIN_ETA, REGION_WATER_RANGE,
                REGION_SHIP_AREA, REGION_MORPH_SIZE, REGION_TEXTURE_WINDOW, REGION_TEXTURE_EPS)
            write_raster(REGIONS_DIR / f"{scene.stem}_regions_lr.tif", classes[None], read_grid(scene.lr_path),
                         nodata=INVALID)
            write_png(out_dir / f"regions_lr_{scene.stem}.png", region_overlay(band4, classes))
            reports[scene.stem] = info
            print("regions", name, info["method"], info["status"], "eta", round(info["eta"], 3),
                  "water", round(info["water_fraction"], 3), "land", round(info["land_fraction"], 3))
    write_json(out_dir / "regions.json", {"source": "LR", "scenes": reports,
                                          "codes": {"invalid": INVALID, "water": WATER, "land": LAND, "ship": SHIP}})


if __name__ == "__main__":
    main()
