"""Comparison crops of the val scene (LR nearest x6 | bicubic | SR | HR as target (HR - b) / a) for the rules ship,
land, water and failure, declared before any SR result. Usage: python -m scripts.make_samples --sr <SR native tif>"""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import center_of_mass, label

from satsr.data.config.evaluation_configs import (HR_HIST_BINS, INFER_OVERLAP_LR, INFER_TILE_LR, R_PERCENTILE,
                                                  SHIFT_SIGN)
from satsr.data.config.general_configs import (BANDS, GLOBAL_SHIFTS_PATH, HR_HIST_DIR, HR_PIXEL_SIZE, MASK_USABLE,
                                               RADIOMETRY_PATH, REGIONS_DIR, SCALE)
from satsr.data.config.preprocessing_configs import LAND, SHIP, WATER
from satsr.data.config.training_configs import VAL_TILE_BATCH
from satsr.data.config.visualization_configs import (CROP_HR, CROP_MIN_CLASS, CROP_MIN_USABLE, PANEL_GAP_PX,
                                                     RGB_BANDS, SAMPLES_DIR, STRETCH_PERCENTILES)
from satsr.inference.tiled import bicubic_batch, predict_window
from satsr.metrics.data_range import hr_data_range
from satsr.metrics.moments import moments, mse_bias_corrected, psnr
from satsr.preprocessing.radiometry import harmonize
from satsr.utils.arrays import valid_from_bands
from satsr.utils.csv_logs import write_csv
from satsr.utils.io.grid import hr_offset, lookup_lr
from satsr.utils.io.rasters import raster_env, read_array, read_grid, read_window, write_png
from satsr.utils.json_logs import read_json
from satsr.utils.scenes import paired_scenes, scene_mask, train_scenes
from satsr.visualization.panels import side_by_side, stretch_row


class Scene:
    """Val scene inputs on the output grid: LR, mask, regions, HR at +D, SR file."""

    def __init__(self, scene, sr_path, offset, r_b):
        self.scene, self.sr_path, self.offset, self.r_b = scene, sr_path, offset, r_b
        self.lr, self.lr_grid = read_array(scene.lr_path), read_grid(scene.lr_path)
        self.lr_pixel = (abs(self.lr_grid.transform.a), abs(self.lr_grid.transform.e))
        self.code0 = (scene_mask(scene) == MASK_USABLE) & valid_from_bands(self.lr)
        self.regions = read_array(REGIONS_DIR / f"{scene.stem}_regions_lr.tif")[0]
        self.out_grid = read_grid(sr_path)

    def lookup(self, array2d, row, col, fill):
        return lookup_lr(array2d, row, CROP_HR, col, CROP_HR, HR_PIXEL_SIZE, self.lr_pixel, fill)

    def window(self, row, col):
        """LR nearest x6, bicubic, SR, HR (bands, CROP_HR, CROP_HR) and the usable mask of one window."""
        lr = np.stack([self.lookup(self.lr[b], row, col, 0) for b in range(BANDS)])
        bic = predict_window(self.lr, self.lr_grid, (row, row + CROP_HR), (col, col + CROP_HR), bicubic_batch,
                             np.ones(BANDS), np.zeros(BANDS), SCALE, HR_PIXEL_SIZE, INFER_TILE_LR, INFER_OVERLAP_LR,
                             VAL_TILE_BATCH)
        sr = read_window(self.sr_path, row, col, CROP_HR, CROP_HR)
        dx, dy = self.offset
        hr = read_window(self.scene.hr_path, row + dy, col + dx, CROP_HR, CROP_HR)
        usable = self.lookup(self.code0, row, col, False) & valid_from_bands(hr) & valid_from_bands(sr)
        return {"lr": lr, "bicubic": bic, "sr": sr, "hr": hr}, usable

    def scores(self, images, usable):
        """HR gradient energy and PSNR-bc (band mean, window's own affine) of bicubic and SR on usable pixels."""
        hr = images["hr"].astype(np.float64)
        gy, gx = np.gradient(hr, axis=(1, 2))
        energy = float(((gx ** 2 + gy ** 2).mean(axis=0))[usable].mean())
        bc = {k: float(np.mean(psnr(mse_bias_corrected(moments(images[k], hr, usable)), self.r_b)))
              for k in ("bicubic", "sr")}
        return {"grad_energy": energy, "psnr_bc_bicubic": bc["bicubic"], "psnr_bc_sr": bc["sr"],
                "delta_psnr_bc": bc["sr"] - bc["bicubic"]}


def ship_window(s):
    """Top-left (row, col) of the crop centred on the largest ship component fully on mask code 0, or None."""
    labels, count = label(s.regions == SHIP)
    if count == 0:
        return None
    ids = np.arange(1, count + 1)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    unchanged = np.bincount(labels.ravel(), weights=s.code0.ravel(), minlength=count + 1)[1:] == sizes
    if not unchanged.any():
        return None
    best = ids[unchanged][np.argmax(sizes[unchanged])]
    r, c = center_of_mass(labels == best)
    row = hr_offset(int(round(r)), s.lr_pixel[1], HR_PIXEL_SIZE) - CROP_HR // 2
    col = hr_offset(int(round(c)), s.lr_pixel[0], HR_PIXEL_SIZE) - CROP_HR // 2
    return (int(np.clip(row, 0, s.out_grid.height - CROP_HR)), int(np.clip(col, 0, s.out_grid.width - CROP_HR)))


def grid_candidates(s):
    """Unchanged windows of the fixed grid with their region shares and scores."""
    out = []
    for row in range(0, s.out_grid.height - CROP_HR + 1, CROP_HR):
        for col in range(0, s.out_grid.width - CROP_HR + 1, CROP_HR):
            if s.lookup(s.code0, row, col, False).mean() < CROP_MIN_USABLE:
                continue
            images, usable = s.window(row, col)
            if usable.mean() < CROP_MIN_USABLE:
                continue
            regions = s.lookup(s.regions, row, col, 0)
            out.append({"row": row, "col": col, "land_share": float((regions == LAND).mean()),
                        "water_share": float((regions == WATER).mean()), **s.scores(images, usable)})
    return out


def top_left(candidate):
    return candidate["row"], candidate["col"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sr", type=Path, required=True, help="SR native GeoTIFF of the val scene (g identity)")
    parser.add_argument("--fold", default="F0330")
    args = parser.parse_args()

    scenes = paired_scenes()
    val = args.fold[1:]
    scene = scenes[val]
    shift = read_json(GLOBAL_SHIFTS_PATH)[scene.stem]
    offset = (SHIFT_SIGN * shift["Dx_hr"], SHIFT_SIGN * shift["Dy_hr"])
    r_b = hr_data_range([scenes[n] for n in train_scenes(val)], HR_HIST_DIR, HR_HIST_BINS, R_PERCENTILE)
    rows = []
    with raster_env():
        s = Scene(scene, args.sr, offset, r_b)
        candidates = grid_candidates(s)
        land = [c for c in candidates if c["land_share"] >= CROP_MIN_CLASS]
        water = sorted((c for c in candidates if c["water_share"] >= CROP_MIN_CLASS), key=lambda c: c["grad_energy"])
        print("unchanged windows", len(candidates), "land", len(land), "water", len(water))
        picks = {"ship": ship_window(s),
                 "land": top_left(max(land, key=lambda c: c["grad_energy"])) if land else None,
                 "water": top_left(water[len(water) // 2]) if water else None,
                 "failure": top_left(min(candidates, key=lambda c: c["delta_psnr_bc"]))}
        bands_fit = read_json(RADIOMETRY_PATH)[scene.stem]["bands"]
        fit = ([f["a"] for f in bands_fit], [f["b"] for f in bands_fit])
        t = s.out_grid.transform
        for k, (rule, pick) in enumerate(picks.items(), start=1):
            if pick is None:
                print("no window for rule", rule)
                continue
            row, col = pick
            images, usable = s.window(row, col)
            hr_t = np.where(valid_from_bands(images["hr"]), harmonize(images["hr"], *fit), 0.0)
            panels = [images["lr"], images["bicubic"], images["sr"], hr_t]
            reference = np.concatenate(panels, axis=2)
            for name, bands in (("b4", (4,)), ("rgb", RGB_BANDS)):
                write_png(SAMPLES_DIR / f"{k}_{rule}_{name}.png",
                          side_by_side(stretch_row(panels, reference, bands, STRETCH_PERCENTILES), PANEL_GAP_PX))
            x0, y0 = t.c + col * t.a, t.f + row * t.e
            rows.append({"id": k, "rule": rule, "scene": scene.stem, "sr_file": str(args.sr), "row": row, "col": col,
                         "size_hr": CROP_HR, "crs": str(s.out_grid.crs), "min_x": x0, "max_y": y0,
                         "max_x": x0 + CROP_HR * t.a, "min_y": y0 + CROP_HR * t.e, "hr_dx": offset[0],
                         "hr_dy": offset[1], "usable_share": float(usable.mean()), **s.scores(images, usable)})
            print("crop", k, rule, "row", row, "col", col, "delta PSNR-bc", round(rows[-1]["delta_psnr_bc"], 3))
    write_csv(SAMPLES_DIR / "crops.csv", list(rows[0]), rows)
    print("written", SAMPLES_DIR)


if __name__ == "__main__":
    main()
