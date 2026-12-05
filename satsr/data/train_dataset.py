"""Training patches of one fold, read on the fly from the tiled rasters, and the weighted patch sampler."""
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from satsr.data.augment import augment
from satsr.data.config.data_configs import AUG_MODES, PATCH_LR
from satsr.data.config.general_configs import (FOLDS_DIR, GLOBAL_SHIFTS_PATH, HR_PIXEL_SIZE, MASK_USABLE,
                                               RADIOMETRY_PATH, SCALE)
from satsr.preprocessing.normalization import normalize
from satsr.preprocessing.radiometry import harmonize
from satsr.utils.arrays import valid_from_bands
from satsr.utils.io.grid import lookup_lr
from satsr.utils.io.rasters import open_raster, read_window_from
from satsr.utils.json_logs import read_json
from satsr.utils.scenes import paired_scenes, scene_mask


class TrainPatchDataset(Dataset):
    """Training sample of one patch: normalized LR, harmonized + normalized HR with halo (0 where invalid), hr_valid
    and mask code 0 on the SR frame, one random flip/rotation; raster handles and RNG open lazily per process."""

    def __init__(self, table, scenes, s_b, mu_b, fits, shifts, halo, augment_on):
        self.table = table.reset_index(drop=True)
        self.scenes, self.shifts = scenes, shifts
        self.s_b, self.mu_b, self.fits = s_b, mu_b, fits
        self.halo, self.augment_on = halo, augment_on
        self._pid = None

    def __len__(self):
        return len(self.table)

    def _open(self):
        self._pid = os.getpid()
        self._lr, self._hr, self._code0, self._lr_pixel = {}, {}, {}, {}
        for name in self.table["scene"].unique():
            scene = self.scenes[name]
            self._lr[name] = open_raster(scene.lr_path)
            self._hr[name] = open_raster(scene.hr_path)
            self._code0[name] = scene_mask(scene) == MASK_USABLE
            self._lr_pixel[name] = (abs(self._lr[name].transform.a), abs(self._lr[name].transform.e))
        self._rng = np.random.default_rng(torch.initial_seed())

    def __getitem__(self, i):
        if self._pid != os.getpid():
            self._open()
        p = self.table.iloc[i]
        name, size, h = p["scene"], SCALE * PATCH_LR, self.halo
        lr = read_window_from(self._lr[name], p["row"], p["col"], PATCH_LR, PATCH_LR)
        hr = read_window_from(self._hr[name], p["hr_row"] - h, p["hr_col"] - h, size + 2 * h, size + 2 * h)
        dx, dy = self.shifts[name]
        c0 = lookup_lr(self._code0[name], p["hr_row"] - dy, size, p["hr_col"] - dx, size, HR_PIXEL_SIZE,
                       self._lr_pixel[name], False)
        hr_valid = valid_from_bands(hr)
        hr_n = np.where(hr_valid, normalize(harmonize(hr, *self.fits[name]), self.s_b, self.mu_b), np.float32(0))
        mode = int(self._rng.integers(AUG_MODES)) if self.augment_on else 0
        lr_n, hr_n, c0, hr_valid = augment([normalize(lr, self.s_b, self.mu_b), hr_n, c0[None], hr_valid[None]], mode)
        return {"lr": torch.from_numpy(lr_n), "hr": torch.from_numpy(hr_n), "c0": torch.from_numpy(c0),
                "hr_valid": torch.from_numpy(hr_valid), "scene": name, "region": p["region"], "aug_mode": mode,
                "idx": i}


def fold_train_dataset(fold, halo, augment_on):
    """Training patches of a fold with its normalization and each scene's HR harmonization and global shift.
    Returns (dataset, fold record)."""
    info = read_json(FOLDS_DIR / f"{fold}.json")
    table = pd.read_parquet(FOLDS_DIR / f"{fold}_train.parquet")
    outside = set(table["scene"]) - set(info["train_scenes"])
    if outside:
        raise ValueError(f"fold {fold}: patches outside the training scenes {sorted(outside)}")
    if (table["shift_source"] != "global").any():
        raise ValueError(f"fold {fold}: patches with a non-global shift")
    scenes = paired_scenes()
    radiometry = read_json(RADIOMETRY_PATH)
    global_shifts = read_json(GLOBAL_SHIFTS_PATH)
    fits, shifts = {}, {}
    for name in info["train_scenes"]:
        bands = radiometry[scenes[name].stem]["bands"]
        fits[name] = ([b["a"] for b in bands], [b["b"] for b in bands])
        shift = global_shifts[scenes[name].stem]
        shifts[name] = (shift["Dx_hr"], shift["Dy_hr"])
    return TrainPatchDataset(table, scenes, info["s_b"], info["mu_b"], fits, shifts, halo, augment_on), info


def weighted_sampler(weights, num_samples, seed):
    """Weighted sampler with replacement; its seeded generator state at a pseudo-epoch boundary allows resuming."""
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples, replacement=True,
                                 generator=generator)
