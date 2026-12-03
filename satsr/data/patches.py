"""Where to cut training patches and fixed validation tiles, and how to weight patches when sampling."""
import numpy as np

from satsr.data.config.preprocessing_configs import INVALID, SHIP, WATER


def hr_window_origin(lr_transform, hr_transform, row, col, shift_east_m, shift_south_m, hr_pixel):
    """HR (row, col) of the window for LR patch (row, col): LR top-left corner in map coordinates plus the
    registration shift, rounded to the nearest whole HR pixel (half-to-even). HR is never resampled."""
    x = lr_transform.c + col * lr_transform.a + shift_east_m
    y = lr_transform.f + row * lr_transform.e - shift_south_m
    return int(np.round((hr_transform.f - y) / hr_pixel)), int(np.round((x - hr_transform.c) / hr_pixel))


def window_inside(hr_row, hr_col, size, hr_height, hr_width):
    return hr_row >= 0 and hr_col >= 0 and hr_row + size <= hr_height and hr_col + size <= hr_width


def patch_water_fraction(regions, row, col, size):
    """Share of water (ships included) among the valid region-map pixels of one LR patch; 0 if none valid."""
    patch = regions[row:row + size, col:col + size]
    valid = patch != INVALID
    return float(np.isin(patch[valid], (WATER, SHIP)).mean()) if valid.any() else 0.0


def region_class(water_fraction, water_min, land_max):
    """water if > water_min, land if < land_max, otherwise mixed."""
    if water_fraction > water_min:
        return "water"
    if water_fraction < land_max:
        return "land"
    return "mixed"


def sampling_weights(classes):
    """Weights so each class present gets an equal share (1/3 each when all three exist)."""
    classes = np.asarray(classes)
    names, counts = np.unique(classes, return_counts=True)
    per_class = {name: 1.0 / (len(names) * count) for name, count in zip(names, counts)}
    return np.array([per_class[c] for c in classes])


def select_val_tiles(mask, block, min_usable, max_tiles):
    """Fixed validation tiles from the mask only: whole block x block LR blocks aligned to the LR origin with
    >= min_usable code-0 pixels, in raster order, then evenly spaced picks at indices round(k * M / max_tiles),
    k = 0..max_tiles-1 (duplicates removed when M < max_tiles). Returns [(row, col, usable_fraction)] and M."""
    kept = []
    for r in range(0, mask.shape[0] - block + 1, block):
        for c in range(0, mask.shape[1] - block + 1, block):
            usable = float((mask[r:r + block, c:c + block] == 0).mean())
            if usable >= min_usable:
                kept.append((r, c, usable))
    m = len(kept)
    picks = sorted({int(np.round(k * m / max_tiles)) for k in range(max_tiles)} & set(range(m)))
    return [kept[i] for i in picks], m
