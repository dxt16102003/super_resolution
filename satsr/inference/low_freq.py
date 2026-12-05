"""Low-frequency splice with bicubic: SR' = SR + L(bicubic - SR), the high frequencies of SR on the low frequencies
of bicubic; L = bicubic x6 of a Gaussian-smoothed 6x6 cell average over valid pixels."""
import numpy as np
from scipy.ndimage import gaussian_filter

from satsr.data.config.general_configs import SCALE
from satsr.inference.tiled import bicubic_upsample
from satsr.utils.arrays import valid_from_bands


def low_pass(x, valid, sigma_lr):
    """L(x) for x (bands, H, W) on the HR grid, H and W multiples of 6: G * sum(x * valid) / G * sum(valid) over
    6x6 cells, then bicubic x6. Cells with no valid pixel in reach give 0. float32 (bands, H, W)."""
    bands, h, w = x.shape
    if h % SCALE or w % SCALE:
        raise ValueError(f"low_pass needs sizes that are multiples of {SCALE}, got {h} x {w}")
    v = valid.astype(np.float64)
    cells = (h // SCALE, SCALE, w // SCALE, SCALE)
    weight = gaussian_filter(v.reshape(cells).sum(axis=(1, 3)), sigma_lr, mode="reflect")
    sums = np.stack([gaussian_filter((x[b] * v).reshape(cells).sum(axis=(1, 3)), sigma_lr, mode="reflect")
                     for b in range(bands)])
    pooled = np.where(weight > 1e-6, sums / np.maximum(weight, 1e-6), 0.0)
    return bicubic_upsample(pooled, SCALE)


def lfa_tile_fn(predict_fn, sigma_lr):
    """Tile predict_fn (LR DN -> x6 DN, before g) followed by the splice with the bicubic of the same tile."""
    def predict(tile):
        sr = predict_fn(tile)
        valid = np.repeat(np.repeat(valid_from_bands(tile), SCALE, axis=0), SCALE, axis=1)
        return sr + low_pass(bicubic_upsample(tile, SCALE) - sr, valid, sigma_lr)
    return predict
