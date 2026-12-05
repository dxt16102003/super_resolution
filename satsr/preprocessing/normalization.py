"""Per-band model-input normalization x_n = x / s_b - mu_b and its inverse. s_b and mu_b are fitted on the fold's
training scenes only and travel with the weights, so inference reuses them unchanged."""
import numpy as np


def _per_band(values):
    return np.asarray(values, np.float64).reshape(-1, 1, 1)


def normalize(x, s_b, mu_b):
    """x (..., bands, H, W) in DN (LR or harmonized HR) -> float32 x / s_b - mu_b. Computed in float64 so the
    only rounding is the final cast."""
    return (x.astype(np.float64) / _per_band(s_b) - _per_band(mu_b)).astype(np.float32)


def denormalize(x_n, s_b, mu_b):
    """Inverse of normalize: float32 (x_n + mu_b) * s_b, computed in float64. Rounding and clipping to UInt16 is
    left to the caller."""
    return ((x_n.astype(np.float64) + _per_band(mu_b)) * _per_band(s_b)).astype(np.float32)
