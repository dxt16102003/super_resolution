import numpy as np


def trimmed(x, y, lo, hi):
    """Drop points in the outer lo/hi percentile tails of either variable."""
    xl, xh = np.percentile(x, [lo, hi])
    yl, yh = np.percentile(y, [lo, hi])
    keep = (x >= xl) & (x <= xh) & (y >= yl) & (y <= yh)
    return x[keep], y[keep]


def theil_sen(x, y, n_pairs, rng):
    """y = a*x + b from random point pairs: a = median pair slope, b = median(y - a*x). Memory stays O(n_pairs)."""
    i = rng.integers(0, x.size, n_pairs)
    j = rng.integers(0, x.size, n_pairs)
    dx = x[j] - x[i]
    ok = np.abs(dx) > 1e-6
    if ok.sum() < 100:
        raise ValueError("Theil-Sen: fewer than 100 usable point pairs")
    a = float(np.median((y[j] - y[i])[ok] / dx[ok]))
    return a, float(np.median(y - a * x))


def fit_bands(lr, hr_down, usable, n_points, n_pairs, trim, rng):
    """Per-band fit HR_down = a*LR + b on one random sample of usable pixels shared by all bands.
    rng draws in a fixed order (pixel sample, then pairs band by band), so a seed reproduces the fit."""
    idx = np.flatnonzero(usable.ravel())
    if idx.size > n_points:
        idx = rng.choice(idx, n_points, replace=False)
    fits = []
    for band in range(lr.shape[0]):
        x_all = lr[band].ravel()[idx].astype(np.float64)
        y_all = hr_down[band].ravel()[idx].astype(np.float64)
        x, y = trimmed(x_all, y_all, *trim)
        a, b = theil_sen(x, y, n_pairs, rng)
        fits.append({"band": band + 1, "a": a, "b": b, "n_fit": int(x.size),
                     "median_abs_residual": float(np.median(np.abs(y_all - (a * x_all + b))))})
    return fits


def harmonize(hr, a, b):
    """Training target HR_t = (HR - b) / a per band (HR brought to LR radiometry); a, b over bands. float32."""
    a = np.asarray(a, np.float32).reshape(-1, 1, 1)
    b = np.asarray(b, np.float32).reshape(-1, 1, 1)
    return (hr.astype(np.float32) - b) / a
