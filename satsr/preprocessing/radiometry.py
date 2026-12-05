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
    a = float(np.median((y[j] - y[i])[ok] / dx[ok]))
    return a, float(np.median(y - a * x))


def balanced_sample(usable, water, per_class, rng):
    """Flat pixel indices: the same number of usable water and usable non-water pixels, n = min(per_class, size
    of the smaller class), drawn without replacement. Keeps a scene dominated by one class from setting the line."""
    classes = [np.flatnonzero((usable & water).ravel()), np.flatnonzero((usable & ~water).ravel())]
    n = min(per_class, classes[0].size, classes[1].size)
    return np.concatenate([rng.choice(c, n, replace=False) for c in classes])


def class_residuals(x, y, a, b, water):
    """Median |y - (a*x + b)| over all points, the water points and the non-water points."""
    r = np.abs(y - (a * x + b))
    return {"median_abs_residual": float(np.median(r)), "median_abs_residual_water": float(np.median(r[water])),
            "median_abs_residual_not_water": float(np.median(r[~water]))}


def fit_bands(lr, hr_down, idx, water, n_pairs, trim, rng):
    """Per-band fit HR_down = a*LR + b on the pixel sample idx (flat indices) shared by all bands; water: bool per
    sampled pixel, used only for the residual report. rng draws the pairs band by band, so a seed reproduces the fit."""
    fits = []
    for band in range(lr.shape[0]):
        x_all = lr[band].ravel()[idx].astype(np.float64)
        y_all = hr_down[band].ravel()[idx].astype(np.float64)
        x, y = trimmed(x_all, y_all, *trim)
        a, b = theil_sen(x, y, n_pairs, rng)
        fits.append({"band": band + 1, "a": a, "b": b, "n_fit": int(x.size)}
                    | class_residuals(x_all, y_all, a, b, water))
    return fits


def harmonize(hr, a, b):
    """Training target HR_t = (HR - b) / a per band (HR brought to LR radiometry); a, b over bands. float32."""
    a = np.asarray(a, np.float32).reshape(-1, 1, 1)
    b = np.asarray(b, np.float32).reshape(-1, 1, 1)
    return (hr.astype(np.float32) - b) / a
