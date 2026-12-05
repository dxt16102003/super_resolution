"""Shared helpers of make_masks.py: LR-HR pair on the LR grid, global shift, alignment and binary morphology."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

import rs_common  # noqa: F401  (sets GDAL_PAM_ENABLED=NO)
from pair_check import bounds_in, center_crop, inner_window, intersect, phase_corr, zcomposite


def load_pair_on_lr_grid(lr_path, hr_path):
    """Return dict with lr (C,h,w), hrd (C,h,w), valid masks, transform, crs, window."""
    with rasterio.open(lr_path) as lr, rasterio.open(hr_path) as hr:
        if lr.crs != hr.crs:
            raise ValueError(f"CRS differ: {lr.crs} vs {hr.crs}")
        inter = intersect(bounds_in(lr, lr.crs), bounds_in(hr, lr.crs))
        win = inner_window(lr, inter)
        h, w = int(win.height), int(win.width)
        t = lr.window_transform(win)
        lrd = lr.read(window=win).astype(np.float32)
        lrv = lr.read_masks(window=win) > 0
        lrd[~lrv] = np.nan
        hrd = np.full((hr.count, h, w), np.nan, np.float32)
        for b in range(1, hr.count + 1):
            reproject(source=rasterio.band(hr, b), destination=hrd[b - 1],
                      src_transform=hr.transform, src_crs=hr.crs, src_nodata=hr.nodata,
                      dst_transform=t, dst_crs=lr.crs, dst_nodata=np.nan,
                      resampling=Resampling.average)
        out = dict(lr=lrd, hrd=hrd, transform=t, crs=lr.crs, window=win,
                   lr_px=(abs(lr.transform.a), abs(lr.transform.e)),
                   hr_px=(abs(hr.transform.a), abs(hr.transform.e)),
                   lr_count=lr.count, hr_count=hr.count)
    out["lr_valid"] = np.isfinite(out["lr"]).all(axis=0)
    out["hr_valid"] = np.isfinite(out["hrd"]).all(axis=0)
    out["both"] = out["lr_valid"] & out["hr_valid"]
    return out


def estimate_global_shift(P, max_shift=15, max_corr=4096):
    """Shift of HR relative to LR in LR pixels (dx east, dy south) + PSR (pair_check convention)."""
    A = zcomposite(np.nan_to_num(P["lr"]), P["both"])
    B = zcomposite(np.nan_to_num(P["hrd"]), P["both"])
    sl = center_crop(A, max_corr)
    dx, dy, _, psr = phase_corr(A[sl], B[sl], P["both"][sl], max_shift)
    return dx, dy, psr


def fourier_shift(img, sx, sy):
    """Shift a 2-D array content by (+sx right, +sy down) pixels, sub-pixel, periodic."""
    h, w = img.shape
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    F = np.fft.fft2(img)
    return np.real(np.fft.ifft2(F * np.exp(-2j * np.pi * (kx * sx + ky * sy)))).astype(np.float32)


def align_hr_to_lr(P, dx, dy):
    """Move HR-on-LR-grid content by (-round(dx), -round(dy)) LR px so it lines up with LR.

    Integer shift on purpose: no interpolation ringing near nodata; residual <= 0.5 LR px (1.5 m),
    small compared with the Gaussian smoothing and dilation used by the mask.
    """
    sx, sy = -int(round(dx)), -int(round(dy))
    if sx == 0 and sy == 0:
        return P
    hrd = np.roll(P["hrd"], (sy, sx), axis=(1, 2))
    v = np.roll(P["hr_valid"], (sy, sx), axis=(0, 1))
    if sy > 0:
        v[:sy, :] = False
    elif sy < 0:
        v[sy:, :] = False
    if sx > 0:
        v[:, :sx] = False
    elif sx < 0:
        v[:, sx:] = False
    hrd[:, ~v] = np.nan
    P["hrd"], P["hr_valid"] = hrd, v
    P["both"] = P["lr_valid"] & v
    P["applied_shift_lr_px"] = (-sx, -sy)
    return P


def theil_sen(x, y, n_pairs=200_000, rng=None):
    """Robust line y = a*x + b from random point pairs (median slope). numpy only."""
    rng = rng or np.random.default_rng(0)
    n = x.size
    if n < 50:
        return float("nan"), float("nan")
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    dxv = x[j] - x[i]
    ok = np.abs(dxv) > 1e-6
    if ok.sum() < 100:
        return float("nan"), float("nan")
    a = float(np.median((y[j] - y[i])[ok] / dxv[ok]))
    b = float(np.median(y - a * x))
    return a, b


def trimmed(x, y, lo=5, hi=95):
    """Drop pixels in the outer tails of either variable."""
    xl, xh = np.percentile(x, [lo, hi])
    yl, yh = np.percentile(y, [lo, hi])
    k = (x >= xl) & (x <= xh) & (y >= yl) & (y <= yh)
    return x[k], y[k]


# ---------------------------------------------------------------- morphology (numpy only)
def _shift_or(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def dilate(m, r):
    return _shift_or(m, r) if r > 0 else m.copy()


def erode(m, r):
    return ~_shift_or(~m, r) if r > 0 else m.copy()


def remove_small(m, min_px):
    """Remove 4-connected True components smaller than min_px (GDAL sieve via rasterio, fast).
    The sieve also fills small False holes; '& m' keeps holes as they were, so only small True
    components are removed."""
    if min_px <= 1 or not m.any():
        return m
    from rasterio.features import sieve
    return m & sieve(m.astype(np.uint8), int(min_px), connectivity=4).astype(bool)
