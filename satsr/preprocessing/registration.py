import numpy as np


def phase_corr(a, b, valid, max_shift, upsample, exclude_half):
    """Displacement of b relative to a in pixels (dx east, dy south, sub-pixel), plus correlation peak and PSR.

    Hann-windowed normalised cross-power spectrum; integer peak searched within |d| <= max_shift, then refined
    by an upsampled DFT around it (Guizar-Sicairos et al. 2008). PSR = (peak - mean) / std of the correlation
    surface outside a (2 * exclude_half + 1)^2 box around the integer peak.
    """
    cross = _cross_power(a, b, valid)
    surface = np.real(np.fft.ifft2(cross))
    h, w = surface.shape
    py, px = _integer_peak(surface, max_shift)
    d0 = np.array([py if py <= h // 2 else py - h, px if px <= w // 2 else px - w], float)
    dy, dx = d0 + _subpixel_offset(cross, d0, upsample)
    peak = float(surface[py, px])
    return float(dx), float(dy), peak, _psr(surface, peak, py, px, exclude_half)


def _cross_power(a, b, valid):
    """Normalised cross-power spectrum of a and b (invalid pixels set to 0, Hann window applied)."""
    a = np.where(valid, a, 0).astype(np.float32)
    b = np.where(valid, b, 0).astype(np.float32)
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    cross = np.conj(np.fft.fft2(a * win)) * np.fft.fft2(b * win)
    cross /= np.abs(cross) + 1e-12
    return cross


def _integer_peak(surface, max_shift):
    """(row, col) of the surface maximum among circular shifts with |dy|, |dx| <= max_shift."""
    h, w = surface.shape
    yy = np.minimum(np.arange(h), h - np.arange(h))
    xx = np.minimum(np.arange(w), w - np.arange(w))
    searched = np.where((yy[:, None] <= max_shift) & (xx[None, :] <= max_shift), surface, -np.inf)
    return np.unravel_index(np.argmax(searched), surface.shape)


def _subpixel_offset(cross, d0, upsample):
    """(dy, dx) correction to the integer shift d0: argmax of the correlation evaluated on a 1/upsample px grid
    over a 1.5 x 1.5 px neighbourhood of d0 (matrix-multiply DFT, one axis at a time)."""
    h, w = cross.shape
    region = int(np.ceil(upsample * 1.5))
    centre = np.trunc(region / 2.0)
    offsets = centre - d0 * upsample
    data = cross.conj()
    for n_items, offset in ((w, offsets[1]), (h, offsets[0])):
        kernel = np.exp(-2j * np.pi * (np.arange(region) - offset)[:, None]
                        * np.fft.fftfreq(n_items, upsample)[None, :])
        data = np.tensordot(kernel, data, axes=(1, -1))
    upsampled = np.abs(data.conj())
    my, mx = np.unravel_index(np.argmax(upsampled), upsampled.shape)
    return (np.array([my, mx]) - centre) / upsample


def _psr(surface, peak, py, px, exclude_half):
    h, w = surface.shape
    side = np.ones_like(surface, bool)
    box = np.arange(-exclude_half, exclude_half + 1)
    side[np.ix_((py + box) % h, (px + box) % w)] = False
    rest = surface[side]
    return float((peak - rest.mean()) / (rest.std() + 1e-12))


def center_crop(shape, max_side):
    h, w = shape
    y0, x0 = max(0, (h - max_side) // 2), max(0, (w - max_side) // 2)
    return slice(y0, y0 + min(h, max_side)), slice(x0, x0 + min(w, max_side))


def patch_grid(height, width, patch, stride):
    """Top-left (row, col) of every patch fully inside the image, raster order."""
    return [(r, c) for r in range(0, height - patch + 1, stride) for c in range(0, width - patch + 1, stride)]


def drop_flags(psr, patch_minus_global, min_psr, max_dist):
    """Flag a patch whose own estimate is reliable (PSR >= min_psr) and disagrees with the global shift by
    more than max_dist LR px (Euclidean)."""
    return (np.asarray(psr) >= min_psr) & (np.asarray(patch_minus_global) > max_dist)


def to_hr_px(shift_lr, lr_pixel, hr_pixel):
    """LR-pixel shift -> HR pixels: exact float and integer rounded half-to-even (np.round)."""
    exact = np.asarray(shift_lr, float) * lr_pixel / hr_pixel
    return exact, np.round(exact).astype(int)


def residual_hr(estimate_hr, applied_hr, psr, min_psr):
    """Per patch |estimate - applied integer shift| in HR px, from (n, 2) estimates; NaN where PSR < min_psr."""
    estimate_hr = np.asarray(estimate_hr, float)
    distance = np.hypot(estimate_hr[:, 0] - applied_hr[0], estimate_hr[:, 1] - applied_hr[1])
    return np.where(np.asarray(psr) >= min_psr, distance, np.nan)
