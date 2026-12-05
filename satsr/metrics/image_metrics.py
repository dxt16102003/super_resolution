"""Image metrics on DN arrays: cPSNR, SSIM, SAM, ERGAS and the per-band PSNR summary."""
import numpy as np
from scipy import ndimage

from satsr.metrics.moments import MY, bias_fit, mse_bias_corrected, mse_raw, psnr


def cpsnr_moments(sr, hr_padded, mask, mask_padded, max_shift):
    """cPSNR moments (PROBA-V definition) of d = HR(p + (u, v)) - SR(p) for every shift; HR and its mask carry
    max_shift extra px on each side. Returns (2s+1, 2s+1, bands, 6)."""
    s = max_shift
    h, w = mask.shape
    sr = sr.astype(np.float64)
    out = np.zeros((2 * s + 1, 2 * s + 1, sr.shape[0], 6))
    for i, v in enumerate(range(-s, s + 1)):
        for j, u in enumerate(range(-s, s + 1)):
            valid = mask & mask_padded[s + v:s + v + h, s + u:s + u + w]
            n = valid.sum()
            if n == 0:
                continue
            d = np.where(valid, hr_padded[:, s + v:s + v + h, s + u:s + u + w] - sr, 0.0)
            mean = d.sum(axis=(1, 2)) / n
            m2 = (d * d).sum(axis=(1, 2)) - n * mean * mean
            out[i, j] = np.stack([np.full_like(mean, n), mean, mean, m2, m2, m2], axis=1)
    return out


def cpsnr_from_moments(m, data_range):
    """cPSNR per band (bias removed per band) at ONE shift (u, v) for all bands: the best band-mean PSNR."""
    s = (m.shape[0] - 1) // 2
    with np.errstate(divide="ignore", invalid="ignore"):
        per = psnr(m[..., 3] / m[..., 0], data_range)  # (2s+1, 2s+1, bands)
    per = np.where(m[..., 0] > 0, per, -np.inf)
    i, j = np.unravel_index(np.argmax(per.mean(axis=2)), per.shape[:2])
    return {"cpsnr": per[i, j], "shift_uv": (int(j - s), int(i - s))}


def ssim_map(x, y, data_range, sigma=1.5, radius=5, k1=0.01, k2=0.03):
    """SSIM map of one band, Gaussian window (2*radius+1)^2 with std sigma (Wang et al. 2004)."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    blur = lambda a: ndimage.gaussian_filter(a, sigma, truncate=radius / sigma, mode="reflect")  # noqa: E731
    mx, my = blur(x), blur(y)
    vx = blur(x * x) - mx * mx
    vy = blur(y * y) - my * my
    cxy = blur(x * y) - mx * my
    c1, c2 = (k1 * data_range) ** 2, (k2 * data_range) ** 2
    return ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def sam_sums(x, y, mask):
    """Sum of spectral angles (degrees) and pixel count over mask; pixels with a zero vector are skipped."""
    xs = x[:, mask].astype(np.float64)
    ys = y[:, mask].astype(np.float64)
    norm = np.linalg.norm(xs, axis=0) * np.linalg.norm(ys, axis=0)
    ok = norm > 0
    cos = np.clip((xs[:, ok] * ys[:, ok]).sum(axis=0) / norm[ok], -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)).sum()), int(ok.sum())


def ergas(m, ratio):
    """100 * (h/l) * sqrt(mean_b RMSE_b^2 / mu_b^2), mu_b = mean of the reference (HR)."""
    return float(100 * ratio * np.sqrt(np.mean(mse_raw(m) / m[..., MY] ** 2)))


def summary(m, data_range):
    """Per-band raw PSNR, PSNR-bc and the bias-correction coefficients (a, b) from merged moments."""
    a, b = bias_fit(m)
    return {"psnr_raw": psnr(mse_raw(m), data_range), "psnr_bc": psnr(mse_bias_corrected(m), data_range),
            "bc_a": a, "bc_b": b}
