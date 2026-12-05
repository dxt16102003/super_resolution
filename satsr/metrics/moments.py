"""Per-band centred moments of two images on a mask, their exact merge, and the PSNR derived from them."""
import numpy as np

# Last axis of a moment array: n, mean_x, mean_y, Cxx, Cyy, Cxy (centred sums, float64).
N, MX, MY, CXX, CYY, CXY = range(6)


def moments(x, y, mask):
    """Per-band centred moments of x vs y on mask. x, y: (bands, H, W); mask: (H, W) bool. -> (bands, 6)."""
    out = np.zeros((x.shape[0], 6))
    for b in range(x.shape[0]):
        xs = x[b][mask].astype(np.float64)
        ys = y[b][mask].astype(np.float64)
        if xs.size == 0:
            continue
        mx, my = xs.mean(), ys.mean()
        dx, dy = xs - mx, ys - my
        out[b] = (xs.size, mx, my, (dx * dx).sum(), (dy * dy).sum(), (dx * dy).sum())
    return out


def combine(stack):
    """Exact merge of moment arrays along axis 0 (Chan et al. parallel formula, any number of parts)."""
    stack = np.asarray(stack, np.float64)
    n = stack[..., N]
    total = n.sum(axis=0)
    safe = np.where(total > 0, total, 1.0)
    mx = (n * stack[..., MX]).sum(axis=0) / safe
    my = (n * stack[..., MY]).sum(axis=0) / safe
    ex, ey = stack[..., MX] - mx, stack[..., MY] - my
    out = np.empty(stack.shape[1:])
    out[..., N], out[..., MX], out[..., MY] = total, mx, my
    out[..., CXX] = (stack[..., CXX] + n * ex * ex).sum(axis=0)
    out[..., CYY] = (stack[..., CYY] + n * ey * ey).sum(axis=0)
    out[..., CXY] = (stack[..., CXY] + n * ex * ey).sum(axis=0)
    return out


def mse_raw(m):
    """Mean of (x - y)^2 per band."""
    n = m[..., N]
    return (m[..., CXX] + m[..., CYY] - 2 * m[..., CXY] + n * (m[..., MX] - m[..., MY]) ** 2) / n


def bias_fit(m):
    """Least-squares y ~ a*x + b per band (HR on output). Returns (a, b)."""
    a = m[..., CXY] / m[..., CXX]
    return a, m[..., MY] - a * m[..., MX]


def mse_bias_corrected(m):
    """Residual mean square after the per-band fit y ~ a*x + b (closed form)."""
    return (m[..., CYY] - m[..., CXY] ** 2 / m[..., CXX]) / m[..., N]


def psnr(mse, data_range):
    return 10 * np.log10(np.asarray(data_range, np.float64) ** 2 / mse)
