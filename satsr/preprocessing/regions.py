import numpy as np
from scipy import ndimage

from satsr.data.config.preprocessing_configs import INVALID, LAND, SHIP, WATER


def otsu(values):
    """Exact Otsu on 1-D values. Returns (threshold, eta): class 0 = values <= threshold, eta = between / total variance."""
    v = np.sort(np.asarray(values, np.float64))
    splits = np.flatnonzero(v[:-1] < v[1:])
    if splits.size == 0:
        raise ValueError("Otsu needs at least two distinct values")
    csum = np.cumsum(v)
    n0 = splits + 1.0
    n1 = v.size - n0
    mean0 = csum[splits] / n0
    mean1 = (csum[-1] - csum[splits]) / n1
    between = n0 * n1 * (mean0 - mean1) ** 2 / v.size ** 2
    best = int(np.argmax(between))
    threshold = 0.5 * (v[splits[best]] + v[splits[best] + 1])
    return float(threshold), float(between[best] / v.var())


def open_close(binary, size):
    """Square opening then closing; edge-replicated padding so the image border is not eroded."""
    structure = np.ones((size, size), bool)
    padded = np.pad(binary, size, mode="edge")
    padded = ndimage.binary_closing(ndimage.binary_opening(padded, structure), structure)
    return padded[size:-size, size:-size]


def local_std(image, window):
    mean = ndimage.uniform_filter(image.astype(np.float64), window)
    mean_sq = ndimage.uniform_filter(image.astype(np.float64) ** 2, window)
    return np.sqrt(np.clip(mean_sq - mean ** 2, 0.0, None))


def ship_mask(bright, valid, water, area_range):
    """Bright connected components lying entirely inside hole-filled water, with area in area_range (pixels)."""
    filled = ndimage.binary_fill_holes(water)
    labels, _ = ndimage.label(bright & valid)
    sizes = np.bincount(labels.ravel())
    inside = np.bincount(labels.ravel(), weights=filled.ravel(), minlength=sizes.size)
    keep = (inside == sizes) & (sizes >= area_range[0]) & (sizes <= area_range[1])
    keep[0] = False
    return keep[labels]


def classify_regions(band4, valid, composite, min_eta, water_range, ship_area, morph_size, texture_window, texture_eps):
    """Region map (INVALID / WATER / LAND / SHIP) of one scene, thresholds fitted on this scene only.

    Water = Otsu on band 4. If eta < min_eta or the water share is outside water_range, water = low texture
    (Otsu on log local std of the z-score composite) and band 4 <= its median. If that also fails, the map is
    still returned with status "failed" and the scene should be sampled uniformly.
    """
    b4_threshold, b4_eta = otsu(band4[valid])
    water = open_close((band4 <= b4_threshold) & valid, morph_size) & valid
    fraction = float(water.sum() / valid.sum())
    info = {"method": "otsu_band4", "threshold": b4_threshold, "eta": b4_eta, "water_fraction": fraction}
    passed = b4_eta >= min_eta and water_range[0] < fraction < water_range[1]
    if not passed:
        texture = np.log(local_std(composite, texture_window) + texture_eps)
        t_threshold, t_eta = otsu(texture[valid])
        band4_p50 = float(np.median(band4[valid]))
        water = open_close((texture < t_threshold) & (band4 <= band4_p50) & valid, morph_size) & valid
        fraction = float(water.sum() / valid.sum())
        passed = t_eta >= min_eta and water_range[0] < fraction < water_range[1]
        info = {"method": "texture", "threshold": t_threshold, "eta": t_eta, "water_fraction": fraction,
                "band4_p50": band4_p50, "rejected_otsu_band4": info}
    ship = ship_mask(band4 > b4_threshold, valid, water, ship_area)
    classes = np.full(band4.shape, INVALID, np.uint8)
    classes[valid & ~water] = LAND
    classes[water] = WATER
    classes[ship] = SHIP
    info.update(status="ok" if passed else "failed", band4_threshold=b4_threshold,
                land_fraction=float((classes == LAND).sum() / valid.sum()),
                ship_pixels=int(ship.sum()), ship_components=int(ndimage.label(ship)[1]))
    return classes, info
