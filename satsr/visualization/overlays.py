import numpy as np

from satsr.data.config.preprocessing_configs import INVALID, SHIP, WATER
from satsr.data.config.visualization_configs import FLAG_COLORS, FLAG_MAP_CELL_PX, SHIP_COLOR, WATER_TINT


def patch_flag_map(df, shape, stride, min_psr, max_dist):
    """RGB uint8 on a grid of stride-sized cells (one cell per patch top-left): grey = PSR < min_psr,
    green = |patch - global| <= max_dist, red = flagged (PSR >= min_psr and > max_dist), black = no patch."""
    rgb = np.zeros((shape[0] // stride + 1, shape[1] // stride + 1, 3), np.uint8)
    for p in df.itertuples():
        if p.psr < min_psr:
            color = FLAG_COLORS["psr_low"]
        elif p.patch_minus_global_lr > max_dist:
            color = FLAG_COLORS["drop"]
        else:
            color = FLAG_COLORS["agree"]
        rgb[p.row // stride, p.col // stride] = color
    return np.repeat(np.repeat(rgb, FLAG_MAP_CELL_PX, axis=0), FLAG_MAP_CELL_PX, axis=1)


def region_overlay(band4, classes):
    """RGB uint8: band 4 stretched p2-p98 in gray, water tinted blue, ship red, invalid black, land untouched."""
    valid = classes != INVALID
    low, high = np.percentile(band4[valid], [2, 98])
    gray = np.clip((band4.astype(np.float64) - low) / max(high - low, 1e-6), 0.0, 1.0)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    is_water = classes == WATER
    rgb[is_water] = 0.5 * rgb[is_water] + 0.5 * WATER_TINT
    rgb[classes == SHIP] = SHIP_COLOR
    rgb[~valid] = 0.0
    return (rgb * 255).round().astype(np.uint8)
