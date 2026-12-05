"""Copy of an SR GeoTIFF on another CRS: cubic resampling onto a grid of the same pixel size whose edges are
multiples of the pixel (as gdalwarp -tap), written block by block so the image never sits in memory."""
import math

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from rasterio.windows import bounds as window_bounds

from satsr.utils.io.rasters import create_uint16_geotiff


def aligned_grid(src_crs, src_bounds, dst_crs, pixel):
    """Transform, width, height of the dst_crs grid with square `pixel` covering src_bounds, edges on multiples of
    the pixel."""
    left, bottom, right, top = transform_bounds(src_crs, dst_crs, *src_bounds, densify_pts=21)
    left, bottom = math.floor(left / pixel) * pixel, math.floor(bottom / pixel) * pixel
    right, top = math.ceil(right / pixel) * pixel, math.ceil(top / pixel) * pixel
    return from_origin(left, top, pixel, pixel), int(round((right - left) / pixel)), int(round((top - bottom) / pixel))


def reproject_uint16(src_path, dst_path, dst_crs, pixel, block, margin):
    """Warp src_path (UInt16, nodata 0) onto dst_crs block by block, cubic with exact transform and kernel scale 1 so
    the result does not depend on the block layout; returns (transform, width, height)."""
    with rasterio.open(src_path) as src:
        transform, width, height = aligned_grid(src.crs, src.bounds, dst_crs, pixel)
        with create_uint16_geotiff(dst_path, height, width, src.count, dst_crs, transform) as dst:
            for row in range(0, height, block):
                for col in range(0, width, block):
                    h, w = min(block, height - row), min(block, width - col)
                    out_bounds = window_bounds(Window(col, row, w, h), transform)
                    win = from_bounds(*transform_bounds(dst_crs, src.crs, *out_bounds, densify_pts=21), src.transform)
                    c0 = max(math.floor(win.col_off) - margin, 0)
                    r0 = max(math.floor(win.row_off) - margin, 0)
                    c1 = min(math.ceil(win.col_off + win.width) + margin, src.width)
                    r1 = min(math.ceil(win.row_off + win.height) + margin, src.height)
                    out = np.zeros((src.count, h, w), np.uint16)
                    if c1 > c0 and r1 > r0:
                        src_win = Window(c0, r0, c1 - c0, r1 - r0)
                        warped = np.full((src.count, h, w), np.nan, np.float32)
                        reproject(src.read(window=src_win).astype(np.float32), warped,
                                  src_transform=src.window_transform(src_win), src_crs=src.crs, src_nodata=0,
                                  dst_transform=transform * Affine.translation(col, row), dst_crs=dst_crs,
                                  dst_nodata=np.nan, resampling=Resampling.cubic, tolerance=0,
                                  XSCALE="1", YSCALE="1")
                        valid = np.isfinite(warped).all(axis=0)
                        out = np.where(valid, np.clip(np.round(np.nan_to_num(warped)), 1, 65535), 0).astype(np.uint16)
                    dst.write(out, window=Window(col, row, w, h))
    return transform, width, height
