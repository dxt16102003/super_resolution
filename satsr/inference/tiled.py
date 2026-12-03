import numpy as np
import torch
import torch.nn.functional as F
from rasterio.windows import Window

from satsr.utils.arrays import valid_from_bands
from satsr.utils.io.grid import hr_offset, lookup_lr, output_grid
from satsr.utils.io.rasters import create_uint16_geotiff, read_array, read_grid


def bicubic_upsample(tile, scale):
    """Bicubic baseline: per-band bicubic x scale of one LR tile (bands, h, w) in DN with torch F.interpolate,
    align_corners=False. Returns float32 (bands, scale*h, scale*w)."""
    t = torch.from_numpy(np.ascontiguousarray(tile, dtype=np.float32))[None]
    with torch.no_grad():
        return F.interpolate(t, scale_factor=scale, mode="bicubic", align_corners=False)[0].numpy()


def tile_starts(size, tile, overlap):
    """Tile origins with `overlap` px shared on each side (step = tile - 2*overlap); last tile ends at size."""
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile, tile - 2 * overlap))
    return starts + [size - tile]


def ramp(n, width):
    """1-D blending weight: rises linearly over `width` px from each edge; never 0."""
    i = np.arange(n) + 0.5
    return np.clip(np.minimum(i, n - i) / width, 1e-3, 1.0).astype(np.float32)


class _RowBlender:
    """Rolling buffer of weighted tile sums over the output rows still open to new tiles. Rows above the next
    tile row are finished: blended, mapped by g, rounded, set to 0 on LR nodata and written to the file."""

    def __init__(self, out, n_rows, width, height, g_a, g_b, lr_valid, lr_pixel, hr_pixel):
        self.out, self.width, self.height = out, width, height
        self.g_a = np.asarray(g_a, np.float32).reshape(-1, 1, 1)
        self.g_b = np.asarray(g_b, np.float32).reshape(-1, 1, 1)
        self.lr_valid, self.lr_pixel, self.hr_pixel = lr_valid, lr_pixel, hr_pixel
        self.acc = np.zeros((self.g_a.shape[0], n_rows, width), np.float32)
        self.wsum = np.zeros((n_rows, width), np.float32)
        self.start = 0                  # output row held at buffer row 0

    def add(self, pred, weight, row, col):
        ph = min(pred.shape[1], self.height - row)
        pw = min(pred.shape[2], self.width - col)
        rr = row - self.start
        self.acc[:, rr:rr + ph, col:col + pw] += pred[:, :ph, :pw] * weight[:ph, :pw]
        self.wsum[rr:rr + ph, col:col + pw] += weight[:ph, :pw]

    def flush(self, stop):
        """Write output rows start..stop-1 and slide the buffer down."""
        cap = self.wsum.shape[0]
        while self.start < stop:
            n = min(stop - self.start, cap)
            weights = self.wsum[:n]
            values = np.where(weights > 0, self.acc[:, :n] / np.maximum(weights, 1e-12), 0.0)
            values = np.clip(np.round(self.g_a * values + self.g_b), 1, 65535)
            valid = lookup_lr(self.lr_valid, self.start, n, 0, self.width, self.hr_pixel, self.lr_pixel, False) \
                & (weights > 0)
            self.out.write(np.where(valid, values, 0).astype(np.uint16), window=Window(0, self.start, self.width, n))
            self.acc[:, :cap - n] = self.acc[:, n:]
            self.acc[:, cap - n:] = 0
            self.wsum[:cap - n] = self.wsum[n:]
            self.wsum[cap - n:] = 0
            self.start += n


def predict_tiled(lr_path, out_path, predict_fn, g_a, g_b, scale, hr_pixel, tile, overlap):
    """Super-resolve one LR GeoTIFF tile by tile into a UInt16 GeoTIFF on the exact hr_pixel grid.

    predict_fn maps an LR tile (DN) to a scale-times larger tile (DN). Tiles are placed on the output grid by
    map coordinates and overlaps are ramp-blended; then g(x) = a*x + b per band, rounding, valid pixels
    clipped to [1, 65535] and 0 wherever the LR pixel underneath is nodata. Output rows are written as soon as
    no later tile reaches them, so the full image never sits in memory. Returns the output grid."""
    grid = read_grid(lr_path)
    lr = read_array(lr_path)
    lr_valid = valid_from_bands(lr)
    transform, width, height = output_grid(grid.transform, grid.width, grid.height, hr_pixel)
    lr_pixel = (abs(grid.transform.a), abs(grid.transform.e))
    with create_uint16_geotiff(out_path, height, width, lr.shape[0], grid.crs, transform) as out:
        blender = _RowBlender(out, scale * tile + 2 * scale, width, height, g_a, g_b, lr_valid, lr_pixel, hr_pixel)
        for r in tile_starts(grid.height, tile, overlap):
            row_out = hr_offset(r, lr_pixel[1], hr_pixel)
            blender.flush(row_out)
            for c in tile_starts(grid.width, tile, overlap):
                h, w = min(tile, grid.height - r), min(tile, grid.width - c)
                if not lr_valid[r:r + h, c:c + w].any():
                    continue
                pred = predict_fn(lr[:, r:r + h, c:c + w].astype(np.float32))
                weight = np.outer(ramp(pred.shape[1], scale * overlap), ramp(pred.shape[2], scale * overlap))
                blender.add(pred, weight, row_out, hr_offset(c, lr_pixel[0], hr_pixel))
        blender.flush(height)
    return {"transform": transform, "width": width, "height": height, "crs": grid.crs}
