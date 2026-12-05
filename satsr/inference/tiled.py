"""Tiled x6 prediction of an LR scene: bicubic baseline, model batches, ramp blending, g and UInt16 output."""
import numpy as np
import torch
import torch.nn.functional as F
from rasterio.windows import Window

from satsr.data.config.general_configs import SCALE
from satsr.preprocessing.normalization import denormalize, normalize
from satsr.utils.arrays import valid_from_bands
from satsr.utils.io.grid import hr_offset, lookup_lr, output_grid
from satsr.utils.io.rasters import create_uint16_geotiff, read_array, read_grid


def bicubic_upsample(tile, scale):
    """Bicubic baseline: per-band bicubic x scale of one LR tile (bands, h, w) in DN with torch F.interpolate,
    align_corners=False. Returns float32 (bands, scale*h, scale*w)."""
    t = torch.from_numpy(np.ascontiguousarray(tile, dtype=np.float32))[None]
    with torch.no_grad():
        return F.interpolate(t, scale_factor=scale, mode="bicubic", align_corners=False)[0].numpy()


def bicubic_batch(tiles):
    """Bicubic x SCALE of a batch of LR tiles (n, bands, h, w) in DN."""
    return np.stack([bicubic_upsample(t, SCALE) for t in tiles])


def _to_uint16(acc, wsum, g_a, g_b, lr_valid_out):
    """Blend weighted sums, map by g(x) = a*x + b, round and clip valid pixels to [1, 65535]; 0 elsewhere."""
    values = np.where(wsum > 0, acc / np.maximum(wsum, 1e-12), 0.0)
    values = np.clip(np.round(g_a * values + g_b), 1, 65535)
    return np.where(lr_valid_out & (wsum > 0), values, 0).astype(np.uint16)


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
            lr_valid = lookup_lr(self.lr_valid, self.start, n, 0, self.width, self.hr_pixel, self.lr_pixel, False)
            self.out.write(_to_uint16(self.acc[:, :n], self.wsum[:n], self.g_a, self.g_b, lr_valid),
                           window=Window(0, self.start, self.width, n))
            self.acc[:, :cap - n] = self.acc[:, n:]
            self.acc[:, cap - n:] = 0
            self.wsum[:cap - n] = self.wsum[n:]
            self.wsum[cap - n:] = 0
            self.start += n


def predict_tiled(lr_path, out_path, predict_fn, g_a, g_b, scale, hr_pixel, tile, overlap):
    """Super-resolve an LR GeoTIFF tile by tile (predict_fn: LR tile DN -> x scale DN) into a UInt16 GeoTIFF on the
    hr_pixel grid, overlaps ramp-blended, then g, rounding and 0 on LR nodata; returns the output grid."""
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


def predict_window(lr, grid, rows, cols, predict_batch_fn, g_a, g_b, scale, hr_pixel, tile, overlap, batch_size):
    """UInt16 output window rows x cols exactly as predict_tiled writes it, from the whole LR scene `lr` (DN);
    predict_batch_fn: (n, bands, h, w) DN -> (n, bands, scale*h, scale*w), called on the overlapping tiles only."""
    lr_valid = valid_from_bands(lr)
    _, width, height = output_grid(grid.transform, grid.width, grid.height, hr_pixel)
    lr_pixel = (abs(grid.transform.a), abs(grid.transform.e))
    (r0, r1), (c0, c1) = rows, cols
    jobs = []
    for r in tile_starts(grid.height, tile, overlap):
        row_out = hr_offset(r, lr_pixel[1], hr_pixel)
        for c in tile_starts(grid.width, tile, overlap):
            h, w = min(tile, grid.height - r), min(tile, grid.width - c)
            col_out = hr_offset(c, lr_pixel[0], hr_pixel)
            if row_out >= r1 or row_out + scale * h <= r0 or col_out >= c1 or col_out + scale * w <= c0:
                continue
            if lr_valid[r:r + h, c:c + w].any():
                jobs.append((r, c, h, w, row_out, col_out))

    acc = np.zeros((lr.shape[0], r1 - r0, c1 - c0), np.float32)
    wsum = np.zeros((r1 - r0, c1 - c0), np.float32)
    for start in range(0, len(jobs), batch_size):
        part = jobs[start:start + batch_size]
        preds = predict_batch_fn(np.stack([lr[:, r:r + h, c:c + w].astype(np.float32) for r, c, h, w, _, _ in part]))
        for pred, (_, _, _, _, row_out, col_out) in zip(preds, part):
            weight = np.outer(ramp(pred.shape[1], scale * overlap), ramp(pred.shape[2], scale * overlap))
            ys, ye = max(row_out, r0), min(row_out + pred.shape[1], height, r1)
            xs, xe = max(col_out, c0), min(col_out + pred.shape[2], width, c1)
            src = (slice(ys - row_out, ye - row_out), slice(xs - col_out, xe - col_out))
            acc[:, ys - r0:ye - r0, xs - c0:xe - c0] += pred[:, src[0], src[1]] * weight[src]
            wsum[ys - r0:ye - r0, xs - c0:xe - c0] += weight[src]

    g_a = np.asarray(g_a, np.float32).reshape(-1, 1, 1)
    g_b = np.asarray(g_b, np.float32).reshape(-1, 1, 1)
    return _to_uint16(acc, wsum, g_a, g_b, lookup_lr(lr_valid, r0, r1 - r0, c0, c1 - c0, hr_pixel, lr_pixel, False))


def model_batch_fn(model, s_b, mu_b, device, dtype):
    """(n, bands, h, w) LR DN tiles -> (n, bands, 6h, 6w) float32 DN: normalize with the fold's training
    statistics, forward without gradient under autocast, back to DN. The caller puts the model in eval mode."""
    def predict(tiles):
        x = torch.from_numpy(normalize(tiles, s_b, mu_b)).to(device)
        with torch.no_grad(), torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            y = model(x)
        return denormalize(y.float().cpu().numpy(), s_b, mu_b)
    return predict
