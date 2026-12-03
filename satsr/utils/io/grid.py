import numpy as np
from rasterio.transform import Affine


def output_grid(lr_transform, lr_width, lr_height, hr_pixel):
    """SR output grid: pixel exactly hr_pixel, origin = LR origin, size = round(LR extent / hr_pixel).
    Returns (transform, width, height)."""
    width = int(round(lr_width * abs(lr_transform.a) / hr_pixel))
    height = int(round(lr_height * abs(lr_transform.e) / hr_pixel))
    return Affine(hr_pixel, 0.0, lr_transform.c, 0.0, -hr_pixel, lr_transform.f), width, height


def hr_offset(lr_index, lr_pixel, hr_pixel):
    """Row/col on the hr_pixel grid of an LR row/col edge, by map coordinates (rounded)."""
    return int(round(lr_index * lr_pixel / hr_pixel))


def lr_index_for_hr(start, count, hr_pixel, lr_pixel, lr_size):
    """LR row (or col) containing the centre of each HR row start..start+count-1, by map coordinates.
    The LR pixel is not exactly 6 HR pixels, so i // 6 would drift. Returns (index clipped to the LR raster,
    inside flag)."""
    centres = (np.arange(start, start + count) + 0.5) * hr_pixel
    index = np.floor(centres / lr_pixel).astype(np.int64)
    inside = (index >= 0) & (index < lr_size)
    return np.clip(index, 0, lr_size - 1), inside


def lookup_lr(array2d, row_start, n_rows, col_start, n_cols, hr_pixel, lr_pixel_xy, fill):
    """Value of an LR-grid 2-D array at every HR pixel of a window (nearest by coordinates); fill outside."""
    rows, rows_in = lr_index_for_hr(row_start, n_rows, hr_pixel, lr_pixel_xy[1], array2d.shape[0])
    cols, cols_in = lr_index_for_hr(col_start, n_cols, hr_pixel, lr_pixel_xy[0], array2d.shape[1])
    out = array2d[np.ix_(rows, cols)]
    return np.where(rows_in[:, None] & cols_in[None, :], out, fill)
