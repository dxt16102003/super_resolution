from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from rasterio.windows import Window


class SceneFiles(NamedTuple):
    stem: str
    lr_path: Path
    hr_path: Optional[Path]


class GridInfo(NamedTuple):
    crs: object
    transform: object
    width: int
    height: int
    count: int
    bounds: tuple


def list_scene_files(lr_dir, hr_dir, lr_suffix, hr_suffix):
    """Pair LR and HR files by the name before the sensor suffix (HR None for the test scene; sidecars ignored)."""
    lr_files = {p.name[: -len(lr_suffix)]: p for p in sorted(Path(lr_dir).glob("*" + lr_suffix))}
    hr_files = {p.name[: -len(hr_suffix)]: p for p in sorted(Path(hr_dir).glob("*" + hr_suffix))}
    return [SceneFiles(stem, lr_files[stem], hr_files.get(stem)) for stem in sorted(lr_files)]


def raster_env():
    """GDAL environment that never writes .aux.xml next to the (read-only) raw files."""
    return rasterio.Env(GDAL_PAM_ENABLED="NO")


def read_grid(path):
    with rasterio.open(path) as ds:
        return GridInfo(ds.crs, ds.transform, ds.width, ds.height, ds.count, tuple(ds.bounds))


def read_tags(path):
    with rasterio.open(path) as ds:
        return ds.tags()


def read_array(path):
    with rasterio.open(path) as ds:
        return ds.read()


def iter_row_chunks(path, rows_per_chunk):
    """Yield (first_row, array of shape (bands, rows, width)) over full-width row blocks."""
    with rasterio.open(path) as ds:
        for row in range(0, ds.height, rows_per_chunk):
            window = Window(0, row, ds.width, min(rows_per_chunk, ds.height - row))
            yield row, ds.read(window=window)


def read_hr_down(hr_path, lr_grid, shift_east_m=0.0, shift_south_m=0.0, rows_per_chunk=768):
    """HR area-averaged onto the LR grid moved by (shift_east_m, shift_south_m), by map coordinates.
    An LR pixel is valid only if every HR pixel under it has all bands != 0, else NaN. float32 (bands, H_LR, W_LR)."""
    dst_transform = Affine.translation(shift_east_m, -shift_south_m) * lr_grid.transform
    shape = (lr_grid.height, lr_grid.width)
    with rasterio.open(hr_path) as ds:
        hr_valid = np.empty((ds.height, ds.width), np.uint8)
        for row in range(0, ds.height, rows_per_chunk):
            window = Window(0, row, ds.width, min(rows_per_chunk, ds.height - row))
            hr_valid[row:row + window.height] = (ds.read(window=window) != 0).all(axis=0)
        coverage = np.zeros(shape, np.float32)
        reproject(source=hr_valid, destination=coverage, src_transform=ds.transform, src_crs=ds.crs,
                  dst_transform=dst_transform, dst_crs=ds.crs, resampling=Resampling.average)
        del hr_valid
        out = np.full((ds.count,) + shape, np.nan, np.float32)
        for band in range(1, ds.count + 1):
            reproject(source=rasterio.band(ds, band), destination=out[band - 1], src_transform=ds.transform,
                      src_crs=ds.crs, src_nodata=0, dst_transform=dst_transform, dst_crs=ds.crs,
                      dst_nodata=np.nan, resampling=Resampling.average)
    out[:, coverage < 0.999] = np.nan
    return out


def open_raster(path):
    """Open a raster for reading and keep it open (the caller closes it), e.g. one handle per data loader worker."""
    with raster_env():
        return rasterio.open(path)


def read_window(path, row, col, height, width):
    """Read all bands of a window; pixels outside the raster are 0 (nodata)."""
    with rasterio.open(path) as ds:
        return read_window_from(ds, row, col, height, width)


def read_window_from(ds, row, col, height, width):
    """Read all bands of a window from an open dataset; pixels outside the raster are 0 (boundless read only then)."""
    window = Window(col, row, width, height)
    if row >= 0 and col >= 0 and row + height <= ds.height and col + width <= ds.width:
        return ds.read(window=window)
    return ds.read(window=window, boundless=True, fill_value=0)


def create_uint16_geotiff(path, height, width, count, crs, transform):
    """Open a tiled, compressed BigTIFF UInt16 (nodata 0) for windowed writing of SR output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return rasterio.open(path, "w", driver="GTiff", height=height, width=width, count=count, dtype="uint16",
                         crs=crs, transform=transform, nodata=0, tiled=True, blockxsize=512, blockysize=512,
                         compress="zstd", predictor=2, BIGTIFF="YES")


def write_png(path, rgb):
    """Write an (rows, cols, 3) uint8 array as PNG (no georeferencing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="PNG", height=rgb.shape[0], width=rgb.shape[1],
                       count=3, dtype="uint8") as ds:
        ds.write(rgb.transpose(2, 0, 1))


def write_raster(path, array, grid, nodata=None):
    """Write (bands, rows, cols) on the given grid as a tiled, deflate-compressed GeoTIFF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=grid.height, width=grid.width, count=array.shape[0],
                       dtype=array.dtype.name, crs=grid.crs, transform=grid.transform, nodata=nodata,
                       tiled=True, blockxsize=256, blockysize=256, compress="deflate") as ds:
        ds.write(array)
