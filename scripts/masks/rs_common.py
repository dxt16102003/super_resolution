"""Raster helpers of the mask tools: file listing, display stretch, report tables; never writes next to the inputs."""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np

# Stop GDAL from writing .aux.xml statistics side-car files into the data folder.
os.environ.setdefault("GDAL_PAM_ENABLED", "NO")

import rasterio  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402

TIF_EXT = {".tif", ".tiff"}


def find_tifs(paths):
    """Return sorted .tif/.tiff files from a list of files and/or folders (recursive)."""
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += [f for f in p.rglob("*") if f.suffix.lower() in TIF_EXT and f.is_file()
                    and not f.stem.endswith(("_mask", "_sr", "_sr_native"))]
        elif p.is_file() and p.suffix.lower() in TIF_EXT:
            out.append(p)
        else:
            print(f"[warn] not a .tif file or folder, skipped: {p}")
    return sorted(set(out))


def colorinterp_names(ds):
    return [ci.name for ci in ds.colorinterp]


def _norm(s):
    return re.sub(r"[\s\-]+", "_", (s or "").strip().lower())


def verified_rgb_indices(ds):
    """1-based (r, g, b) band indexes if the FILE declares them, else None.

    Returns (indexes, source_text). Accepted evidence, in order:
      1. ColorInterp contains exactly one red, one green and one blue band.
      2. Band descriptions contain exactly one each of 'red', 'green', 'blue'
         (exact match after lower-casing; 'green_i', 'coastal_blue', 'red_edge'
         do NOT match on purpose).
    """
    ci = colorinterp_names(ds)
    idx = {c: [i + 1 for i, n in enumerate(ci) if n == c] for c in ("red", "green", "blue")}
    if all(len(v) == 1 for v in idx.values()):
        return (idx["red"][0], idx["green"][0], idx["blue"][0]), "ColorInterp declared in file"
    desc = [_norm(d) for d in ds.descriptions]
    idx = {c: [i + 1 for i, d in enumerate(desc) if d == c] for c in ("red", "green", "blue")}
    if all(len(v) == 1 for v in idx.values()):
        return (idx["red"][0], idx["green"][0], idx["blue"][0]), "band descriptions in file"
    return None, "band order NOT declared in file (ColorInterp=" + ",".join(ci) + ")"


def parse_rgb_arg(text, count):
    if not text:
        return None
    parts = [int(x) for x in text.split(",")]
    if len(parts) != 3 or not all(1 <= p <= count for p in parts):
        raise SystemExit(f"--rgb must be 3 band numbers between 1 and {count}, got {text!r}")
    return tuple(parts)


def decimated_shape(height, width, max_dim):
    f = max(1.0, max(height, width) / float(max_dim))
    return max(1, int(math.ceil(height / f))), max(1, int(math.ceil(width / f))), f


def read_decimated(ds, max_dim=2000, indexes=None, resampling=Resampling.average):
    """Read bands reduced so the longest side is <= max_dim.

    Returns (data float32 array (C,H,W) with NaN where invalid, factor).
    Validity comes from GDAL masks (nodata value, alpha band or internal mask).
    """
    indexes = list(indexes or range(1, ds.count + 1))
    h, w, f = decimated_shape(ds.height, ds.width, max_dim)
    data = ds.read(indexes, out_shape=(len(indexes), h, w), resampling=resampling).astype(np.float32)
    masks = ds.read_masks(indexes, out_shape=(len(indexes), h, w), resampling=Resampling.nearest)
    data[masks == 0] = np.nan
    return data, f


def stretch(band, p_lo=2.0, p_hi=98.0):
    """Percentile stretch of one band (NaN = invalid) to 0..1. Returns (img, lo, hi)."""
    v = band[np.isfinite(band)]
    if v.size == 0:
        return np.full(band.shape, np.nan, np.float32), float("nan"), float("nan")
    lo, hi = np.percentile(v, [p_lo, p_hi])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((band - lo) / (hi - lo), 0, 1)
    return out.astype(np.float32), float(lo), float(hi)


def rgb_image(data3, p_lo=2.0, p_hi=98.0):
    """(3,H,W) NaN-masked -> (H,W,3) 0..1 with invalid pixels shown magenta."""
    chans, limits = [], []
    for b in data3:
        s, lo, hi = stretch(b, p_lo, p_hi)
        chans.append(s)
        limits.append((lo, hi))
    img = np.dstack(chans)
    bad = ~np.isfinite(img).all(axis=2)
    img = np.nan_to_num(img, nan=0.0)
    img[bad] = (1.0, 0.0, 1.0)
    return img, limits


def dtype_max(dtype):
    dt = np.dtype(dtype)
    return int(np.iinfo(dt).max) if np.issubdtype(dt, np.integer) else None


def pixel_size(ds):
    """(xres, yres) exactly as stored in the geotransform (signed), plus rotation flag."""
    t = ds.transform
    return t.a, t.e, (t.b != 0 or t.d != 0)


def fmt(x, nd=6):
    if x is None:
        return "None"
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return f"{x:.{nd}f}".rstrip("0").rstrip(".") if abs(x) < 1e12 else f"{x:.6g}"
    return str(x)


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    return "\n".join(out)
