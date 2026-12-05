"""Data range R_b of the PSNR metrics: a percentile of the valid HR pixels of the training scenes."""
import numpy as np

from satsr.utils.arrays import valid_from_bands
from satsr.utils.io.rasters import iter_row_chunks, read_grid


def percentile_from_histogram(hist, q):
    """Exact value at percentile q (0-100) of integer data from its full histogram (bin i = value i)."""
    cumulative = np.cumsum(hist, dtype=np.float64)
    return int(np.searchsorted(cumulative, q / 100 * cumulative[-1]))


def hr_histogram(hr_path, cache_path, bins):
    """Per-band full histogram of the valid HR pixels, cached at cache_path (delete it if the HR file changes)."""
    if cache_path.exists():
        return np.load(cache_path)
    hist = np.zeros((read_grid(hr_path).count, bins), np.int64)
    for _, chunk in iter_row_chunks(hr_path, 512):
        valid = valid_from_bands(chunk)
        for b in range(chunk.shape[0]):
            hist[b] += np.bincount(chunk[b][valid], minlength=bins)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, hist)
    return hist


def hr_data_range(scenes, cache_dir, bins, percentile):
    """R_b per band: exact percentile of the valid HR pixels of the given scenes (histograms cached as <stem>.npy)."""
    hist = sum(hr_histogram(scene.hr_path, cache_dir / f"{scene.stem}.npy", bins) for scene in scenes)
    return np.array([percentile_from_histogram(hist[b], percentile) for b in range(hist.shape[0])], float)
