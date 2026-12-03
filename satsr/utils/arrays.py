"""Small array helpers shared by several steps."""
import numpy as np


def valid_from_bands(array):
    """True where every band is non-zero; nodata is 0 and a pixel with only some bands = 0 is not valid."""
    return (array != 0).all(axis=0)


def scene_zscore_composite(array, valid):
    """Mean over bands of per-band z-scores, mean/std taken over the valid pixels of the whole scene; invalid
    pixels = 0. Puts LR and downsampled HR on one comparable scale despite different radiometry."""
    composite = np.zeros(array.shape[1:], np.float32)
    for band in array:
        values = band[valid].astype(np.float64)
        composite += ((band - values.mean()) / values.std()).astype(np.float32)
    composite /= array.shape[0]
    composite[~valid] = 0.0
    return composite
