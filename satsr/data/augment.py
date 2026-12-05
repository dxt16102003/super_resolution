"""Training augmentation: the 8 flips/rotations of the square, applied identically to every array of a sample."""
import numpy as np


def augment(arrays, mode):
    """Rotate every array 90 degrees counter-clockwise mode % 4 times on its last two axes, then flip left-right if
    mode >= 4. Returns contiguous copies in the same order."""
    out = []
    for a in arrays:
        a = np.rot90(a, mode % 4, axes=(-2, -1))
        if mode >= 4:
            a = np.flip(a, axis=-1)
        out.append(np.ascontiguousarray(a))
    return out
