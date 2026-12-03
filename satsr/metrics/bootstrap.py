import numpy as np

from satsr.metrics.moments import N, combine, mse_bias_corrected, psnr


def psnr_bc_mean(m, data_range):
    """PSNR-bc per band from merged moments, then mean over bands."""
    return float(np.mean(psnr(mse_bias_corrected(m), data_range)))


def bootstrap_delta(blocks_sr, blocks_ref, block_pixels, data_range, iterations, seed, min_fraction):
    """Block bootstrap of delta PSNR-bc (SR - reference, band mean).

    blocks_*: (n_blocks, bands, 6) moments of each 256 px LR block (same blocks, same mask for both methods);
    block_pixels: total pixels of each block; blocks with < min_fraction masked pixels are dropped.
    Returns point delta (all kept blocks), 2.5/97.5 percentile CI and the number of blocks used."""
    blocks_sr = np.asarray(blocks_sr)
    blocks_ref = np.asarray(blocks_ref)
    keep = blocks_sr[:, 0, N] >= min_fraction * np.asarray(block_pixels)
    sr, ref = blocks_sr[keep], blocks_ref[keep]
    point = psnr_bc_mean(combine(sr), data_range) - psnr_bc_mean(combine(ref), data_range)
    rng = np.random.default_rng(seed)
    deltas = np.empty(iterations)
    for k in range(iterations):
        idx = rng.integers(0, len(sr), len(sr))
        deltas[k] = psnr_bc_mean(combine(sr[idx]), data_range) - psnr_bc_mean(combine(ref[idx]), data_range)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"delta": point, "ci_low": float(low), "ci_high": float(high), "blocks_used": int(keep.sum()),
            "blocks_dropped": int((~keep).sum())}


def sr_beats_reference(result, min_delta):
    """SR counts as better than the reference: delta PSNR-bc >= min_delta and CI lower bound > 0."""
    return result["delta"] >= min_delta and result["ci_low"] > 0


def percentile_from_histogram(hist, q):
    """Exact value at percentile q (0-100) of integer data given its full histogram (bin i = value i):
    smallest value whose cumulative count reaches q/100 of the total."""
    cumulative = np.cumsum(hist, dtype=np.float64)
    return int(np.searchsorted(cumulative, q / 100 * cumulative[-1]))
