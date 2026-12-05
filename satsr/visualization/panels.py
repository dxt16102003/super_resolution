import numpy as np


def stretch_row(images, reference, bands, percentiles):
    """uint8 (H, W, 3) per image: each listed band (1-based) is stretched by the percentiles of `reference`
    (the row's panels side by side) on its valid pixels; one band gives gray. Same limits for the whole row."""
    out = []
    limits = []
    for b in bands:
        ref = reference[b - 1]
        valid = ref > 0
        limits.append(np.percentile(ref[valid], percentiles) if valid.any() else (0.0, 1.0))
    for image in images:
        chans = [np.clip((image[b - 1].astype(np.float64) - low) / max(high - low, 1e-6), 0.0, 1.0)
                 for b, (low, high) in zip(bands, limits)]
        rgb = np.stack(chans * 3 if len(chans) == 1 else chans, axis=-1)
        out.append((rgb * 255).round().astype(np.uint8))
    return out


def side_by_side(panels, gap):
    """Panels (H, W, 3) uint8 of equal size in one row, separated by white gaps of `gap` px."""
    h = panels[0].shape[0]
    spacer = np.full((h, gap, 3), 255, np.uint8)
    parts = []
    for k, panel in enumerate(panels):
        parts.extend([panel] if k == 0 else [spacer, panel])
    return np.concatenate(parts, axis=1)
