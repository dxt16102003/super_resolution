"""Validation during training on the fixed val blocks of the fold's val scene, with the evaluation's mask, HR shift
and PSNR-bc; the SR window function comes from the entrypoint (training does not import inference)."""
import numpy as np

from satsr.data.config.evaluation_configs import SHIFT_SIGN
from satsr.data.config.general_configs import FOLDS_DIR, GLOBAL_SHIFTS_PATH, HR_PIXEL_SIZE, MASK_USABLE
from satsr.metrics.bootstrap import psnr_bc_mean
from satsr.metrics.moments import N, combine, moments, mse_bias_corrected, mse_raw, psnr
from satsr.utils.arrays import valid_from_bands
from satsr.utils.io.grid import hr_offset, lookup_lr
from satsr.utils.io.rasters import read_grid, read_window
from satsr.utils.json_logs import read_json
from satsr.utils.scenes import paired_scenes, scene_mask


def load_val_blocks(fold):
    """Val scene of a fold with its fixed blocks as output-grid windows ((r0, r1), (c0, c1)), the code-0 mask, the LR
    pixel size and the HR offset (dx, dy) = shift sign * global shift."""
    info = read_json(FOLDS_DIR / f"{fold}_val_tiles.json")
    scene = paired_scenes()[info["val_scene"]]
    t = read_grid(scene.lr_path).transform
    lr_pixel = (abs(t.a), abs(t.e))
    size = info["block_lr"]

    def edges(start, pixel):
        return hr_offset(start, pixel, HR_PIXEL_SIZE), hr_offset(start + size, pixel, HR_PIXEL_SIZE)

    blocks = [(edges(x["row"], lr_pixel[1]), edges(x["col"], lr_pixel[0])) for x in info["tiles"]]
    shift = read_json(GLOBAL_SHIFTS_PATH)[scene.stem]
    return {"fold": fold, "scene": scene, "blocks": blocks, "code0": scene_mask(scene) == MASK_USABLE,
            "lr_pixel": lr_pixel, "offset": (SHIFT_SIGN * shift["Dx_hr"], SHIFT_SIGN * shift["Dy_hr"])}


def validate(val, predict_window_fn, data_range):
    """PSNR-bc and raw PSNR over all val blocks merged (DN, data_range = R_b), HR read at + offset, on mask code 0 &
    HR valid & SR valid; predict_window_fn(rows, cols) gives the UInt16 SR of a window."""
    dx, dy = val["offset"]
    parts = []
    for rows, cols in val["blocks"]:
        sr = predict_window_fn(rows, cols)
        h, w = rows[1] - rows[0], cols[1] - cols[0]
        hr = read_window(val["scene"].hr_path, rows[0] + dy, cols[0] + dx, h, w)
        mask = (lookup_lr(val["code0"], rows[0], h, cols[0], w, HR_PIXEL_SIZE, val["lr_pixel"], False)
                & valid_from_bands(sr) & valid_from_bands(hr))
        parts.append(moments(sr.astype(np.float64), hr, mask))
    m = combine(parts)
    return {"psnr_bc_mean": psnr_bc_mean(m, data_range), "psnr_bc": psnr(mse_bias_corrected(m), data_range).tolist(),
            "psnr_raw": psnr(mse_raw(m), data_range).tolist(), "pixels": int(m[0, N])}
