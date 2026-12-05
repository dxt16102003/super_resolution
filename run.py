"""Super-resolve every .tif of --input (4-band UInt16 LR) to 0.5 m: <output>/native/<stem>_sr_native.tif on the
scene CRS, then <output>/<stem>_sr.tif on EPSG:32649. Usage: python run.py --input <LR folder> --output <folder>"""
import argparse
import shutil
from functools import partial
from pathlib import Path

import numpy as np
import torch
from rasterio.crs import CRS

from satsr.archs.swinir_arch import load_trained_weights
from satsr.data.config.evaluation_configs import (INFER_OVERLAP_LR, INFER_TILE_LR, LFA_SIGMA_LR, REPROJECT_BLOCK,
                                                  REPROJECT_MARGIN, RUN_WEIGHTS_PATH, SUBMIT_CRS)
from satsr.data.config.general_configs import BANDS, HR_PIXEL_SIZE, SCALE
from satsr.data.config.training_configs import AUTOCAST_DTYPE
from satsr.inference.low_freq import lfa_tile_fn
from satsr.inference.tiled import bicubic_upsample, model_batch_fn, predict_tiled
from satsr.utils.io.rasters import open_raster, raster_env
from satsr.utils.io.reproject import reproject_uint16


def input_crs(path):
    """CRS of one input; it must hold BANDS UInt16 bands."""
    with open_raster(path) as ds:
        if ds.count != BANDS or set(ds.dtypes) != {"uint16"}:
            raise ValueError(f"{path}: expected {BANDS} UInt16 bands, found {ds.count} bands of {set(ds.dtypes)}")
        return ds.crs


def tile_predictor(weights, device):
    """Tile function (LR DN -> SR DN with the low-frequency splice) and the output mapping g of the weights file."""
    net, meta = load_trained_weights(weights)
    dtype = getattr(torch, AUTOCAST_DTYPE) if device.type == "cuda" else None
    batch_fn = model_batch_fn(net.to(device), meta["norm"]["s_b"], meta["norm"]["mu_b"], device, dtype)
    g = meta["radiometry_g"]
    predict_fn = lfa_tile_fn(lambda tile: batch_fn(tile[None])[0], LFA_SIGMA_LR)
    return predict_fn, np.asarray(g["a"], np.float64), np.asarray(g["b"], np.float64)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="folder of LR GeoTIFFs")
    parser.add_argument("--output", type=Path, required=True)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--weights", type=Path, default=RUN_WEIGHTS_PATH)
    method.add_argument("--bicubic", action="store_true", help="bicubic with g = identity (pipeline check)")
    args = parser.parse_args(argv)

    paths = sorted(args.input.glob("*.tif"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.bicubic:
        predict_fn, g_a, g_b = partial(bicubic_upsample, scale=SCALE), np.ones(BANDS), np.zeros(BANDS)
    else:
        predict_fn, g_a, g_b = tile_predictor(args.weights, device)
    print("run", "bicubic" if args.bicubic else args.weights, "device", device, "inputs", [p.name for p in paths])
    submit_crs = CRS.from_user_input(SUBMIT_CRS)
    with raster_env():
        crs = {path: input_crs(path) for path in paths}
        for path in paths:
            native = args.output / "native" / f"{path.stem}_sr_native.tif"
            out = args.output / f"{path.stem}_sr.tif"
            grid = predict_tiled(path, native, predict_fn, g_a, g_b, SCALE, HR_PIXEL_SIZE, INFER_TILE_LR,
                                 INFER_OVERLAP_LR)
            print("native", native, "crs", crs[path], "size", grid["width"], grid["height"])
            if crs[path] == submit_crs:
                shutil.copyfile(native, out)
            else:
                _, width, height = reproject_uint16(native, out, submit_crs, HR_PIXEL_SIZE, REPROJECT_BLOCK,
                                                    REPROJECT_MARGIN)
                print("reprojected", out, "crs", submit_crs, "size", width, height)
    print("written", args.output)


if __name__ == "__main__":
    main()
