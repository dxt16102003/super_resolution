"""Train the x6 SwinIR on one fold (or ALL four paired scenes) into runs/<model>_<fold>/<run_id>/; validation only
monitors, the result is the final checkpoint. Usage: python train.py --model m1 [--fold F0330] [--iters N] ..."""
import argparse
import platform
import random
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from satsr.archs.swinir_arch import build_m1, build_m2
from satsr.data.config.evaluation_configs import HR_HIST_BINS, INFER_OVERLAP_LR, INFER_TILE_LR, R_PERCENTILE
from satsr.data.config.general_configs import BANDS, HR_HIST_DIR, HR_PIXEL_SIZE, RUNS_ROOT, SCALE, SEED
from satsr.data.config.training_configs import (ADAM_BETAS, AUTOCAST_DTYPE, CKPT_EVERY, CKPT_KEEP, EMA_DECAY,
                                                FREEZE_ITERS, ITERS_PER_EPOCH, LOG_EVERY, LOSS_MIN_MASK_FRACTION,
                                                LOSS_SHIFT_MAX_HR, LOSS_ZERO_SHIFT_MARGIN, LR_BODY, LR_NEW,
                                                M1_NEW_PREFIXES, MODELS, NEW_CONV_INIT_SCALE, NUM_WORKERS,
                                                PRETRAINED_X3_PATH, PRETRAINED_X3_SHA256, SNAPSHOT_FILE, VAL_EVERY,
                                                VAL_TILE_BATCH)
from satsr.data.train_dataset import fold_train_dataset, weighted_sampler
from satsr.inference.tiled import bicubic_batch, model_batch_fn, predict_window
from satsr.metrics.data_range import hr_data_range
from satsr.training.checkpoint import load_resume
from satsr.training.trainer import TrainSettings, Trainer, make_optimizer
from satsr.training.validate import load_val_blocks, validate
from satsr.utils.io.rasters import read_array, read_grid
from satsr.utils.json_logs import new_run_dir, read_json, write_json
from satsr.utils.run_info import git_state, sha256_file
from satsr.utils.scenes import paired_scenes


def build_model(model, arch):
    """Network of the model; the main model starts from the released x3 checkpoint, which must match its sha256."""
    if model == "m2":
        return build_m2(arch)
    digest = sha256_file(PRETRAINED_X3_PATH)
    if digest != PRETRAINED_X3_SHA256:
        raise ValueError(f"{PRETRAINED_X3_PATH}: sha256 {digest} differs from {PRETRAINED_X3_SHA256}")
    return build_m1(arch, NEW_CONV_INIT_SCALE, PRETRAINED_X3_PATH)


def validation(fold, info, device, dtype):
    """(val_fn, bicubic result, R_b) on the fold's fixed val blocks; all None for a fold without a val scene."""
    if info["val_scene"] is None:
        return None, None, None
    scenes = paired_scenes()
    r_b = hr_data_range([scenes[n] for n in info["train_scenes"]], HR_HIST_DIR, HR_HIST_BINS, R_PERCENTILE)
    val = load_val_blocks(fold)
    window = partial(predict_window, read_array(val["scene"].lr_path), read_grid(val["scene"].lr_path),
                     g_a=np.ones(BANDS), g_b=np.zeros(BANDS), scale=SCALE, hr_pixel=HR_PIXEL_SIZE,
                     tile=INFER_TILE_LR, overlap=INFER_OVERLAP_LR, batch_size=VAL_TILE_BATCH)
    bicubic = validate(val, partial(window, predict_batch_fn=bicubic_batch), r_b)
    print("val scene", info["val_scene"], "blocks", len(val["blocks"]), "R_b", r_b, "bicubic psnr_bc",
          bicubic["psnr_bc_mean"])

    def val_fn(model):
        batch_fn = model_batch_fn(model, info["s_b"], info["mu_b"], device, dtype)
        return validate(val, partial(window, predict_batch_fn=batch_fn), r_b)

    return val_fn, bicubic, r_b


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODELS))
    parser.add_argument("--fold", default="F0330", help="F0330, F0727, F0802, F1002 or ALL (no val scene)")
    parser.add_argument("--iters", type=int, default=None, help="optimizer steps (default per model)")
    parser.add_argument("--micro-batch", type=int, default=None,
                        help="patches per forward; gradients accumulate up to the model's effective batch")
    parser.add_argument("--grad-checkpoint", action="store_true", help="recompute activations to save memory")
    parser.add_argument("--freeze-iters", type=int, default=None,
                        help="main model: steps with the body frozen (default FREEZE_ITERS)")
    parser.add_argument("--drop-water", action="store_true",
                        help="sampler weight 0 for water patches; land and mixed keep equal shares")
    parser.add_argument("--resume", type=Path, default=None, help="run folder to continue; other options are "
                        "taken from its config snapshot")
    return parser.parse_args()


def resolve(args):
    """Effective run options from the command line, or from the snapshot of the run being resumed."""
    if args.resume is not None:
        return read_json(args.resume / SNAPSHOT_FILE)["options"]
    _, _, batch, iters = MODELS[args.model]
    micro = args.micro_batch or batch
    if batch % micro:
        raise SystemExit(f"--micro-batch must divide the effective batch {batch}")
    return {"model": args.model, "fold": args.fold, "iters": args.iters or iters, "micro_batch": micro,
            "accum": batch // micro, "grad_checkpoint": args.grad_checkpoint, "drop_water": args.drop_water,
            "freeze_iters": 0 if args.model == "m2" else
            FREEZE_ITERS if args.freeze_iters is None else args.freeze_iters}


def main():
    args = parse_args()
    opt = resolve(args)
    name, arch, _, _ = MODELS[opt["model"]]
    arch = {**arch, "use_checkpoint": opt["grad_checkpoint"]}
    run_dir = args.resume or new_run_dir(RUNS_ROOT / f"{opt['model']}_{opt['fold'].lower()}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, AUTOCAST_DTYPE) if device.type == "cuda" else None
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    print("run", run_dir, "options", opt, "device", device, "autocast", dtype)

    net = build_model(opt["model"], arch)
    dataset, info = fold_train_dataset(opt["fold"], LOSS_SHIFT_MAX_HR, augment_on=True)
    s_b, mu_b = info["s_b"], info["mu_b"]
    epoch_iters = min(ITERS_PER_EPOCH, opt["iters"])
    weights = dataset.table["weight"].to_numpy()
    if opt["drop_water"]:
        weights = np.where(dataset.table["region"].to_numpy() == "water", 0.0, weights)
        print("sampler weight 0 for water patches", int((weights == 0).sum()), "of", len(weights))
    sampler = weighted_sampler(weights, opt["micro_batch"] * opt["accum"] * epoch_iters, SEED)
    loader = DataLoader(dataset, batch_size=opt["micro_batch"], sampler=sampler, num_workers=NUM_WORKERS,
                        pin_memory=device.type == "cuda", persistent_workers=NUM_WORKERS > 0)
    print("train patches", len(dataset), "scenes", info["train_scenes"])

    val_fn, bicubic, r_b = validation(opt["fold"], info, device, dtype)
    is_m1 = opt["model"] == "m1"
    settings = TrainSettings(total_iters=opt["iters"], iters_per_epoch=epoch_iters, accum=opt["accum"],
                             freeze_iters=opt["freeze_iters"], ema_decay=EMA_DECAY,
                             max_shift=LOSS_SHIFT_MAX_HR, min_fraction=LOSS_MIN_MASK_FRACTION,
                             zero_shift_margin=LOSS_ZERO_SHIFT_MARGIN, log_every=LOG_EVERY, val_every=VAL_EVERY,
                             ckpt_every=CKPT_EVERY, ckpt_keep=CKPT_KEEP, autocast_dtype=dtype)
    optimizer = make_optimizer(net, M1_NEW_PREFIXES if is_m1 else (), LR_NEW, LR_BODY, ADAM_BETAS)
    meta = {"arch": {"name": name, "kwargs": {**arch, "use_checkpoint": False}},
            "norm": {"s_b": list(s_b), "mu_b": list(mu_b)},
            "radiometry_g": {"name": "identity", "a": [1.0] * BANDS, "b": [0.0] * BANDS},
            "fold": opt["fold"], "seed": SEED, **git_state(),
            "init_ckpt_sha256": PRETRAINED_X3_SHA256 if is_m1 else None}
    trainer = Trainer(net, optimizer, settings, run_dir, meta, device, val_fn=val_fn, bicubic=bicubic)

    start = 0
    if args.resume is not None:
        weights, state = load_resume(run_dir)
        start = trainer.resume(weights, state, sampler)
    else:
        write_json(run_dir / SNAPSHOT_FILE, {
            "options": opt, "settings": asdict(settings), "arch": arch, "meta": meta, "R_b": r_b,
            "val_bicubic": bicubic, "train_patches": len(dataset), "sampler_samples": len(sampler),
            "num_workers": NUM_WORKERS, "lr": {"new": LR_NEW, "body": LR_BODY}, "adam_betas": ADAM_BETAS,
            "init_ckpt_path": str(PRETRAINED_X3_PATH) if is_m1 else None, "torch": torch.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None})
        print("written", run_dir / SNAPSHOT_FILE)
    trainer.fit(loader, start)


if __name__ == "__main__":
    main()
