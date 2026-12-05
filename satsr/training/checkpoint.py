"""Checkpoints: <iter>.pth / final.pth hold G (params), E (params_ema) and metadata; <iter>_optim.pth holds the
optimizer, sampler generator and RNG states needed to resume."""
import os
import random
import re

import numpy as np
import torch

from satsr.data.config.training_configs import OPTIM_SUFFIX


def _cpu_state(net):
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}


def _save(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # an interrupted save never leaves a truncated checkpoint under the final name


def save_weights(path, net, ema, meta):
    """Weights file: G as 'params', E as 'params_ema' (None without EMA), then the metadata entries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _save({"params": _cpu_state(net), "params_ema": None if ema is None else _cpu_state(ema), **meta}, path)


def rng_state():
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def saved_iters(run_dir):
    """Iterations that have both a weights file and a resume file, ascending."""
    iters = [int(m.group(1)) for p in run_dir.glob("*" + OPTIM_SUFFIX)
             if (m := re.fullmatch(r"(\d+)" + OPTIM_SUFFIX, p.name))]
    return sorted(i for i in iters if (run_dir / f"{i}.pth").exists())


def save_checkpoint(run_dir, iteration, net, ema, meta, optimizer, sampler_state, keep):
    """Write <iteration>.pth and <iteration>_optim.pth at a pseudo-epoch boundary; keep the newest `keep` pairs."""
    save_weights(run_dir / f"{iteration}.pth", net, ema, {**meta, "iter": iteration})
    _save({"iter": iteration, "optimizer": optimizer.state_dict(), "sampler_generator": sampler_state,
           "rng": rng_state()}, run_dir / f"{iteration}{OPTIM_SUFFIX}")
    for old in saved_iters(run_dir)[:-keep]:
        (run_dir / f"{old}.pth").unlink()
        (run_dir / f"{old}{OPTIM_SUFFIX}").unlink()


def load_resume(run_dir):
    """Newest saved pair of run_dir -> (weights dict, resume dict)."""
    iters = saved_iters(run_dir)
    weights = torch.load(run_dir / f"{iters[-1]}.pth", map_location="cpu", weights_only=True)
    resume = torch.load(run_dir / f"{iters[-1]}{OPTIM_SUFFIX}", map_location="cpu", weights_only=False)
    return weights, resume
