"""Training loop: weighted pseudo-epochs, body frozen for the first steps, cosine learning rate, autocast forward,
shift-tolerant loss, moving-average weights, monitoring validation, resumable checkpoints and CSV logs."""
import math
import time
from dataclasses import dataclass

import torch

from satsr.data.config.training_configs import BODY_GROUP, TRAIN_LOG, VAL_LOG
from satsr.losses.shift_tolerant import shift_tolerant_l1
from satsr.training.checkpoint import restore_rng, save_checkpoint, save_weights
from satsr.training.ema import make_ema, update_ema
from satsr.utils.csv_logs import append_csv, read_csv, write_csv


@dataclass(frozen=True)
class TrainSettings:
    total_iters: int            # optimizer steps N; the cosine schedule spans them
    iters_per_epoch: int        # pseudo-epoch: the sampler iterator is rebuilt every this many steps
    accum: int                  # micro-batches per optimizer step
    freeze_iters: int           # the body group is frozen for steps < this
    ema_decay: float
    max_shift: int              # loss shift search, HR px
    min_fraction: float         # loss: minimum mask share of a competing shift
    zero_shift_margin: float    # loss: a sample keeps the zero shift when within this share of its minimum
    log_every: int
    val_every: int
    ckpt_every: int             # multiple of iters_per_epoch: checkpoints are written at pseudo-epoch boundaries
    ckpt_keep: int
    autocast_dtype: torch.dtype | None   # None runs the forward in float32


def make_optimizer(net, new_prefixes, lr_new, lr_body, betas):
    """Adam without weight decay: parameters starting with new_prefixes at lr_new, the body at lr_body (one group at
    lr_new without prefixes); each group keeps its starting rate as 'lr0' for the cosine schedule."""
    named = list(net.named_parameters())
    if new_prefixes:
        groups = [("new", [p for n, p in named if n.startswith(tuple(new_prefixes))], lr_new),
                  (BODY_GROUP, [p for n, p in named if not n.startswith(tuple(new_prefixes))], lr_body)]
    else:
        groups = [("all", [p for _, p in named], lr_new)]
    return torch.optim.Adam([{"params": p, "lr": lr, "lr0": lr, "name": name} for name, p, lr in groups],
                            betas=betas, weight_decay=0)


class Trainer:
    """Owns G, its moving average E, the optimizer and the logs of one run folder. val_fn(model) returns the
    validate() dict (None without a val scene); bicubic is that dict for bicubic; meta goes into every weights file."""

    def __init__(self, net, optimizer, settings, run_dir, meta, device, val_fn=None, bicubic=None):
        s = settings
        if s.total_iters % s.iters_per_epoch or s.ckpt_every % s.iters_per_epoch:
            raise ValueError("total_iters and ckpt_every must be multiples of iters_per_epoch")
        self.device = torch.device(device)
        self.net = net.to(self.device).train()
        self.ema = make_ema(self.net)
        self.optimizer, self.settings, self.meta = optimizer, settings, meta
        self.run_dir, self.val_fn, self.bicubic = run_dir, val_fn, bicubic
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._frozen = None

    def resume(self, weights, state, sampler):
        """Restore G, E, optimizer, sampler generator and RNG from load_resume output and drop log rows written after
        the checkpoint. Returns the step to continue from."""
        self.net.load_state_dict(weights["params"])
        self.ema.load_state_dict(weights["params_ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        sampler.generator.set_state(state["sampler_generator"])
        restore_rng(state["rng"])
        last = state["iter"]
        for name in (TRAIN_LOG, VAL_LOG):
            path = self.run_dir / name
            if path.exists():
                fields, rows = read_csv(path)
                write_csv(path, fields, [r for r in rows if int(r["iter"]) <= last])
        print("resumed at iter", last)
        return last

    def fit(self, loader, start_iter=0):
        s = self.settings
        if start_iter == 0 and self.val_fn is not None:
            append_csv(self.run_dir / VAL_LOG, [self._val_row(0, "bicubic", self.bicubic)])
        it = start_iter
        window = self._new_window()
        while it < s.total_iters:
            batches = iter(loader)
            for _ in range(s.iters_per_epoch):
                self._step(it, batches, window)
                it += 1
                if it % s.log_every == 0:
                    self._log(it, window)
                    window = self._new_window()
                if self.val_fn is not None and (it % s.val_every == 0 or it == s.total_iters):
                    self._validate(it)
            if it == s.total_iters:
                save_weights(self.run_dir / "final.pth", self.net, self.ema, {**self.meta, "iter": it})
                print("saved", self.run_dir / "final.pth")
            elif it % s.ckpt_every == 0:
                save_checkpoint(self.run_dir, it, self.net, self.ema, self.meta, self.optimizer,
                                loader.sampler.generator.get_state(), s.ckpt_keep)
                print("saved checkpoint at iter", it)

    def _new_window(self):
        return {"start": time.perf_counter(), "steps": 0, "loss": 0.0, "samples": 0, "dropped": 0, "skipped": 0}

    def _set_frozen(self, frozen):
        for group in self.optimizer.param_groups:
            if group["name"] == BODY_GROUP:
                for p in group["params"]:
                    p.requires_grad_(not frozen)
        self._frozen = frozen

    def _step(self, it, batches, w):
        s = self.settings
        if (it < s.freeze_iters) != self._frozen:
            self._set_frozen(it < s.freeze_iters)
        for group in self.optimizer.param_groups:
            group["lr"] = group["lr0"] * 0.5 * (1 + math.cos(math.pi * it / s.total_iters))
        self.optimizer.zero_grad(set_to_none=True)
        for _ in range(s.accum):
            batch = next(batches)
            lr, hr, c0, hr_valid = (batch[k].to(self.device, non_blocking=True)
                                    for k in ("lr", "hr", "c0", "hr_valid"))
            with torch.autocast(self.device.type, dtype=s.autocast_dtype, enabled=s.autocast_dtype is not None):
                sr = self.net(lr)
            loss, _, kept = shift_tolerant_l1(sr, hr, c0, hr_valid, s.max_shift, s.min_fraction, s.zero_shift_margin)
            (loss / s.accum).backward()
            w["loss"] += loss.item() / s.accum
            w["samples"] += len(kept)
            w["dropped"] += int((~kept).sum())
        params = [p for p in self.net.parameters() if p.grad is not None]
        norm = torch.nn.utils.clip_grad_norm_(params, math.inf)  # infinite limit: only measures, never clips
        if torch.isfinite(norm):
            self.optimizer.step()
            update_ema(self.ema, self.net, s.ema_decay)
        else:
            w["skipped"] += 1
        w["steps"] += 1

    def _log(self, it, w):
        row = {"iter": it, **{f"lr_{g['name']}": g["lr"] for g in self.optimizer.param_groups},
               "loss": w["loss"] / w["steps"], "dropped_fraction": w["dropped"] / w["samples"],
               "skipped_steps": w["skipped"], "s_per_iter": (time.perf_counter() - w["start"]) / w["steps"]}
        append_csv(self.run_dir / TRAIN_LOG, [row])
        print("iter", it, "loss", round(row["loss"], 5), "dropped", round(row["dropped_fraction"], 4),
              "s/iter", round(row["s_per_iter"], 3))

    def _val_row(self, it, model, r):
        return {"iter": it, "model": model, "psnr_bc_mean": r["psnr_bc_mean"],
                **{f"psnr_bc_b{b + 1}": v for b, v in enumerate(r["psnr_bc"])},
                **{f"psnr_raw_b{b + 1}": v for b, v in enumerate(r["psnr_raw"])}, "pixels": r["pixels"],
                "delta_vs_bicubic": r["psnr_bc_mean"] - self.bicubic["psnr_bc_mean"]}

    def _validate(self, it):
        self.net.eval()
        rows = []
        for name, model in (("G", self.net), ("E", self.ema)):
            r = self.val_fn(model)
            rows.append(self._val_row(it, name, r))
            print("val iter", it, name, "psnr_bc", round(r["psnr_bc_mean"], 4), "bicubic",
                  round(self.bicubic["psnr_bc_mean"], 4))
        self.net.train()
        append_csv(self.run_dir / VAL_LOG, rows)
