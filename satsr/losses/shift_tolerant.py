"""Masked L1 that tolerates a small residual LR-HR misalignment: each sample takes its best integer HR shift, or the
zero shift when that is nearly as good."""
import torch


def _window(x, halo, u, v, height, width):
    return x[..., halo + v:halo + v + height, halo + u:halo + u + width]


def _masked_l1(sr, hr, c0, hr_valid, halo, u, v):
    """Per-sample masked mean absolute error at shift (u, v) and the mask pixel count."""
    height, width = sr.shape[-2:]
    mask = c0 * _window(hr_valid, halo, u, v, height, width)
    count = mask.sum(dim=(1, 2, 3))
    total = (mask * (_window(hr, halo, u, v, height, width) - sr).abs()).sum(dim=(1, 2, 3))
    return total / (sr.shape[1] * count.clamp(min=1)), count


def shift_tolerant_l1(sr, hr, c0, hr_valid, max_shift, min_fraction, prefer_zero_margin=0.0):
    """Mean masked L1 at each sample's best HR shift within +-max_shift (zero shift kept when within the margin;
    samples without a shift covering min_fraction are dropped). Returns (loss, shifts (B, 2), kept (B,))."""
    with torch.autocast(device_type=sr.device.type, enabled=False):
        sr, hr, c0, hr_valid = sr.float(), hr.float(), c0.float(), hr_valid.float()
        min_count = min_fraction * sr.shape[-2] * sr.shape[-1]
        best = torch.full((sr.shape[0],), float("inf"), device=sr.device)
        shifts = torch.zeros((sr.shape[0], 2), dtype=torch.long, device=sr.device)
        with torch.no_grad():
            for v in range(-max_shift, max_shift + 1):
                for u in range(-max_shift, max_shift + 1):
                    loss_uv, count = _masked_l1(sr, hr, c0, hr_valid, max_shift, u, v)
                    loss_uv = torch.where(count >= min_count, loss_uv, torch.full_like(loss_uv, float("inf")))
                    if u == 0 and v == 0:
                        at_zero = loss_uv
                    better = loss_uv < best
                    best = torch.where(better, loss_uv, best)
                    shifts[better] = torch.tensor([u, v], device=sr.device)
            shifts[torch.isfinite(at_zero) & (at_zero <= (1 + prefer_zero_margin) * best)] = 0
        kept = torch.isfinite(best)
        if not kept.any():
            return sr.sum() * 0.0, shifts, kept
        losses = []
        for i in torch.nonzero(kept).flatten().tolist():
            u, v = shifts[i].tolist()
            s = slice(i, i + 1)
            losses.append(_masked_l1(sr[s], hr[s], c0[s], hr_valid[s], max_shift, u, v)[0])
        return torch.cat(losses).mean(), shifts, kept
