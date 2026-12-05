"""Exponential moving average of the trained network's parameters."""
import copy

import torch


def make_ema(net):
    """Independent copy of net that only update_ema changes: eval mode, no gradients."""
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema, net, decay):
    """E <- decay * E + (1 - decay) * G for every parameter (frozen ones included). Buffers are not averaged:
    the SwinIR buffers are constant index tables and attention masks."""
    for p_ema, p in zip(ema.parameters(), net.parameters()):
        p_ema.mul_(decay).add_(p.detach(), alpha=1 - decay)
