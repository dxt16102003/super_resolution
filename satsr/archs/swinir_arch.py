"""SwinIR x6 networks for 4-band input: building, loading the released x3 checkpoint, loading trained weights."""
import torch
import torch.nn as nn

from satsr.archs.network_swinir import SwinIR
from satsr.data.config.training_configs import M1_NAME


def build_m1(arch, init_scale, pretrained_path=None):
    """SwinIR-M with an x6 head: the x3 conv + pixel-shuffle (pretrained when a checkpoint is given), then a new
    conv + pixel-shuffle x2 initialised Kaiming normal * init_scale, bias 0."""
    net = SwinIR(upscale=3, **arch)
    if pretrained_path is not None:
        load_pretrained_x3(net, pretrained_path)
    num_feat = net.upsample[0].in_channels
    conv = nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1)
    nn.init.kaiming_normal_(conv.weight)
    with torch.no_grad():
        conv.weight.mul_(init_scale)
    nn.init.zeros_(conv.bias)
    net.upsample = nn.Sequential(net.upsample[0], net.upsample[1], conv, nn.PixelShuffle(2))
    net.upscale = 6  # forward crops the output to input size * upscale
    return net


def build_m2(arch):
    """SwinIR-S with a one-step conv + pixel-shuffle x6 head, trained from scratch."""
    return SwinIR(upscale=6, **arch)


def load_pretrained_x3(net, path):
    """Load the released x3 weights whose shape matches (conv_last keeps its new init); conv_first (3 -> 4 bands)
    gets the mean RGB kernel * 3/4 on every band."""
    params = torch.load(path, map_location="cpu", weights_only=True)["params"]
    own = net.state_dict()
    net.load_state_dict({k: v for k, v in params.items() if k in own and own[k].shape == v.shape}, strict=False)
    with torch.no_grad():
        rgb_mean = params["conv_first.weight"].mean(dim=1, keepdim=True)
        net.conv_first.weight.copy_(rgb_mean.expand_as(net.conv_first.weight) * 3 / 4)


def build_from_arch(record):
    """Untrained network from the 'arch' entry of a project checkpoint (name and SwinIR arguments)."""
    if record["name"] == M1_NAME:
        return build_m1(record["kwargs"], init_scale=1.0)  # weights are loaded afterwards
    return build_m2(record["kwargs"])


def load_trained_weights(path, use_ema=True):
    """Project checkpoint -> (network in eval mode, the other entries such as norm and arch); use_ema picks
    'params_ema', otherwise 'params'."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = build_from_arch(checkpoint["arch"])
    net.load_state_dict(checkpoint["params_ema" if use_ema else "params"], strict=True)
    net.eval()
    return net, {k: v for k, v in checkpoint.items() if k not in ("params", "params_ema")}
