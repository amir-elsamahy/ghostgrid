"""GhostGrid inference for one tile: the blended model from the follow-up notebook, without training code."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy import ndimage

HERE = Path(__file__).parent
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
PROV_COLORS = np.array([[0, 0, 0], [0.15, 0.45, 1.0], [1.0, 0.55, 0.0], [0.85, 0.1, 0.15]])
PROV_NAMES = ["observed now", "filled from earlier image", "earlier image probably outdated", "never observed: inferred"]


def make_input(tgt, m, ref=None, rm=None):
    """Images in [0, 1], masks with 1 = hidden. Hidden pixels are zeroed after normalisation."""
    mean, std = MEAN.to(tgt.device), STD.to(tgt.device)
    x = [(tgt - mean) / std * (1 - m), m]
    if ref is not None:
        x += [(ref - mean) / std * (1 - rm), rm]
    return torch.cat(x, 1)


def conv_bn(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.conv = nn.Sequential(conv_bn(i + skip, o), conv_bn(o, o))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class GhostNet(nn.Module):
    """ResNet-34 U-Net. Output channels: RGB mean (3), log Laplace scale (1), change logit (1)."""

    def __init__(self, in_ch, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        w = r.conv1.weight.data.clone()
        r.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            r.conv1.weight.zero_()
            r.conv1.weight[:, :3] = w
            if in_ch == 8:
                r.conv1.weight[:, 4:7] = w
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.full = nn.Sequential(conv_bn(in_ch, 32), conv_bn(32, 32))
        self.up = nn.ModuleList([Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64), Up(64, 64, 64), Up(64, 32, 32)])
        self.head = nn.Conv2d(32, 5, 1)

    def forward(self, x):
        skips = [self.full(x)]
        h = self.stem(x)
        skips.append(h)
        h = self.pool(h)
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < 3:
                skips.append(h)
        for up, skip in zip(self.up, reversed(skips)):
            h = up(h, skip)
        return self.head(h)


def load_net(path, in_ch, device):
    net = GhostNet(in_ch, pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net.to(device).eval()


def load_models(weights=HERE / "weights", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return dict(unet=load_net(Path(weights) / "unet_noref.pt", 4, device),
                ghostgrid=load_net(Path(weights) / "ghostgrid.pt", 8, device),
                config=json.loads((HERE / "deploy_config.json").read_text()), device=device)


@torch.inference_mode()
def run(net, x):
    """Mean RGB (3, H, W), Laplace scale (H, W) and change probability (H, W) as numpy arrays."""
    with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        out = net(x).float()
    mu, log_b, logit = torch.sigmoid(out[0, :3]), out[0, 3].clamp(-8, 0), out[0, 4]
    return mu.cpu().numpy(), log_b.exp().cpu().numpy(), torch.sigmoid(logit).cpu().numpy()


def weight(d, p, rm, rule):
    """Per-pixel weight on the no-reference U-Net; GhostGrid gets 1 - weight."""
    w = (d < rule["edge"]).astype(np.float32)
    if rule["change"] == "soft":
        w = np.maximum(w, p)
    elif rule["change"] is not None:
        w = np.maximum(w, (p >= rule["change"]).astype(np.float32))
    if rule["no_history"]:
        w = np.maximum(w, rm.astype(np.float32))
    return w


def provenance(hid, rm, p, threshold):
    cls = np.zeros(hid.shape, np.uint8)
    cls[hid & ~rm] = np.where(p[hid & ~rm] >= threshold, 2, 1)
    cls[hid & rm] = 3
    return cls


def reconstruct(models, current, mask, earlier, earlier_mask=None):
    """One tile in, everything the app shows out. Images uint8 (3, H, W), masks (H, W) with 1 = hidden."""
    cfg, device = models["config"], models["device"]
    hid = mask > 0
    rm = np.zeros_like(hid) if earlier_mask is None else earlier_mask > 0
    as_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None].to(device)
    tgt, ref, m, r = as_t(current / 255), as_t(earlier / 255), as_t(hid[None]), as_t(rm[None])
    mu_u, b_u, _ = run(models["unet"], make_input(tgt, m))
    mu_g, b_g, p = run(models["ghostgrid"], make_input(tgt, m, ref, r))
    w = weight(ndimage.distance_transform_edt(hid), p, rm, cfg["blend_rule"])
    mu, b = w * mu_u + (1 - w) * mu_g, w * b_u + (1 - w) * b_g
    lam = np.array([cfg["interval_lambda_by_group"][str(g)] for g in range(4)])
    group = 2 * rm + (p >= 0.5)
    seen = current / np.float32(255)
    return dict(fill=np.where(hid, mu, seen), ghostgrid=np.where(hid, mu_g, seen), unet=np.where(hid, mu_u, seen),
                half_width=np.where(hid, lam[group] * b, 0), p_change=p, weight_unet=np.where(hid, w, 0),
                provenance=provenance(hid, rm, p, cfg["provenance_change_threshold"]))


def occlusion(h, w, rng):
    """Random occluder from the notebooks, 1 = hidden."""
    while True:
        m = np.zeros((h, w), np.uint8)
        kinds = rng.choice(["blob", "crowns", "box"], size=rng.integers(1, 4), replace=False)
        if "blob" in kinds:
            noise = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), rng.uniform(8, 32))
            m[noise > np.quantile(noise, 1 - rng.uniform(0.1, 0.5))] = 1
        if "crowns" in kinds:
            for _ in range(rng.integers(2, 10)):
                cx, cy = rng.integers(0, w), rng.integers(0, h)
                for _ in range(rng.integers(3, 15)):
                    centre = (int(cx + rng.normal(0, 30)), int(cy + rng.normal(0, 30)))
                    cv2.circle(m, centre, int(rng.integers(6, 22)), 1, -1)
        if "box" in kinds:
            for _ in range(rng.integers(1, 4)):
                bh, bw = rng.integers(32, 192, size=2)
                y, x = rng.integers(0, max(1, h - bh)), rng.integers(0, max(1, w - bw))
                m[y:y + bh, x:x + bw] = 1
        if 0.03 < m.mean() < 0.85:
            return m
