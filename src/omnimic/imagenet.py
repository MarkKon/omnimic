"""Control for the few-image tests: a ResNet-18 pretrained on ImageNet with a small U-Net decoder, trained by the same loop."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from omnimic.data import TASKS


class ImageNetUNet(nn.Module):
    """One task only. Takes the same batches and returns the same outputs as OmniMic."""

    flow_maps = False

    def __init__(self, task: str, views: int, known: int, pretrained: bool = True):
        import timm

        super().__init__()
        spec = TASKS[task]
        assert not spec["classes"]
        self.names = list(spec["maps"])
        self.encoder = timm.create_model("resnet18", pretrained=pretrained, features_only=True, in_chans=views)
        c = self.encoder.feature_info.channels()
        self.up = nn.ModuleList([
            nn.Sequential(nn.Conv2d(a + b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
            for a, b in zip(c[:0:-1], c[-2::-1])])
        self.map = nn.Conv2d(c[0], max(1, len(self.names)), 3, padding=1)
        self.number = nn.Sequential(nn.Linear(c[-1] + known, 256), nn.GELU(), nn.Linear(256, max(1, len(spec["ask"]))))

    def forward(self, b: dict, train_flow: bool = False, **_) -> dict:
        f, out = self.encoder(b["x"]), {"numbers": None, "logits": None}
        if b["y"] is not None:
            h = f[-1].mean((2, 3))
            out["numbers"] = self.number(h if b["known"] is None else torch.cat([h, b["known"]], 1)).float()
        if b["map"] is not None:
            h = f[-1]
            for up, skip in zip(self.up, f[-2::-1]):
                h = up(torch.cat([F.interpolate(h, skip.shape[-2:], mode="bilinear"), skip], 1))
            h = F.interpolate(self.map(h).float(), b["x"].shape[-2:], mode="bilinear")
            out["map"] = h[:, [self.names.index(n) for n in b.get("pictures") or self.names]]
            if train_flow:
                w = torch.ones_like(b["map"]) if b["valid"] is None else b["valid"].expand_as(b["map"])
                out["flow_loss"] = ((out["map"] - b["map"]) ** 2 * w).sum() / w.sum().clamp_min(1)
        return out
