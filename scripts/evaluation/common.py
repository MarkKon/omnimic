import json
import os
from pathlib import Path

import torch

from omnimic.data import Data
from omnimic.imagenet import ImageNetUNet
from omnimic.model import OmniMic

D, CORE, OUT = (Path(os.environ[k]) for k in ("D", "CORE", "OUT"))
device = torch.device("cuda")
torch.set_grad_enabled(False)


def load(task=None, start="core-1", n=5, pick=1):
    path = CORE if task is None else D / "runs" / f"few-{start}-{task}" / f"{task}-n{n}-pick{pick}"
    if start == "imagenet":
        model = ImageNetUNet(task, 2 if task == "defects" else 1, 0, pretrained=False)
        model.load_state_dict(
            torch.load(path / "model.pt", map_location="cpu", weights_only=False)["ema"]
        )
    else:
        model, args = OmniMic.from_run(path)
        if task is None:
            assert "defects" not in args["tasks"] and "steel" not in args["tasks"]
    print(path, sum(p.numel() for p in model.parameters()))
    return model.eval().to(device)


def dataset(task, split):
    data = Data(D, [], device)
    data._load_plugin(task, split, D / f"tasks/{task}/{split}.npz")
    return data


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, default=float, allow_nan=False) + "\n")
