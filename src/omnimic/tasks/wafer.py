"""Extra training task (no challenge): outline and name the defect in an SEM image of a chip.

Carinthia-S (zenodo 16895427, CC BY 4.0): 4,591 real SEM images, 480 x 480, with masks and six defect classes, from one
production layer. Stored at half size. One image in ten is held out; look-alikes stay on one side of the split.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SPEC = {
    "meta": {"modality": "SEM", "pixel_nm": None, "kV": None},
    "view": "image",
    "known": [],
    "ask": [],
    "classes": {"wafer_kind": 6},
    "maps": {"wafer_defect": (0.026, 0.16)},
    "dihedral": True,
    "main": "wafer_iou",
    "higher": True,
    "baseline": 0.341,  # distance from the median grey value above a fixed threshold
}


def prepare(out: Path) -> None:
    import cv2

    from omnimic.contracts import encode_uint8_robust
    from omnimic.real_images import dhash, near

    out.mkdir(parents=True, exist_ok=True)
    raw = out.parents[1] / "prep/real/carinthia/x/data"
    rows = list(csv.DictReader((raw / "carinthia-s.csv").open(), delimiter=";"))
    x, m = [], []
    for r in rows:
        im = cv2.imread(str(raw / r["image_path"]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        mask = (cv2.imread(str(raw / r["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0).astype(np.float32)
        x.append(encode_uint8_robust(cv2.resize(im, (240, 240), interpolation=cv2.INTER_AREA))[0])
        m.append((cv2.resize(mask, (240, 240), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8))
    x, m = np.stack(x)[:, None], np.stack(m)[:, None]
    names = sorted({r["label"] for r in rows})
    label = np.array([names.index(r["label"]) for r in rows])[:, None]
    h = np.array([dhash(i[0]) for i in x])
    group = near(h, h, 2)
    held = np.random.default_rng(0).random(len(rows))[group] < 0.1
    print(len(rows), "images,", len(np.unique(group)), "groups,", held.sum(), "held out; classes", names,
          np.bincount(label[:, 0]), "defect share", m.mean(), m.mean((1, 2, 3)).std())
    t = np.abs(x[held].astype(np.float32) - np.median(x[held], (2, 3), keepdims=True))
    for q in (40, 60, 80, 100):
        p, g = t > q, m[held] > 0
        print("threshold", q, "IoU", (p & g).sum() / (p | g).sum())
    for split, s in (("train", ~held), ("val", held)):
        np.savez(out / f"{split}.npz", x=x[s], map=m[s], label=label[s])


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    p, t = np.asarray(pred["map"]) > 0.5, d["map"] > 0
    i, u = (p & t).sum((1, 2, 3)), (p | t).sum((1, 2, 3))
    right = pred["prob"]["wafer_kind"].argmax(1) == d["label"][:, 0]
    return {"wafer_iou": float(i.sum() / max(u.sum(), 1)), "wafer_kind_acc": float(right.mean())}, 1 - i / np.maximum(u, 1)
