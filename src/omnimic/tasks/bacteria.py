"""Challenge 1.19 TileBac: regions enclosed by the inner and outer membrane of bacteria in ultralow-dose cryo-EM.

Real images and hand-drawn polygons from LynnMass/tilebac-ULDM-benchmark-dataset (2048p COCO version, no augmentation).
The official test split comes from three montages that contribute nothing to train or val. The official train and valid
splits share montages and tiles, so they are pooled and three whole montages are held out as val.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from omnimic.contracts import encode_uint8_robust

SPEC = {
    "meta": {"modality": "TEM", "pixel_nm": None, "kV": None, "dose": None},
    "view": "image",
    "known": [],
    "ask": [],
    "classes": {},
    "maps": {"bacteria_inner": (0.15, 0.36), "bacteria_outer": (0.16, 0.37)},
    "dihedral": True,
    "main": "bacteria_iou",
    "higher": True,
    "baseline": 0.465,  # blur 8 px, then Otsu threshold (dark = cell); the paper gives no readable scores
}
RAW = Path(os.environ.get("BACTERIA_RAW", "prep/bacteria"))
VAL_MAPS = {"SearchMap_20250630_200447", "SearchMap_20250630_013149", "SearchMap_20250630_022609"}
SIZE = 256


def _load(split: str) -> list[tuple[str, str, np.ndarray]]:
    """(tile id, image path, uint8 mask (2, H, W)) for every image of an official split."""
    folder = RAW / "raw" / split
    coco = json.loads((folder / "_annotations.coco.json").read_text())
    channel = {c["id"]: ("IM", "OM").index(c["name"]) for c in coco["categories"] if c["name"] in ("IM", "OM")}
    out = []
    for im in coco["images"]:
        mask = np.zeros((2, im["height"], im["width"]), np.uint8)
        polys = [a for a in coco["annotations"] if a["image_id"] == im["id"]]
        for a in polys:
            for p in a["segmentation"]:
                pts = np.round(np.array(p, float).reshape(-1, 2)).astype(np.int32)
                cv2.fillPoly(mask[channel[a["category_id"]]], [pts], 1)
        if polys:
            out.append((re.search(r"Tile_(\d+)_", im["file_name"])[1], str(folder / im["file_name"]), mask))
    return out


def _crops(item, source: int, n: int, seed: int):
    """n random square crops at log-uniform zoom, area-averaged to SIZE. Three in four contain part of a cell."""
    _, path, mask = item
    rng = np.random.default_rng([seed, source])
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    marked = np.argwhere(mask[1, ::16, ::16]) * 16
    xs, ms = [], []
    for _ in range(n):
        side = int(np.exp(rng.uniform(np.log(512), np.log(min(img.shape) + 1))))
        limit = np.array(img.shape) - side
        r, c = rng.integers(0, limit + 1)
        if len(marked) and rng.random() < 0.75:
            r, c = np.clip(marked[rng.integers(len(marked))] - rng.integers(0, side, 2), 0, limit)
        win = np.s_[r : r + side, c : c + side]
        small = cv2.resize(img[win].astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        xs.append(encode_uint8_robust(small)[0])
        area = [cv2.resize(m[win].astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA) for m in mask]
        ms.append(np.stack(area) >= 0.5)
    return np.stack(xs)[:, None], np.stack(ms).astype(np.uint8)


def _write(path: Path, items: list, n: int, seed: int) -> None:
    with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as ex:
        parts = list(ex.map(lambda a: _crops(a[1], a[0], n, seed), enumerate(items)))
    order = np.random.default_rng(seed).permutation(len(items) * n)
    np.savez(
        path,
        x=np.concatenate([p[0] for p in parts])[order],
        map=np.concatenate([p[1] for p in parts])[order],
        source=np.repeat(np.arange(len(items)), n)[order],
        tile=np.repeat([int(i[0]) for i in items], n)[order],
    )


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    montage = {}  # tile id -> montage, from the file listing of the dataset
    for f in json.loads((RAW / "tree.json").read_text()):
        m = re.match(r"all/no_scale_bar/\w+/(SearchMap_\w+)/Tile_(\d+)_", f["path"])
        if m:
            montage[m[2]] = m[1]
    pool, test = _load("train") + _load("valid"), _load("test")
    train = [i for i in pool if montage[i[0]] not in VAL_MAPS]
    val = [i for i in pool if montage[i[0]] in VAL_MAPS]
    assert not {montage[i[0]] for i in test} & {montage[i[0]] for i in pool}
    _write(out / "train.npz", train, 44, 0)
    _write(out / "val.npz", val, 12, 1)
    _write(out / "test.npz", test, 12, 2)


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    p, t = np.asarray(pred["map"]) > 0.5, d["map"] > 0
    inter, total = (p & t).sum((2, 3)).astype(float), (p.sum((2, 3)) + t.sum((2, 3))).astype(float)
    i, s = inter.sum(0), total.sum(0)  # pooled over all pixels of the split
    iou, dice = i / np.maximum(s - i, 1), 2 * i / np.maximum(s, 1)
    metrics = {
        "bacteria_iou": float(iou.mean()),
        "bacteria_dice": float(dice.mean()),
        "bacteria_inner_iou": float(iou[0]),
        "bacteria_outer_iou": float(iou[1]),
    }
    return metrics, 1 - np.where(total > 0, 2 * inter / np.maximum(total, 1), 1.0).mean(1)
