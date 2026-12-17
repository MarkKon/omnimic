"""Challenge 1.11: hand-drawn basal lamina in electron micrographs of human lung tissue.

Real data from the challenge's NOMAD project: nine TEM images and one SBF-SEM slice have masks. The inputs are the
original, unannotated micrographs, because the annotation shows through in the images stored next to the masks.
The annotation is a brush stroke: it says where the lamina is, not how thick it is, and some stretches are unmarked.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from omnimic.contracts import encode_uint8_robust

SPEC = {
    "meta": {"modality": "TEM", "pixel_nm": lambda d: 10 * 2.0 ** d["known"][:, 0], "kV": None, "dose": None},
    "view": "image",
    "known": ["_membrane_px_nm"],  # log2(pixel size of the crop in nm / 10)
    "ask": [],
    "classes": {},
    "maps": {"membrane_mask": (0.05, 0.22)},
    "dihedral": True,
    "main": "membrane_f1_tol",
    "higher": True,
    "baseline": 0.216,  # dark-ridge filter (blur 8 px, black-hat 15 px, strongest 10% of each crop)
}
RAW = Path(os.environ.get("MEMBRANE_RAW", "prep/membrane"))
PX_NM = {"05": 15.61, "11": 5.51, "17": 3.38, "26": 3.38, "28": 5.51, "38": 5.51, "39": 5.51, "44": 3.38, "46": 3.38,
         "sbf31": 7.0}
VAL = ("11", "26")
SIZE, TOL = 256, 3  # crop size; tolerance of the F1 score in crop pixels


def _load(key: str) -> tuple[np.ndarray, np.ndarray]:
    import h5py
    import tifffile

    pattern = "SEM_nxs_files/*0031*.nxs" if key == "sbf31" else f"TEM_nxs_files/*IIb_{key}_*.nxs"
    with h5py.File(next((RAW / "raw").glob(pattern))) as h:
        mask = h["entry1/measurement/event2/image1/image_2d/real"][()]
    img = tifffile.imread(RAW / "raw/orig" / f"{key}.tif")[: mask.shape[0]]  # the rows below are the caption
    assert img.shape == mask.shape
    return img, mask


def _crops(key: str, n: int, seed: int):
    """Random crops at log-uniform zoom; three in four are centred near a marked pixel."""
    img, mask = _load(key)
    rng = np.random.default_rng([seed, list(PX_NM).index(key)])
    marked = np.argwhere(mask)
    lo, hi = (192, 640) if key == "05" else (256, 1280)
    xs, ms, known = [], [], []
    for _ in range(n):
        side = int(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        limit = np.array(img.shape) - side
        if rng.random() < 0.75:
            corner = marked[rng.integers(len(marked))] - rng.integers(side // 8, side - side // 8, 2)
            r, c = np.clip(corner, 0, limit)
        else:
            r, c = rng.integers(0, limit + 1)
        win = np.s_[r : r + side, c : c + side]
        how = cv2.INTER_AREA if side >= SIZE else cv2.INTER_LINEAR
        xs.append(encode_uint8_robust(cv2.resize(img[win].astype(np.float32), (SIZE, SIZE), interpolation=how))[0])
        ms.append(cv2.resize(mask[win].astype(np.float32), (SIZE, SIZE), interpolation=how) >= 0.5)
        known.append([np.log2(PX_NM[key] * side / SIZE / 10)])
    return np.stack(xs)[:, None], np.stack(ms)[:, None].astype(np.uint8), np.array(known, np.float32)


def _write(path: Path, keys: list[str], n: int, seed: int) -> None:
    with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as ex:
        x, m, k = (np.concatenate(a) for a in zip(*ex.map(lambda key: _crops(key, n, seed), keys)))
    order = np.random.default_rng(seed).permutation(len(x))
    np.savez(path, x=x[order], map=m[order], known=k[order], source=np.repeat([list(PX_NM).index(k) for k in keys], n)[order])


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "train.npz", [k for k in PX_NM if k not in VAL], 1250, 0)
    _write(out / "val.npz", list(VAL), 150, 1)


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    p, t = np.asarray(pred["map"])[:, 0] > 0.5, d["map"][:, 0] > 0
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOL + 1, 2 * TOL + 1))
    grow = lambda a: np.stack([cv2.dilate(m.astype(np.uint8), disk) for m in a]) > 0
    count = lambda a: a.sum((1, 2)).astype(float)
    hit_p, hit_t, n_p, n_t = count(p & grow(t)), count(t & grow(p)), count(p), count(t)

    def f1(hp, ht, np_, nt):
        prec, rec = hp / np.maximum(np_, 1), ht / np.maximum(nt, 1)
        return np.where(np_ + nt > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 1.0)

    inter = count(p & t).sum()
    metrics = {
        "membrane_f1_tol": float(f1(hit_p.sum(), hit_t.sum(), n_p.sum(), n_t.sum())),
        "membrane_iou": float(inter / max(n_p.sum() + n_t.sum() - inter, 1)),
        "membrane_recall_tol": float(hit_t.sum() / max(n_t.sum(), 1)),
    }
    return metrics, 1 - f1(hit_p, hit_t, n_p, n_t)
