"""Challenge 1.21: ferrite and martensite in SEM images of DP800 steel, and the damage (voids, cracks) between them.

Real images with masks (zenodo 11224127, CC BY 4.0), about 512 x 512: 164 for training and the 7 official test images.
Val is the 33 images that the authors' nnU-Net was validated on (IoU 0.894 ferrite, 0.801 martensite, 0.551 damage, mean over images),
so the scores can be compared; the challenge's own 143/20 lists are not in the archive. Training images that overlap a
val image are dropped. Unlabelled pixels are ignored. Val and test images are stored as four tiles at full
resolution, which together cover the whole image.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

SPEC = {
    "meta": {"modality": "SEM", "pixel_nm": None, "kV": None},
    "view": "image",
    "known": [],
    "ask": [],
    "classes": {},
    "maps": {"steel_ferrite": (0.72, 0.45), "steel_martensite": (0.28, 0.45), "steel_damage": (0.005, 0.07)},
    "one_of": True,  # one question at a time: "region" + the phase
    "dihedral": True,
    "main": "steel_iou",
    "higher": True,
    "baseline": 0.643,  # blur 2 px, then Otsu threshold per tile (bright = martensite)
}
VAL = ["0", "1", "10", "11", "12", *map(str, range(100, 128))]
OVERLAPS_VAL = ["34", "42", "96", "158"]
SIZE, CROPS = 256, 80  # crops per training image


def _load(z: zipfile.ZipFile, part: str, name: str) -> tuple[np.ndarray, ...]:
    """Grey image, then one mask each for ferrite, martensite and damage, all float32."""
    import cv2

    im, mask = (cv2.imdecode(np.frombuffer(z.read(f"nnU_Net/data/{part}/{d}/{name}.png"), np.uint8), how)
                for d, how in (("input", cv2.IMREAD_GRAYSCALE), ("output", cv2.IMREAD_COLOR)))
    mask = mask[..., 0]  # the blue channel alone tells the phases apart: 168 ferrite, 184 martensite, 21 damage
    h, w = np.minimum(im.shape, mask.shape)  # seven pairs differ by one row or column
    return tuple(a.astype(np.float32) for a in (im[:h, :w], *(mask[:h, :w] == v for v in (168, 184, 21))))


def _cut(arrays, r: int, c: int, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2

    from omnimic.contracts import encode_uint8_robust

    how = cv2.INTER_AREA if side >= SIZE else cv2.INTER_LINEAR
    im, *masks = (cv2.resize(a[r : r + side, c : c + side], (SIZE, SIZE), interpolation=how) for a in arrays)
    masks = np.stack(masks)
    phase = (masks.argmax(0) == np.arange(3)[:, None, None]).astype(np.uint8)
    return encode_uint8_robust(im)[0][None], phase, (masks.sum(0) > 0.99)[None].astype(np.uint8)


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(out.parents[1] / "prep/steel/raw/Microstructure_Segmetation/0_nnU_Net/nnU_Net.zip")
    names = {p: sorted(Path(n).stem for n in z.namelist() if n.startswith(f"nnU_Net/data/{p}/input/") and n.endswith(".png"))
             for p in ("training", "testing")}
    train = [n for n in names["training"] if n not in VAL + OVERLAPS_VAL]
    rng = np.random.default_rng(0)
    for split, part, ids in (("train", "training", train), ("val", "training", VAL), ("test", "testing", names["testing"])):
        items, source = [], []
        for n in ids:
            a = _load(z, part, n)
            h, w = a[0].shape
            if split == "train":
                sides = np.exp(rng.uniform(np.log(128), np.log(min(h, w)), CROPS)).astype(int)
                where = [(rng.integers(h - s + 1), rng.integers(w - s + 1), s) for s in sides]
                if len(spots := np.argwhere(a[3])):  # damage is rare: every second crop contains a damaged pixel
                    for i in range(0, CROPS, 2):
                        (r, c), s = spots[rng.integers(len(spots))], sides[i]
                        where[i] = (np.clip(r - rng.integers(s), 0, h - s), np.clip(c - rng.integers(s), 0, w - s), s)
            else:
                where = [(r, c, SIZE) for r in (0, h - SIZE) for c in (0, w - SIZE)]
            items += [_cut(a, *p) for p in where]
            source += [int(n)] * len(where)
        x, m, ok = (np.stack(v) for v in zip(*items))
        assert ok.mean() > 0.9
        print(split, len(ids), "images,", len(x), "items, shares", (m * ok).sum((0, 2, 3)) / ok.sum())
        np.savez(out / f"{split}.npz", x=x, map=m, valid=ok, source=np.array(source))


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    p, t, ok = np.asarray(pred["map"]).argmax(1), d["map"].argmax(1), d["valid"][:, 0] > 0

    def counts(a, b):
        return np.stack([(a & b & ok).sum((1, 2)), ((a | b) & ok).sum((1, 2))], 1).astype(float)

    def iou(c):  # NaN where a phase is neither there nor drawn
        return np.where(c[..., 1] > 0, c[..., 0] / np.maximum(c[..., 1], 1), np.nan)

    items = np.stack([counts(p == i, t == i) for i in range(3)], 1)  # (tiles, phase, intersection and union)
    images, which = np.unique(d["source"], return_inverse=True)

    def per_image(v):
        out = np.zeros((len(images), *v.shape[1:]))
        np.add.at(out, which, v)
        return out

    by_image = np.nanmean(iou(per_image(items)), 0)  # mean over whole images, as nnU-Net reports it
    n = per_image(ok.sum((1, 2)).astype(float))
    share = np.abs(per_image(((p == 1) & ok).sum((1, 2)).astype(float)) - per_image(((t == 1) & ok).sum((1, 2)).astype(float))) / n
    metrics = {"steel_iou": float(by_image[:2].mean()), "steel_ferrite_iou": float(by_image[0]),
               "steel_martensite_iou": float(by_image[1]), "steel_damage_iou": float(by_image[2]),
               "steel_pooled_iou": float(iou(items.sum(0))[:2].mean()), "steel_area_error": float(share.mean())}
    return metrics, 1 - np.nanmean(iou(items)[:, :2], 1)
