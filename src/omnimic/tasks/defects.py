"""Challenge 1.25: find point defects in WSe2 when only a share of the image pixels was measured.

Data: EMSeek atomic_defects/WSe2 (Hugging Face gary23ai/EMSeek), 107 images of 1024 x 1024 with about 150 marked
defects each. Views: the sparse image (missing pixels = mean of the measured ones) and the 0/1 sampling mask.
Target: a picture with a Gaussian spot on every defect. Images are split before cropping: 85 train, 12 val, 10 test.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import linear_sum_assignment

RAW = Path(os.environ.get("OMNIMIC_PREP", "prep")) / "defects/raw"
S, SIGMA, RADIUS, EDGE, KMAX = 128, 2.0, 5.0, 4, 40  # crop size, spot width, match distance, ignored border (all px)
FRACTIONS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)

SPEC = {
    "meta": {"modality": "STEM", "pixel_nm": None, "kV": None, "dose": None,
             "measured": lambda d: (d["known"][:, 0] + 1) / 2},
    "view": "image",
    "known": ["_defects_fraction"],  # 2 * measured share - 1
    "ask": [],
    "classes": {},
    "maps": {"defects_spots": (0.004, 0.05), "wafer_defect": (0.01, 0.1)},
    "derive": {"wafer_defect": ("defects_spots", 0.5)},  # the same defects as outlines
    "dihedral": True,
    "main": "defects_f1",
    "higher": True,
    # blur fill + linear filter; weak on crops: 0.50 at 100 % measured, 0.93 on full images
    "baseline": 0.457,
}


def spots(pts: np.ndarray) -> np.ndarray:
    g = np.arange(S)
    m = np.zeros((S, S))
    for r, c in pts:
        m = np.maximum(m, np.exp(-((g[:, None] - r) ** 2 + (g[None] - c) ** 2) / (2 * SIGMA**2)))
    return m


def peaks(m: np.ndarray, thr: float = 0.3) -> np.ndarray:
    """Sub-pixel peak positions (row, col) from a parabola through the log of the smoothed map."""
    m = gaussian_filter(np.nan_to_num(m.astype(np.float64)), 1.0)
    r, c = np.nonzero((m == maximum_filter(m, 5)) & (m > thr) & (m > m.min()))
    q = np.log(np.pad(np.maximum(m, 1e-4), 1, mode="edge"))
    r, c = r + 1, c + 1
    dr = (q[r + 1, c] - q[r - 1, c]) / np.maximum(2 * (2 * q[r, c] - q[r + 1, c] - q[r - 1, c]), 1e-6)
    dc = (q[r, c + 1] - q[r, c - 1]) / np.maximum(2 * (2 * q[r, c] - q[r, c + 1] - q[r, c - 1]), 1e-6)
    return np.stack([r - 1 + dr.clip(-0.5, 0.5), c - 1 + dc.clip(-0.5, 0.5)], 1)


def match(p: np.ndarray, t: np.ndarray) -> tuple[int, int, int, np.ndarray]:
    """One-to-one matching within RADIUS -> hits, extra, missed, distances. Points near the border are not counted."""
    inside = lambda a: ((a >= EDGE) & (a <= S - 1 - EDGE)).all(1)
    dist = np.linalg.norm(p[:, None] - t[None], axis=-1)
    i, j = linear_sum_assignment(np.where(dist <= RADIUS, dist, 1e3))
    ok = dist[i, j] <= RADIUS
    i, j = i[ok], j[ok]
    keep = inside(t[j])
    extra = inside(np.delete(p, i, 0)).sum()
    return int(keep.sum()), int(extra), int(inside(np.delete(t, j, 0)).sum()), dist[i, j][keep]


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    res = [match(peaks(m[0]), t[np.isfinite(t[:, 0])]) for m, t in zip(pred["map"], d["pts"])]
    n = np.array([r[:3] for r in res], float)
    frac = np.asarray(d["fraction"])
    out = {}

    def add(sel: np.ndarray, tail: str) -> None:
        hit, extra, miss = n[sel].sum(0)
        dist = np.concatenate([res[i][3] for i in np.flatnonzero(sel)] + [np.zeros(0)])
        out["defects_f1" + tail] = 2 * hit / max(2 * hit + extra + miss, 1)
        out["defects_precision" + tail] = hit / max(hit + extra, 1)
        out["defects_recall" + tail] = hit / max(hit + miss, 1)
        out["defects_pos_err_px" + tail] = float(dist.mean()) if len(dist) else float("nan")

    add(np.ones(len(n), bool), "")
    for f in np.unique(frac.round(3)):
        add(np.isclose(frac, f, atol=2e-3), f"_{round(100 * f):d}pct")
    return out, (n[:, 1] + n[:, 2]) / np.maximum(2 * n[:, 0] + n[:, 1] + n[:, 2], 1)


def load(k: int) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    img = np.asarray(Image.open(RAW / f"image/{k}.png"), dtype=np.float32)
    box = np.loadtxt(RAW / f"bbox/{k}.txt", ndmin=2)
    return img, box[:, [2, 1]] * 1024 - 0.5  # row, col


def crops(job: tuple[int, int, bool]) -> list[tuple]:
    """Random crops of one image: in training half of them rotated and zoomed, otherwise the pixels as stored."""
    k, n, augment = job
    from omnimic.contracts import encode_uint8_robust

    rng = np.random.default_rng(250_000 + k)
    img, pts = load(k)
    mid = (S - 1) / 2
    grid = np.stack(np.meshgrid(np.arange(S) - mid, np.arange(S) - mid, indexing="ij"))
    out = []
    for i in range(n):
        a, z = (rng.uniform(0, 2 * np.pi), rng.uniform(0.75, 1.2)) if augment and i % 2 else (0.0, 1.0)
        M = z * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pad = int(np.ceil(z * S * 0.71)) + 2 if a else S // 2
        cen = rng.integers(pad, 1024 - pad + 1, 2) - 0.5
        x = map_coordinates(img, np.einsum("ij,jkl->ikl", M, grid) + cen[:, None, None], order=1, mode="reflect")
        p = (pts - cen) @ np.linalg.inv(M).T + mid
        p = p[((p > -4) & (p < S + 3)).all(1)][:KMAX]
        f = FRACTIONS[i % len(FRACTIONS)] if not augment else float(np.exp(rng.uniform(np.log(0.05), np.log(1.3))))
        f = min(f, 1.0)
        mask = rng.random((S, S)) < f
        q = encode_uint8_robust(np.where(mask, x, np.nan))[0]
        q = np.where(mask, q, np.uint8(round(float(q[mask].mean()))))
        full = np.full((KMAX, 2), np.nan, np.float32)
        full[: len(p)] = p
        out.append((np.stack([q, mask * np.uint8(255)]).astype(np.uint8), [2 * f - 1], spots(p)[None], full, f, k))
    return out


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ids = np.random.default_rng(125).permutation(np.arange(1, 108))
    for name, part, n in (("train", ids[:85], 236), ("val", ids[85:97], 77), ("test", ids[97:], 98)):
        with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
            rows = [r for c in ex.map(crops, [(int(k), n, name == "train") for k in part]) for r in c]
        x, known, m, pts, frac, src = (np.array(c) for c in zip(*rows))
        np.savez(out / f"{name}.npz", x=x, known=known.astype(np.float32), map=m.astype(np.float16), pts=pts,
                 fraction=frac.astype(np.float32), source=src)
