"""Simulated lattices with missing or substituted atoms.

Training asks for column centres, column regions or defect regions, one per batch.
Defect centres are held out unless --ask-all is set.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from omnimic.tasks.defects import match, peaks, spots

S, ATOMS = 128, 700
SPEC = {
    "meta": {"modality": "STEM", "pixel_nm": None, "kV": None, "dose": None},
    "view": "image",
    "known": [],
    "ask": [],
    "classes": {},
    "maps": {"spacing_spots": (0.1, 0.3), "crystal_atom_regions": (0.1, 0.3), "wafer_defect": (0.1, 0.3),
             "defects_spots": (0.1, 0.3)},
    "one_of": True,
    "never_ask": ["defects_spots"],  # only in evaluation, unless training runs with --ask-all
    "dihedral": True,
    "main": "crystal_atom_f1",
    "higher": True,
    "baseline": None,
}


def lattice(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(positions, brightness, defect?, nearest distance in px) of a random two-dimensional crystal."""
    near = float(np.exp(rng.uniform(np.log(6.5), np.log(22))))
    kind = rng.choice(["honeycomb", "hexagonal", "square", "oblique"], p=[0.4, 0.2, 0.2, 0.2])
    light = rng.uniform(0.45, 1.0)
    if kind == "honeycomb":
        a, b, base = near * np.array([3**0.5, 0]), near * np.array([3**0.5 / 2, 1.5]), [(np.zeros(2), 1.0), (near * np.array([0, 1.0]), light)]
    else:
        angle = {"hexagonal": 60, "square": 90}.get(kind) or rng.uniform(65, 90)
        long = rng.uniform(1, 1.5) if kind == "oblique" else 1.0
        a, b = near * np.array([1.0, 0]), near * long * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        base = [(np.zeros(2), 1.0)]
        if rng.random() < 0.4:  # a second atom in the middle of a larger cell
            a, b, base = 1.5 * a, 1.5 * b, [*base, (0.75 * (a + b), light)]
    n = int(2 * S / near) + 4
    i, j = (g.ravel() for g in np.mgrid[-n : n + 1, -n : n + 1])
    t = rng.uniform(0, 2 * np.pi)
    turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    pos = np.concatenate([i[:, None] * a + j[:, None] * b + o for o, _ in base]) @ turn.T + rng.uniform(0, near, 2) + S / 2
    bright = np.repeat([w for _, w in base], len(i))
    which = np.repeat(np.arange(len(base)), len(i))
    ok = ((pos > -6) & (pos < S + 5)).all(1)
    pos, bright, which = pos[ok], bright[ok], which[ok]
    bad = rng.random(len(pos)) < rng.choice([0.0, 0.01, 0.03, 0.06])
    if rng.random() < 0.6:  # usually only one kind of atom goes missing
        bad &= which == rng.integers(len(base))
    factor = np.where(rng.random(len(pos)) < 0.85, rng.uniform(0, 0.65, len(pos)), rng.uniform(1.5, 2.2, len(pos)))
    return pos + rng.normal(0, 0.02 * near, pos.shape), np.where(bad, bright * factor, bright), bad, near


def discs(pts: np.ndarray, radius: float) -> np.ndarray:
    g = np.arange(S)
    m = np.zeros((S, S), bool)
    for r, c in pts:
        m |= (g[:, None] - r) ** 2 + (g[None] - c) ** 2 <= radius**2
    return m.astype(float)


def item(seed: int) -> tuple:
    from scipy.ndimage import gaussian_filter

    from omnimic.contracts import encode_uint8_robust

    rng = np.random.default_rng([118, seed])
    pos, bright, bad, near = lattice(rng)
    width, g = near * rng.uniform(0.18, 0.38), np.arange(S)
    rows, cols = (np.exp(-((g[None] - pos[:, k, None]) ** 2) / (2 * width**2)) for k in (0, 1))
    x = np.einsum("k,kr,kc->rc", bright, rows, cols)
    x = x / x.max() + rng.uniform(0, 0.3) * gaussian_filter(rng.normal(size=(S, S)), rng.uniform(10, 40)) * 30 + rng.uniform(0.05, 0.5)
    counts = np.exp(rng.uniform(np.log(4), np.log(300)))
    x = rng.poisson(np.maximum(x, 0) * counts).astype(float)
    if rng.random() < 0.5:
        x = gaussian_filter(x, rng.uniform(0.3, 0.9))
    pts = np.full((2, ATOMS, 2), np.nan, np.float32)
    for k, p in enumerate((pos[:ATOMS], pos[bad][:ATOMS])):
        pts[k, : len(p)] = p
    radius = 0.42 * near
    maps = np.stack([spots(pos), discs(pos, radius), discs(pos[bad], radius), spots(pos[bad])])
    return encode_uint8_robust(x)[0][None], maps.astype(np.float16), pts


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for name, start, n in (("train", 0, 24000), ("val", 10**6, 400)):
            x, m, pts = (np.stack(c) for c in zip(*ex.map(item, range(start, start + n), chunksize=50)))
            np.savez(out / f"{name}.npz", x=x, map=m, **({"pts": pts} if name == "val" else {}))


def f1(pictures: np.ndarray, points: np.ndarray) -> float:
    """F1 of the peaks of (n, S, S) pictures against (n, K, 2) true positions."""
    r = np.array([match(peaks(m), t[np.isfinite(t[:, 0])])[:3] for m, t in zip(pictures, points)], float).sum(0)
    return float(2 * r[0] / max(2 * r[0] + r[1] + r[2], 1))


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    p, t = pred["map"][:, 1:3] > 0.5, d["map"][:, 1:3] > 0.5
    iou = (p & t).sum((0, 2, 3)) / np.maximum((p | t).sum((0, 2, 3)), 1)
    return {"crystal_atom_f1": f1(pred["map"][:, 0], d["pts"][:, 0]), "crystal_atom_region_iou": float(iou[0]),
            "crystal_defect_region_iou": float(iou[1]), "crystal_defect_f1": f1(pred["map"][:, 3], d["pts"][:, 1])}, np.abs(pred["map"] - d["map"]).mean((1, 2, 3))
