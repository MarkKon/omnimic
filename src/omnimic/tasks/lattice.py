"""Challenge 2.8: read the in-plane lattice of a 2D material from one simulated STEM image (C2DB materials).

The challenge images are 256 x 256 at 0.05 A per pixel (checked: redrawing the labelled structures at that scale matches
the images, correlation 0.98). Which side is called a and which b follows the database, not the picture, so we ask for
the short side, the long side and, as a class, which of the two is a.
train = challenge train images in 4 mirror versions + images redrawn from the same structures with new side lengths,
rotation, pixel size and noise. val = unchanged challenge train images of held-out chemical formulas. test = the
challenge's test images. Labels of 119 degrees are 120 cut to a whole number (checked on images) and are repaired.

prepare() needs LATTICE_DATA=<folder with the two parquet files>.
"""

from __future__ import annotations

import io
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SPEC = {
    "meta": {"modality": "STEM", "pixel_nm": lambda d: (0.05 + 0.01 * d["known"][:, 0]) / 10, "kV": None},
    "view": "image",
    "known": ["_lattice_px"],  # (pixel size in A - 0.05) / 0.01
    "ask": ["lattice_short", "lattice_long", "lattice_gamma"],
    "classes": {"lattice_system": 4, "lattice_a_side": 3},  # square, rectangular, hexagonal, other | equal, a<b, a>b
    "maps": {},
    "spectrum": True,  # repeating patterns are easy to read in the frequency spectrum
    "dihedral": False,
    "main": "a_mae",  # A, as in the challenge (target: below 0.3)
    "higher": False,
    "baseline": 0.573,  # two shortest autocorrelation vectors, on val (0.567 on test); constant prediction: 0.905
}
MEAN, STD = np.array([4.1, 4.5, 107.0]), np.array([1.2, 1.4, 15.0])
ELEMENTS = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U"]


def parse(answer: str):
    """Answer text -> a, b, gamma as printed, atomic numbers, in-plane fractional positions."""
    lines = answer.split(". The miller")[0].strip().splitlines()
    (a, b, _), (_, _, g) = (map(float, line.split()) for line in lines[:2])
    atoms = [line.split() for line in lines[2:]]
    return a, b, g, np.array([ELEMENTS.index(t[0]) + 1 for t in atoms]), np.array([t[1:3] for t in atoms], float)


def repair(a, b, g):
    """Undo the cut to whole degrees; (a, b, g) and (a, b, 180 - g) are the same lattice, so keep g >= 90."""
    if g in (59.0, 119.0) and abs(a - b) < 0.015:
        g += 1
    elif g not in (60.0, 90.0, 120.0):
        g += 0.5
    return max(g, 180.0 - g)


def targets(a, b, g, side_known=True):
    equal = abs(a - b) < 0.015
    system = (0 if equal else 1) if abs(g - 90) < 0.5 else 2 if equal and abs(g - 120) < 0.5 else 3
    side = (0 if equal else 1 if a < b else 2) if side_known else -1
    return (np.array([min(a, b), max(a, b), g]) - MEAN) / STD, (system, side)


def redraw(job):
    """One new image of a known structure: a Gaussian spot of weight Z^p per atom, then noise as in the originals."""
    from scipy.ndimage import gaussian_filter

    seed, (a, b, g, Z, frac) = job
    rng = np.random.default_rng(seed)
    g0, g = g, repair(a, b, g)
    if g0 < 89:  # g was folded to 180 - g, which is b -> -b
        frac = frac * [1, -1]
    stretch = rng.uniform(0.88, 1.12, 2)
    if abs(g - 90) > 0.5 or rng.random() < 0.5:  # keep a = b where the symmetry needs it
        stretch[1] = stretch[0]
    a, b = np.array([a, b]) * stretch
    px = 0.05 if rng.random() < 0.3 else rng.uniform(0.035, 0.065)
    turn = rng.choice([0, 90]) if rng.random() < 0.4 else rng.uniform(0, 360)
    t, u = np.radians(turn), np.radians(turn + g)
    A = np.array([[a * np.cos(t), a * np.sin(t)], [b * np.cos(u), b * np.sin(u)]]) / px
    n = int(np.ceil(230 / (min(a, b) / px * np.sin(np.radians(g))))) + 2
    cells = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 2), -1).reshape(-1, 2) + rng.uniform(0, 1, 2)
    sigma, power, grid, img = rng.uniform(0.41, 0.46) / px, rng.uniform(1.6, 2.1), np.arange(256), np.zeros((256, 256))
    for z, f in zip(Z, frac):
        p = (cells + f) @ A + 128
        p = p[((p > -4 * sigma) & (p < 256 + 4 * sigma)).all(1)]
        e = np.exp(-((grid[:, None, None] - p[None]) ** 2) / (2 * sigma**2))
        img += float(z) ** power * e[:, :, 1] @ e[:, :, 0].T
    img /= img.max()
    noise = gaussian_filter(rng.normal(size=img.shape), rng.uniform(0.8, 1.3))
    img = 0.04 + 0.85 * img + (0.026 + 0.015 * img) * noise / noise.std()
    return np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), (px - 0.05) / 0.01, *targets(a, b, g, False)


def prepare(out: Path, n_redraw: int = 28000) -> None:
    import pandas as pd
    from PIL import Image

    def load(split):
        d = pd.read_parquet(Path(os.environ["LATTICE_DATA"]) / f"{split}-00000-of-00001.parquet")
        x = np.stack([np.asarray(Image.open(io.BytesIO(i["bytes"])).convert("L")) for i in d["image"]])
        return np.array(d["id"], dtype="U80"), x, [parse(s) for s in d["answer"]]

    def save(name, x, px, y, label, **extra):
        np.savez(out / f"{name}.npz", x=np.asarray(x)[:, None], known=np.array(px, np.float32)[:, None],
                 y=np.array(y, np.float32), label=np.array(label, np.int64), **extra)

    def real(name, ids, x, rows):
        y, label = zip(*[targets(a, b, repair(a, b, g)) for a, b, g, _, _ in rows])
        save(name, x, np.zeros(len(x)), y, label, id=ids, abg=np.array([r[:3] for r in rows]))

    ids, x, rows = load("train")
    formula = np.array([i.split("-")[0] for i in ids])
    names = np.random.default_rng(0).permutation(np.unique(formula))
    held = np.isin(formula, names[: len(names) // 10])
    real("val", ids[held], x[held], [r for r, h in zip(rows, held) if h])
    real("test", *load("test"))
    x, rows = x[~held], [r for r, h in zip(rows, held) if not h]
    y, label = zip(*[targets(a, b, repair(a, b, g)) for a, b, g, _, _ in rows])
    with Pool(len(os.sched_getaffinity(0))) as pool:
        jobs = [(10**9 + i, rows[i % len(rows)]) for i in range(n_redraw)]
        nx, npx, ny, nl = zip(*pool.imap(redraw, jobs, chunksize=50))
    flips = np.concatenate([x, x[:, ::-1], x[:, :, ::-1], x[:, ::-1, ::-1]])
    save("train", np.concatenate([flips, np.stack(nx)]), [0.0] * len(flips) + list(npx), list(y) * 4 + list(ny),
         list(label) * 4 + list(nl))


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    """Errors in A and degrees against the repaired labels; a_mae uses the predicted side for "which one is a"."""
    p, t = pred["y"] * STD + MEAN, d["y"] * STD + MEAN
    err, side = np.abs(p - t), pred["prob"]["lattice_a_side"].argmax(1)
    short, long, mid = p[:, 0], p[:, 1], p[:, :2].mean(1)
    a = np.choose(side, [mid, short, long])
    b = np.choose(side, [mid, long, short])
    m = {"a_mae": np.abs(a - d["abg"][:, 0]).mean(), "b_mae": np.abs(b - d["abg"][:, 1]).mean(),
         "short_mae": err[:, 0].mean(), "long_mae": err[:, 1].mean(), "gamma_mae": err[:, 2].mean(),
         "system_acc": (pred["prob"]["lattice_system"].argmax(1) == d["label"][:, 0]).mean(),
         "a_side_acc": (side == d["label"][:, 1]).mean()}
    return {k: float(v) for k, v in m.items()}, err[:, 0] + err[:, 1] + err[:, 2] / 15
