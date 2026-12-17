"""Challenge 1.20: exact positions of atomic columns in simulated HAADF-STEM images of In2Se3 quintuple layers.

Data: the challenge's own 1,000 simulated images (256 x 256, 0.0992 A per pixel, 10-50 nm thick, known positions).
Target: a picture with a Gaussian spot on every column. One pixel is 9.9 pm; the centre of a clean spot can be read
to about 0.01 px, so the pixel grid is not the limit and nothing is upsampled. Images are split before cropping:
800 train, 100 val, 100 test. Val and test are the four quarters of each image, as stored.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import linear_sum_assignment

RAW = Path(os.environ.get("OMNIMIC_PREP", "prep")) / "spacing/raw/datasets_In2Se3"
PX = 9.9172  # pm per pixel in the stored images
S, SIGMA, EDGE, KMAX = 128, 2.0, 4, 80  # crop size, spot width, ignored border (px), most columns per crop
LIMIT = 50.0  # pm, the challenge's match distance; also the error charged for a missed or extra column

SPEC = {
    "meta": {"modality": "STEM", "pixel_nm": lambda d: (10 + 3 * d["known"][:, 0]) / 1000, "kV": None, "dose": None},
    "view": "image",
    "known": ["_spacing_pixel"],  # (pixel size in pm - 10) / 3
    "ask": [],
    "classes": {},
    "maps": {"spacing_spots": (0.04, 0.15), "crystal_atom_regions": (0.1, 0.3)},
    "derive": {"crystal_atom_regions": ("spacing_spots", 0.5)},  # the same atoms as outlines
    "dihedral": True,
    "main": "spacing_err_pm",
    "higher": False,
    "baseline": 10.36,  # smoothing, local maxima, centre of mass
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


def match(p: np.ndarray, t: np.ndarray, radius: float) -> tuple[int, int, np.ndarray, np.ndarray]:
    """One-to-one matching -> extra, missed, indices and found positions of the true points. Border not counted."""
    inside = lambda a: ((a >= EDGE) & (a <= S - 1 - EDGE)).all(1)
    dist = np.linalg.norm(p[:, None] - t[None], axis=-1)
    i, j = linear_sum_assignment(np.where(dist <= radius, dist, 1e3))
    ok = dist[i, j] <= radius
    i, j = i[ok], j[ok]
    extra, missed = inside(np.delete(p, i, 0)).sum(), inside(np.delete(t, j, 0)).sum()
    keep = inside(t[j])
    return int(extra), int(missed), j[keep], p[i][keep]


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    """Position error in pm, and errors of the neighbour distances within a layer, between layers and across the gap."""
    per, hits, extras, misses, every = [], 0, 0, 0, []
    gaps = {"in_plane": [], "out_of_plane": [], "vdw_gap": []}
    for m, t, layer, px in zip(pred["map"], d["pts"], d["layer"], d["pixel_pm"]):
        ok = np.isfinite(t[:, 0])
        t, layer = t[ok], layer[ok]
        extra, miss, j, p = match(peaks(m[0]), t, LIMIT / px)
        t, layer = t[j], layer[j]
        err = np.linalg.norm(p - t, axis=1) * px
        per.append((err.sum() + LIMIT * (extra + miss)) / max(len(err) + extra + miss, 1))
        every.append(err)
        hits, extras, misses = hits + len(err), extras + extra, misses + miss
        a, b = np.triu_indices(len(t), 1)
        true = np.linalg.norm(t[a] - t[b], axis=1) * px
        found = np.linalg.norm(p[a] - p[b], axis=1) * px
        step = np.abs(layer[a] - layer[b])
        for name, s in (("in_plane", 0), ("out_of_plane", 1), ("vdw_gap", 4)):
            sel = (step == s) & (true < 460)
            gaps[name].append((found - true)[sel])
    err, n = np.concatenate(every), hits + extras + misses
    out = {
        "spacing_err_pm": (err.sum() + LIMIT * (extras + misses)) / max(n, 1),
        "spacing_matched_err_pm": float(err.mean()) if len(err) else float("nan"),
        "spacing_matched_std_pm": float(err.std()) if len(err) else float("nan"),
        "spacing_f1": 2 * hits / max(hits + n, 1),
    }
    for name, g in gaps.items():
        g = np.concatenate(g)
        out[f"spacing_{name}_bias_pm"], out[f"spacing_{name}_std_pm"] = (g.mean(), g.std()) if len(g) else (np.nan,) * 2
    return {k: float(v) for k, v in out.items()}, np.array(per)


def crops(job: tuple) -> list[tuple]:
    k, pts, layer, n = job
    import tifffile

    from omnimic.contracts import encode_uint8_robust

    rng = np.random.default_rng(200_000 + k)
    img = tifffile.imread(RAW / f"N1000_clean10_low0_high90/images/img_{k:04d}.tif").astype(np.float64)
    mid = (S - 1) / 2
    grid = np.stack(np.meshgrid(np.arange(S) - mid, np.arange(S) - mid, indexing="ij"))
    out = []
    for i in range(n or 4):
        z, cen = 1.0, np.array([i // 2, i % 2]) * S + mid  # the four quarters
        if n:
            z = rng.uniform(0.7, 1.4) if i % 2 else 1.0
            half = int(np.ceil(z * S / 2))
            cen = rng.integers(half, 257 - half, 2) - 0.5
        x = map_coordinates(img, z * grid + cen[:, None, None], order=3, mode="reflect")
        p = (pts - cen) / z + mid
        sel = np.flatnonzero(((p > -4) & (p < S + 3)).all(1))[:KMAX]
        full, lay = np.full((KMAX, 2), np.nan, np.float32), np.zeros(KMAX, np.int8)
        full[: len(sel)], lay[: len(sel)] = p[sel], layer[sel]
        out.append((encode_uint8_robust(x)[0][None], [(z * PX - 10) / 3], spots(p[sel])[None], full, lay, z * PX, k))
    return out


def prepare(out: Path) -> None:
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(RAW / "N1000_clean10_low0_high90/labels.csv")
    lab = {k: (g[["y_px", "x_px"]].to_numpy(), g.layer.str[1:].astype(int).to_numpy()) for k, g in lab.groupby("image_id")}
    ids = np.random.default_rng(120).permutation(1000)
    for name, part, n in (("train", ids[:800], 25), ("val", ids[800:900], 0), ("test", ids[900:], 0)):
        with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
            rows = [r for c in ex.map(crops, [(int(k), *lab[k], n) for k in part]) for r in c]
        x, known, m, pts, layer, px, src = (np.array(c) for c in zip(*rows))
        np.savez(out / f"{name}.npz", x=x, known=known.astype(np.float32), map=m.astype(np.float16), pts=pts,
                 layer=layer, pixel_pm=px.astype(np.float32), source=src)
