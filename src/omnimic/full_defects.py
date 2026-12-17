"""Point defects (1.25) on the whole 1024 x 1024 WSe2 images, all pixels measured: shared models against a matched filter.

    python -m omnimic.full_defects <root> <run> [<run> ...]          scores each run on the 12 val and 10 test images
    python -m omnimic.full_defects <root> --filter 1,5,20,85 --picks 3   fits the filter on that many labelled images

A run that never trained on real defects is asked "region + defect" as in the simulated crystals; others "centre + defect".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve

from omnimic.contracts import encode_uint8_robust, standardize
from omnimic.data import TASKS, describe
from omnimic.evaluate import turn
from omnimic.imagenet import ImageNetUNet
from omnimic.model import OmniMic
from omnimic.tasks.defects import EDGE, RADIUS, S, load, peaks

IDS = np.random.default_rng(125).permutation(np.arange(1, 108))  # the split of tasks/defects.py
SPLITS, STEP, R = {"val": IDS[85:97], "test": IDS[97:]}, 64, 12


def counts(p: np.ndarray, t: np.ndarray, size: int = 1024) -> np.ndarray:
    """Hits, extra, missed within RADIUS, one to one; the outer EDGE pixels do not count."""
    inside = lambda a: ((a >= EDGE) & (a <= size - 1 - EDGE)).all(1)
    d = np.linalg.norm(p[:, None] - t[None], axis=-1)
    i, j = linear_sum_assignment(np.where(d <= RADIUS, d, 1e3))
    ok = d[i, j] <= RADIUS
    return np.array([inside(t[j[ok]]).sum(), inside(np.delete(p, i[ok], 0)).sum(), inside(np.delete(t, j[ok], 0)).sum()])


def f1(c: np.ndarray) -> float:
    return float(2 * c[0] / max(2 * c[0] + c[1] + c[2], 1))


@torch.no_grad()
def draw(model, img: np.ndarray, real: bool, turns: bool = False) -> np.ndarray:
    """The defect picture of a whole image from overlapping crops, faded out towards each crop's border."""
    dev = next(model.parameters()).device
    n = len(range(0, 1024 - S + 1, STEP))
    tiles = np.stack([encode_uint8_robust(img[r : r + S, c : c + S])[0] for r in range(0, 1024 - S + 1, STEP) for c in range(0, 1024 - S + 1, STEP)])
    w = np.minimum(np.arange(S) + 1, S - np.arange(S)).clip(max=32) / 32.0
    w, task, name = np.outer(w, w), "defects" if real else "crystal", "defects_spots" if real else "wafer_defect"
    meta = {"modality": "STEM", "pixel_nm": None, "kV": None, "dose": None, **({"measured": 1.0} if real else {})}
    names = list(TASKS[task]["maps"]) if real else [name]  # as in training: both defect pictures at once, or one picture
    total, weight = np.zeros((1024, 1024)), np.zeros((1024, 1024))
    mean, std = TASKS[task]["maps"][name]
    for a in range(0, len(tiles), 75):
        t = torch.from_numpy(tiles[a : a + 75])[:, None].to(dev)
        x = torch.cat([t, torch.full_like(t, 255)], 1) if real else t
        b = {"task": task, "x": standardize(x), "obs": None, "known": None, "meta": tuple(torch.from_numpy(v).to(dev) for v in describe(meta, len(x))),
             "y": None, "label": None, "valid": None, "pictures": names, "map": torch.zeros(len(x), len(names), S, S, device=dev)}
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            m = sum(turn(model(b | {"x": turn(b["x"], k)})["map"][:, names.index(name)].float(), k, back=True) for k in range(8 if turns else 1))
        m = m.cpu().numpy() / (8 if turns else 1) * std + mean
        for i, p in enumerate(m, a):
            r, c = STEP * (i // n), STEP * (i % n)
            total[r : r + S, c : c + S] += w * p
            weight[r : r + S, c : c + S] += w
    return total / weight


def middles(m: np.ndarray) -> np.ndarray:
    """Centres of drawn discs (the answer to "region + defect"). Rule chosen on simulated crystals, without real images."""
    m = gaussian_filter(m, 2.0)
    return np.argwhere((m == maximum_filter(m, 9)) & (m > 0.3)).astype(float)


def fit_filter(ids: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Linear matched filter with hard negatives, and its threshold, from the labelled images `ids`."""
    data = [(prepare(a), p) for a, p in map(load, ids.tolist())]
    cut = lambda f, p: np.stack([f[a - R : a + R + 1, b - R : b + R + 1].ravel() for a, b in p if min(a, b) >= R and max(a, b) < 1024 - R])
    pos = np.concatenate([cut(f, np.round(p).astype(int)) for f, p in data])
    neg = np.concatenate([cut(f, rng.integers(R, 1024 - R, (400, 2))) for f, _ in data])
    for _ in range(4):
        C = np.cov(np.concatenate([pos - pos.mean(0), neg - neg.mean(0)]).T)
        w = np.linalg.solve(C + np.eye(len(C)) * np.trace(C) / len(C) * 0.02, pos.mean(0) - neg.mean(0)).reshape(2 * R + 1, -1)
        found = [candidates(f, w) for f, _ in data]
        wrong = [p[np.linalg.norm(p[:, None] - t[None], axis=-1).min(1) > 6][:400] for (p, _), (_, t) in zip(found, data)]
        neg = np.concatenate([neg, *[cut(f, p) for (f, _), p in zip(data, wrong)]])
    levels = np.quantile(np.concatenate([v[: 2 * len(t)] for (_, v), (_, t) in zip(found, data)]), np.linspace(0, 1, 60))
    best = max(levels, key=lambda h: f1(sum(counts(p[v >= h], t) for (p, v), (_, t) in zip(found, data))))
    return w, float(best)


def prepare(a: np.ndarray) -> np.ndarray:
    return gaussian_filter((a - a.mean()) / a.std(), 1.0)


def candidates(f: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = fftconvolve(np.pad(f, R, mode="reflect"), w[::-1, ::-1], mode="same")[R:-R, R:-R]
    p = np.argwhere(r == maximum_filter(r, 7))
    v = r[tuple(p.T)]
    o = np.argsort(-v)[:1500]
    return p[o], v[o]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--test", action="store_true", help="also the 10 test images; only for frozen settings")
    ap.add_argument("--filter", default="")
    ap.add_argument("--picks", type=int, default=3)
    a = ap.parse_args()
    splits = SPLITS if a.test else {"val": SPLITS["val"]}
    for run in a.runs:
        args = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
        if args["args"].get("imagenet"):
            model = ImageNetUNet("defects", 2, 0, pretrained=False)
            model.load_state_dict(args["ema"])
            args = args["args"]
        else:
            model, args = OmniMic.from_run(run)
        real = "defects" in args["tasks"].split(",")
        model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        for split, ids in splits.items():
            for turns in (False, True):
                c = sum(counts((peaks if real else middles)(draw(model, img, real, turns)), t) for img, t in map(load, ids.tolist()))
                print(f"{run} {split} real={real} turns={turns} F1 {f1(c):.3f} (hits, extra, missed {c.tolist()})", flush=True)
    for n in map(int, a.filter.split(",") if a.filter else []):
        for pick in range(1, a.picks + 1):  # the same images as --few defects=n --seed pick
            ids = np.random.default_rng([pick, 77]).permutation(np.unique(IDS[:85]))[:n]
            w, h = fit_filter(ids, np.random.default_rng(pick))
            for split, test in splits.items():
                c = 0
                for img, t in map(load, test.tolist()):
                    p, v = candidates(prepare(img), w)
                    c = c + counts(p[v >= h], t)
                print(f"filter n={n} pick={pick} {split} F1 {f1(c):.3f}", flush=True)


if __name__ == "__main__":
    main()
