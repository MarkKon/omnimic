"""Atomap comparator. Use same encoded inputs, peak rendering, matching and penalties as OmniMic."""

import importlib.metadata
import itertools
import json
import multiprocessing
import os
from pathlib import Path

import atomap.api as am
import numpy as np
from hyperspy.signals import Signal2D
from scipy.ndimage import gaussian_filter

from omnimic.tasks import spacing

root = Path(os.environ["D"]) / "tasks/spacing"
out = Path(os.environ["OUT"])


def run(job, coordinates=False):
    image, (sigma, sep, threshold) = job
    sm = gaussian_filter(image.astype(float), sigma)
    signal = Signal2D(np.pad(sm, 16, mode="reflect"))
    p = am.get_atom_positions(signal, separation=sep, threshold_rel=threshold)
    if len(p) < 2:
        return np.empty((0, 2)) if coordinates else np.zeros((128, 128))
    sub = am.Sublattice(
        p, image=np.pad(gaussian_filter(image.astype(float), 1.0), 16, mode="reflect")
    )
    sub.find_nearest_neighbors()
    sub.refine_atom_positions_using_center_of_mass(mask_radius=6, show_progressbar=False)
    yx = np.column_stack([sub.y_position, sub.x_position]) - 16
    return (np.asarray if coordinates else spacing.spots)(yx[((yx >= -4) & (yx < 132)).all(axis=1)])


def evaluate(pool, cfg, split, n):
    with np.load(root / (split + ".npz")) as z:
        d = {k: z[k][:n] for k in ("x", "pts", "layer", "pixel_pm")}
    pred = np.stack(pool.map(run, [(x[0], cfg) for x in d["x"]], chunksize=4))
    scores = spacing.score({"map": pred[:, None]}, d)[0]
    print(split, n, cfg, scores)
    return dict(cfg=cfg, split=split, n=n, **scores)


if __name__ == "__main__":
    print(importlib.metadata.version("atomap"))
    with multiprocessing.Pool(4) as pool:
        candidates = [
            evaluate(pool, c, "val", 64)
            for c in itertools.product((1.5, 2.5, 3.5), (7, 10), (0.15, 0.3))
        ]
        best = min(candidates, key=lambda r: r["spacing_err_pm"])["cfg"]
        answer = {
            "package": importlib.metadata.version("atomap"),
            "selection": candidates,
            "test": evaluate(pool, best, "test", 400),
        }
        (out / "atomap.json").write_text(json.dumps(answer, indent=2))
