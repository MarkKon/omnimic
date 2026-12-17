"""Find the atomic columns in two test tiles and measure the distances between them.

Tiles: 128 x 128 px quarters of simulated In2Se3 test images, the middle-ranked (89) and the worst (272) of 400.
Run from the repository root: uv run --no-sync python challenges/1.20/measure.py   (CPU, under a minute)
It runs the model, compares it with the maps saved by the test run, and writes results/example.json.
"""

import json
from pathlib import Path

import numpy as np
import torch

from omnimic import weights
from omnimic.data import TASKS, Data
from omnimic.evaluate import predict
from omnimic.model import OmniMic
from omnimic.tasks.spacing import LIMIT, PX, match, peaks

here = Path(__file__).resolve().parent / "results"
GROUPS = {0: "in_plane", 1: "out_of_plane", 4: "vdw_gap"}


def layers(p):
    """Layer number (0 to 4 in each quintuple layer) of every column, from the geometry of the true positions alone."""
    d = (p[:, None] - p[None]).reshape(-1, 2)
    d = d[(np.linalg.norm(d, axis=1) * PX > 330) & (np.linalg.norm(d, axis=1) * PX < 360) & (d[:, 0] > 0)]
    # Along a layer, all neighbours share one vector: take the one that repeats most often.
    v = d[np.argmax((np.linalg.norm(d[:, None] - d[None], axis=-1) < 1).sum(1))]
    h = p @ np.array([v[1], -v[0]]) / np.linalg.norm(v)
    order = np.argsort(h)
    row = np.zeros(len(p), int)
    row[order] = np.r_[0, np.cumsum(np.diff(h[order]) > 4)]
    centre = np.array([h[row == r].mean() for r in range(row.max() + 1)])
    gap = int(np.argmax(np.diff(centre)))  # the widest step is the van der Waals gap
    return (row - gap - 1) % 5, row, np.diff(centre) * PX


def distances(p, t, layer, row):
    a, b = np.triu_indices(len(t), 1)
    true, found = (np.linalg.norm(q[a] - q[b], axis=1) * PX for q in (t, p))
    step = np.abs(layer[a] - layer[b])
    keep = np.isin(step, list(GROUPS)) & (true < 460)  # the same rule as omnimic.tasks.spacing.score
    return [{"kind": GROUPS[s], "columns": [int(i), int(j)], "pm": round(float(f), 2), "true_pm": round(float(q), 2)}
            for i, j, s, f, q in zip(a[keep], b[keep], step[keep], found[keep], true[keep])]


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    z = np.load(here / "tiles.npz")
    model = OmniMic.from_run(weights.path())[0].eval()
    data = Data(".", [], torch.device("cpu"))
    spec = TASKS["spacing"]
    known = np.full((len(z["x"]), 1), (PX - 10) / 3, np.float32)
    data._put("spacing", "test", z["x"], meta=spec["meta"] | {"pixel_nm": spec["meta"]["pixel_nm"]({"known": known})})
    data.map["spacing/test"] = torch.zeros(len(z["x"]), len(spec["maps"]), 128, 128)  # only the shape is used
    mean, std = spec["maps"]["spacing_spots"]
    maps = predict(model, data, "spacing", np.arange(len(z["x"])), split="test", turns=True)["map"][:, 0] * std + mean
    out = []
    for i, n in enumerate(z["index"]):
        saved, p = peaks(z["pred"][i]), peaks(maps[i])
        t = peaks(z["truth"][i])
        extra, missed, j, found = match(p, t, LIMIT / PX)
        assert len(saved) == len(p)
        layer, row, steps = layers(t[j])
        err = np.linalg.norm(found - t[j], axis=1) * PX
        out.append({"tile": int(n), "single_pass_error_pm": float(z["error"][n]), "extra": extra, "missed": missed,
                    "mean_error_pm": float(err.mean()), "shift_from_saved_run_pm": float(np.linalg.norm(p - saved, axis=1).max() * PX),
                    "all_columns_xy": p[:, ::-1].round(3).tolist(), "columns_xy": found[:, ::-1].round(3).tolist(),
                    "true_xy": t[j][:, ::-1].round(3).tolist(), "layer": layer.tolist(), "row": row.tolist(),
                    "row_steps_pm": steps.round(1).tolist(), "distances": distances(found, t[j], layer, row)})
        print(n, {k: v for k, v in out[-1].items() if not isinstance(v, list)}, out[-1]["row_steps_pm"])
        for d in out[-1]["distances"]:
            print("  ", d)
    (here / "example.json").write_text(json.dumps(out) + "\n")
    # Is the simulated crystal polar? Compare the steps below and above the middle Se layer in every tile we kept.
    steps = {}
    for n, t in zip(z["checked_index"], z["checked_true"]):
        _, row, step = layers(t[np.isfinite(t[:, 0])])
        gap = int(np.argmax(step))
        i = gap - 3 if gap >= 3 else gap + 2  # from In to the middle Se layer, then from there to the next In
        steps[int(n)] = step[i : i + 2].round(2).tolist()
    (here / "middle_layer.json").write_text(json.dumps({"tile: steps around the middle Se layer (pm, true positions)": steps}, indent=1) + "\n")
    print("middle Se layer, steps to both In layers (pm):", steps)
