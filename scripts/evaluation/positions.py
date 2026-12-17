"""Audit the chosen Atomap configuration at native coordinates, bypassing spot rendering."""

import json
import multiprocessing
import os
from functools import partial
from pathlib import Path

import numpy as np
from atom import root, run, spacing

if __name__ == "__main__":
    with np.load(root / "test.npz") as z:
        d = {k: z[k] for k in ("x", "pts", "layer", "pixel_pm")}
    cfg = (2.5, 7, 0.15)
    with multiprocessing.Pool(4) as pool:
        native = pool.map(
            partial(run, coordinates=True), [(x[0], cfg) for x in d["x"]], chunksize=4
        )
    # The score routine iterates over one map per item and calls peaks(map[0]).
    # Pass the original coordinates to its matcher directly.
    spacing.peaks = lambda xy: xy
    scores, err = spacing.score({"map": [[p] for p in native]}, d)
    print(scores)
    (Path(os.environ["OUT"]) / "native.json").write_text(json.dumps(scores, indent=2))
