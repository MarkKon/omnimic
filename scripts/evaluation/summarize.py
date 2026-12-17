"""Summarise the paired sparse test from the per-image counts."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
df = pd.DataFrame(json.loads((root / "sparse.json").read_text()))
assert len(df) == 105 and (df.crops == 140).all()
sparse = (
    df.groupby(["start", "method", "pct"])[
        ["f1", "precision", "recall", "pos_px", "net_ms", "total_ms"]
    ]
    .mean()
    .reset_index()
)
sparse.to_csv(root / "sparse.csv", index=False)

# Paired source-image bootstrap. Three fixed training picks, not three times as many independent test cases.
rng = np.random.default_rng(42)
samples = rng.integers(10, size=(5000, 10))
ci = []
for pct in sorted(df.pct.unique()):
    by = {}
    for method in ["direct", "fill", "blur"]:
        sub = df[(df.start == "core-1") & (df.pct == pct) & (df.method == method)].sort_values(
            "pick"
        )
        counts = np.array([[b[k] for k in sorted(b)] for b in sub.by_image])
        h, e, m = counts[:, samples, :].sum(2).transpose(2, 0, 1)
        by[method] = (2 * h / (2 * h + e + m)).mean(0)
    for other in ("fill", "blur"):
        diff = by["direct"] - by[other]
        ci.append([pct, other, *np.quantile(diff, [0.025, 0.975])])
pd.DataFrame(ci, columns=["percent", "other", "low", "high"]).to_csv(
    root / "paired-f1-intervals.csv", index=False
)
