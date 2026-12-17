"""Table of study38 results: python summary38.py study-*.json"""

import json
import sys
from pathlib import Path

import numpy as np

rows = [r for f in sys.argv[1:] for r in json.loads(Path(f).read_text())]
print(
    f"{'condition':12} {'method':22} {'n':>3} {'score':>6} {'worst':>5} {'phase':>6} {'<=1':>4} {'flat':>5} {'images':>6}"
)
for c in dict.fromkeys(r["condition"] for r in rows):
    for m in dict.fromkeys(r["method"] for r in rows):
        s = [r for r in rows if r["condition"] == c and r["method"] == m]
        if s:

            def v(k, rows=s):
                return np.array([r[k] for r in rows], float)

            print(
                f"{c:12} {m:22} {len(s):3} {v('score').mean():6.1f} {v('score').min():5.0f} {v('phase_error').mean():6.2f} "
                f"{(v('phase_error') <= 1).sum():4} {v('flat_mrad').mean():5.1f} {v('images').mean():6.1f}"
            )
