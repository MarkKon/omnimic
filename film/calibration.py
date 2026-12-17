"""Numbers for scene 4, seed 101, from the recorded log: arithmetic only, no model, no simulator. Writes assets/calibration.json.

The log keeps each reading after the known offset was subtracted; the offset itself is found again from readings38.json.
Run python film/calibration.py from the repository root.
"""
import json
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "challenges/3.8"))
from submission import Table, phase, ranking

here = Path(__file__).resolve().parent
run = next(r for r in json.loads((here / "../challenges/3.8/results/study-101.json").read_text())
           if (r["seed"], r["condition"], r["method"]) == (101, "standard", "combine, stop"))
replay = json.loads((here / "assets/replay/replay.json").read_text())
table, offset = Table(), []
for step, again in zip(run["log"], replay["rounds"], strict=True):
    assert np.allclose(step["reading"], again["reading"]), "the recorded film is another run"
    y = raw = np.array(step["reading"])
    for _ in range(200):
        raw = y + table(raw)[0]
    assert np.allclose(raw - table(raw)[0], y)
    offset.append((raw - y).tolist())
first = np.array(run["log"][0]["reading"])
assert np.allclose(list(ranking(first).values()), list(run["log"][0]["phase_by_term"].values()))
out = {"reading": first.tolist(), "terms": list(ranking(first).values()), "offset": offset, "one": float(phase(first)), "true": float(phase(replay["frames"][0]["true"]))}
(here / "assets/calibration.json").write_text(json.dumps(out, indent=1))
print("offset in defocus per look", [round(o[0], 3) for o in offset], "| one error: from the reading", out["one"], "true", out["true"])
