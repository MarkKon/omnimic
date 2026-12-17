"""Answer the 92 public cases of challenge 1.9 and write them in the format of the official scorer.

    python challenges/1.9/run.py <folder with cases.csv> --out predictions.csv

The folder is the test set of the challenge. A laptop CPU is enough. --compare checks against another file of answers.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

from omnimic import weights
from omnimic.contracts import cartesian_to_polar, encode_diffraction, encode_uint8_robust
from omnimic.data import CTF_CENTER, CTF_SCALE, Data, no_noise_is_nan
from omnimic.evaluate import predict
from omnimic.model import OmniMic

LATTICE = {"au": 4.078, "si": 5.431, "sto": 3.905}  # angstrom, the constants of TEM-view. A lookup, not a measurement.


@torch.no_grad()
def answer(root):
    """One row per case, in the order of cases.csv."""
    model, data = OmniMic.from_run(weights.path())[0].eval(), Data(root, [], torch.device("cpu"))
    cases, out = list(csv.DictReader((root / "cases.csv").open())), {}
    for part in ("ctf", "diffraction"):
        rows = [r for r in cases if r["part"] == part]
        dose = no_noise_is_nan(np.array([0.0 if r["counts_per_px"] == "noise-free" else float(r["counts_per_px"]) for r in rows]))
        files, every = [np.load(root / r["file"]) for r in rows], np.arange(len(rows))
        if part == "ctf":
            pixel = np.array([float(r["pixel_A"]) / 10 for r in rows])
            data._put("ctf", "val", np.stack([encode_uint8_robust(f["image"])[0] for f in files]),
                      meta={"modality": "TEM", "pixel_nm": pixel, "kV": 200, "dose": dose})
            # `turns` averages the answers for the 8 rotations and mirror images of the input
            numbers = predict(model, data, "ctf", every, batch=10, turns=True)["numbers"] * CTF_SCALE + CTF_CENTER
            for r, (defocus, a, b) in zip(rows, numbers):
                out[r["case"]] = [defocus, *cartesian_to_polar(a, b, 2), "", ""]
        else:
            data._put("diff", "val", np.stack([encode_diffraction(f["pattern"]) for f in files]),
                      known={"camera_mm": np.array([float(r["camera_length_mm"]) for r in rows])},
                      meta={"modality": "TEM", "kV": None, "dose": dose})
            for r, k in zip(rows, predict(model, data, "diff", every, batch=10)["logits"][:, 0, :3].argmax(1)):
                name = list(LATTICE)[k]
                out[r["case"]] = ["", "", "", name, LATTICE[name]]
    return [[r["case"], *out[r["case"]]] for r in cases]


def compare(rows, file):
    old = {r["case"]: list(r.values())[1:] for r in csv.DictReader(file.open())}
    assert old.keys() == {r[0] for r in rows}, "different cases"
    pairs = [([float(v) for v in r[1:4]], [float(v) for v in old[r[0]][:3]]) for r in rows if r[1] != ""]
    xy = [[(d, a * math.cos(math.radians(2 * t)), a * math.sin(math.radians(2 * t))) for d, a, t in p] for p in pairs]
    print(f"defocus differs by at most {max(abs(p[0] - q[0]) for p, q in xy):.3f} nm,",
          f"astigmatism by {max(math.hypot(p[1] - q[1], p[2] - q[2]) for p, q in xy):.3f} nm,",
          f"crystal in {sum(r[4] != old[r[0]][3] for r in rows)} cases")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", type=Path)
    p.add_argument("--out", type=Path, default="predictions.csv")
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    rows = answer(a.cases)
    with a.out.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"])
        w.writerows(rows)
    print(f"{len(rows)} cases -> {a.out}")
    if a.compare:
        compare(rows, a.compare)


if __name__ == "__main__":
    main()
