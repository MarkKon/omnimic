"""One challenge 1.9 test pattern, one answer: python film/diffraction.py diff-031

Same input and settings as scripts/evaluation/optics.py, which made predictions.csv. Writes assets/tasks/diffraction.{json,png}.
"""
import csv
import json
from omnimic import weights
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from omnimic.contracts import encode_diffraction
from omnimic.data import Data, no_noise_is_nan
from omnimic.evaluate import predict
from omnimic.model import OmniMic

here = Path(__file__).resolve().parent
root, case = here.parent, sys.argv[1]
row = next(r for r in csv.DictReader((root / "data/t1_9_test/cases.csv").open()) if r["case"] == case)
told = next(r for r in csv.DictReader((root / "results/optics/predictions.csv").open()) if r["case"] == case)
x = encode_diffraction(np.load(root / "data/t1_9_test" / row["file"])["pattern"])
dose = np.array([0.0 if row["counts_per_px"] == "noise-free" else float(row["counts_per_px"])])
data = Data(".", [], torch.device("cpu"))
data._put("diff", "val", x[None], known={"camera_mm": np.array([float(row["camera_length_mm"])])}, meta={"modality": "TEM", "kV": None, "dose": no_noise_is_nan(dose)})
model = OmniMic.from_run(weights.path())[0].eval()
p = predict(model, data, "diff", [0])
prob = torch.softmax(torch.as_tensor(p["logits"][0, 0, :3]).double(), 0).tolist()
names = ["au", "si", "sto"]
assert names[int(np.argmax(prob))] == told["specimen"], "differs from predictions.csv"
out = {"case": case, "camera_mm": float(row["camera_length_mm"]), "counts_per_px": row["counts_per_px"], "prob": dict(zip(names, prob)),
       "camera_length_correction": float(p["numbers"][0, 0] * 0.05 + 1), "predictions_csv": told["specimen"]}
(here / "assets/tasks/diffraction.json").write_text(json.dumps(out, indent=1))
Image.fromarray(x).save(here / "assets/tasks/diffraction.png")
print(out, "file says", list(np.load(root / "data/t1_9_test" / row["file"]).files))
