"""Rebuild gallery tiles from external study inputs.

python film/tiles.py DATA RAW_NPZ WAFER_NPZ RESTORATION_PNG
The original validation crops and restoration montage are not distributed."""

import csv
import json
from omnimic import weights
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

from omnimic.contracts import encode_uint8_robust
from omnimic.data import Data, TASKS
from omnimic.evaluate import predict
from omnimic.model import OmniMic
from omnimic.real_images import CLASSES
from omnimic.tasks import instrument, lattice, membrane, spacing

here = Path(__file__).resolve().parent
out = here / "assets/all"
out.mkdir(exist_ok=True)
root, examples, wafer, montage = map(Path, sys.argv[1:])
results = here.parent / "results"
raw = np.load(examples)
torch.set_num_threads(2)
torch.manual_seed(0)
model = OmniMic.from_run(weights.path())[0].eval()
data = Data(".", [], torch.device("cpu"))


def save(name, x):
    Image.fromarray(x.astype("uint8")).save(out / (name + ".png"))


answers = {}
# Validation crop 142, the middle-ranked example used in presentation figure 03.
chips = np.load(wafer)
chip = int(np.flatnonzero(chips["index"] == 142)[0])
for key in [
    "lattice_12",
    "lattice_60",
    "wafer_142",
    "sem_kind_3",
    "membrane_10",
    "spacing_7",
]:
    task = key.rsplit("_", 1)[0]
    x = chips["x"][chip] if task == "wafer" else raw[key + "_x"]
    spec = TASKS[task]
    meta = spec["meta"].copy()
    if spec["known"]:
        known = (
            (raw[key + "_pixel_pm"] - 10) / 3
            if task == "spacing"
            else raw[key + "_known"]
        )
        meta["pixel_nm"] = meta["pixel_nm"]({"known": np.asarray(known).reshape(1, 1)})
    data._put(task, "val", x[None], meta=meta)
    if spec["maps"]:
        # Only the shape is used at inference. The targets stay separate.
        data.map[task + "/val"] = torch.zeros(1, len(spec["maps"]), *x.shape[1:])
    p = predict(model, data, task, [0])
    if task == "lattice":
        a, b, g = p["numbers"][0] * lattice.STD + lattice.MEAN
        print(key, a, b, g, "label", raw[key + "_abg"])
        if key == "lattice_12":
            answers["sides"] = [a, b, g]
            save("lattice", x[0])
    if task in ("sem_kind", "wafer"):
        i = int(p["logits"][0, 0, : next(iter(spec["classes"].values()))].argmax())
        answers[task] = CLASSES[i] if task == "sem_kind" else i
        print(task, answers[task])
        if task == "sem_kind":
            save("sem", x[0])
    if spec["maps"]:
        mean, std = next(iter(spec["maps"].values()))
        m = p["map"][0, 0] * std + mean
        if task == "spacing":
            pts = spacing.peaks(m)
            truth = raw[key + "_pts"]
            print(
                "extra, missed",
                spacing.match(
                    pts,
                    truth[np.isfinite(truth[:, 0])],
                    spacing.LIMIT / raw[key + "_pixel_pm"],
                )[:2],
            )
            answers["atoms"] = pts[:, ::-1].round(3).tolist()
            save("spacing", x[0])
        else:
            mask = m > 0.5
            if task == "wafer":
                truth = chips["truth"][chip, 0] > 0
                print("chip IoU", (mask & truth).sum() / (mask | truth).sum())
            if task == "membrane":
                print(
                    membrane.score(
                        {"map": m[None, None]}, {"map": raw[key + "_map"][None]}
                    )[0]
                )
            rgb = np.repeat(x[0, ..., None], 3, axis=-1)
            rgb[mask] = 0.72 * rgb[mask] + 0.28 * np.array([100, 255, 203])
            rgb[binary_dilation(mask) ^ binary_erosion(mask)] = [100, 255, 203]
            save(task, rgb)

with (results / "optics/predictions.csv").open() as f:
    ctf = next(r for r in csv.DictReader(f) if r["case"] == "ctf-000")
answers["ctf"] = [float(ctf[k]) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")]
save(
    "tem", encode_uint8_robust(np.load(root / "t1_9_test/ctf/ctf-000.npz")["image"])[0]
)
m = root / "t3_7_mystery_A"
tem = np.load(m / "tem_focal_series.npz")
keep = [
    int(np.flatnonzero(tem["defocus_nm_nominal"] == v)[0]) for v in instrument.DEFOCUS
]
views = instrument._pack(
    list(tem["images"][keep]),
    np.load(m / "diffraction_au.npz")["pattern"],
    np.load(m / "stem_haadf_sto.npz")["image"],
)
data._put("instrument", "val", views[None], meta=instrument.SPEC["meta"])
profile = instrument.export_profile(
    {"y": predict(model, data, "instrument", [0])["numbers"]}
)
print(profile)
answers["mag"] = profile["magCal"]
save("instrument", views[-1])

afm = np.load(root / "afm_height.npz")
key = "afm_height_0000__"
x, missing = afm[key + "masked"], afm[key + "mask"].astype(bool)
assert np.array_equal(np.isnan(x), missing)
obs = torch.from_numpy(~missing)[None, None].float()
data._put(
    "fill", "val", np.nan_to_num(x)[None], meta={"modality": "SPM", "pixel_nm": None}
)
batch = data.get("fill", "val", [0], obs)
with torch.inference_mode():
    y = model(batch)["fill"][0, 0].numpy()
measured = batch["x"][0, 0].numpy()
lo, hi = np.percentile(measured[~missing], [0.5, 99.5])
gray = lambda v: np.clip((v - lo) * 255 / (hi - lo), 0, 255)
save("afm", np.where(missing, 0, gray(measured)))
save("filled", gray(np.where(missing, y, measured)))
demo = Image.open(
    montage
).convert("L")
before, after, truth = [
    np.asarray(demo.crop((i, 30, i + 420, 450))) for i in [0, 428, 1284]
]
print(
    "display correlation with truth",
    *[np.corrcoef(v.ravel(), truth.ravel())[0, 1] for v in (before, after)],
)
save("noisy", before)
save("restored", after)
(out / "answers.json").write_text(json.dumps(answers, indent=2) + "\n")
