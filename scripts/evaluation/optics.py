"""1.9 public inputs have no public truth. Score only the last, held-out simulation shards."""

import csv

import numpy as np
from common import OUT, D, dataset, device, load, save

from omnimic.contracts import cartesian_to_polar, encode_diffraction, encode_uint8_robust
from omnimic.data import CTF_CENTER, CTF_SCALE, Data, ctf_targets, no_noise_is_nan, tem_meta
from omnimic.evaluate import ctf_scores, predict
from omnimic.tasks.instrument import export_profile

m = load()
data = Data(D, [], device)
z = np.load(D / "shards/tem_ctf_0047.npz")
lab = z["labels"][::2]
assert np.all(lab[:, 5] == 0)
y = ctf_targets(*lab[:, :3].T)
data._put("ctf", "val", z["images"][::2], y, meta=tem_meta(lab))
r = predict(m, data, "ctf", np.arange(len(y)), turns=True)
score = ctf_scores(r["numbers"], y)
v = r["numbers"] * CTF_SCALE + CTF_CENTER
df, amp, angle = lab[:, :3].T
predamp = np.hypot(v[:, 1], v[:, 2])
predang = np.degrees(np.arctan2(v[:, 2], v[:, 1])) / 2 % 180
records = {}
for k, s in {
    "all": df < 1e6,
    **{f"dose_{int(a)}": lab[:, 3] == a for a in np.unique(lab[:, 3])},
    "near_focus_abs_df_lt40": abs(df) < 40,
    "large_astig_ge30": amp >= 30,
    "weak_astig_lt3": amp < 3,
}.items():
    strong = s & (amp > 5)
    records[k] = {
        "n": int(s.sum()),
        "score": score[s].mean(),
        "defocus_mae_nm": abs(v[s, 0] - df[s]).mean(),
        "astig_mae_nm": abs(predamp[s] - amp[s]).mean(),
        "axis_mae_deg_amp_gt5": abs((predang[strong] - angle[strong] + 90) % 180 - 90).mean()
        if strong.any()
        else None,
    }
ix = np.argsort(score)[[0, 1, 2, len(score) // 2, -1]]
np.savez_compressed(OUT / "ctf.npz", lab=lab, pred=v, score=score, x=z["images"][::2][ix], ix=ix)
print(records)
save("ctf.json", records)


def diffraction(x, cam, dose):
    data._put(
        "diff",
        "val",
        x,
        known={"camera_mm": cam},
        meta={"modality": "TEM", "kV": None, "dose": no_noise_is_nan(dose)},
    )
    p = predict(m, data, "diff", np.arange(len(x)))
    return p["logits"][:, 0, :3].argmax(1), p["numbers"][:, 0] * 0.05 + 1


z = np.load(D / "shards/tem_diff_0009.npz")
spec, cam, dose, cal = z["labels"].T
labels, est = diffraction(np.stack([encode_uint8_robust(x)[0] for x in z["patterns"]]), cam, dose)
save(
    "diff.json",
    {"n": len(spec), "accuracy": (labels == spec).mean(), "calibration_mae": abs(est - cal).mean()},
)
root = D / "t1_9_test"
cases = list(csv.DictReader((root / "cases.csv").open()))
answers = []
for part in ["ctf", "diffraction"]:
    rows = [r for r in cases if r["part"] == part]
    dose = np.array(
        [0 if r["counts_per_px"] == "noise-free" else float(r["counts_per_px"]) for r in rows]
    )
    arrays = [np.load(root / r["file"]) for r in rows]
    if part == "ctf":
        x = np.stack([encode_uint8_robust(a["image"])[0] for a in arrays])
        data._put(
            "ctf",
            "public",
            x,
            meta={
                "modality": "TEM",
                "pixel_nm": np.array([float(r["pixel_A"]) / 10 for r in rows]),
                "kV": 200,
                "dose": no_noise_is_nan(dose),
            },
        )
        v = (
            predict(m, data, "ctf", np.arange(len(rows)), split="public", turns=True)["numbers"]
            * CTF_SCALE
            + CTF_CENTER
        )
        answers += [
            [r["case"], df, *cartesian_to_polar(a, b, 2), "", ""] for r, (df, a, b) in zip(rows, v)
        ]
    else:
        labels, _ = diffraction(
            np.stack([encode_diffraction(a["pattern"]) for a in arrays]),
            np.array([float(r["camera_length_mm"]) for r in rows]),
            dose,
        )
        # TEM-view fixes lattice constants by specimen. This is a lookup.
        answers += [
            [r["case"], "", "", "", ("au", "si", "sto")[i], (4.078, 5.431, 3.905)[i]]
            for r, i in zip(rows, labels)
        ]
assert len(answers) == len({a[0] for a in answers}) == 92
with (OUT / "predictions.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"])
    w.writerows(answers)
data = dataset("instrument", "test")
save(
    "instrument-prediction.json",
    export_profile({"y": predict(m, data, "instrument", [0], split="test")["numbers"]}),
)
