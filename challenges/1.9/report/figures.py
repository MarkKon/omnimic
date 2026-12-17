"""Figures of the 1.9 report. uv run --no-project --with matplotlib,pillow python challenges/1.9/report/figures.py"""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
pics, res = here.parent / "film/assets", here.parent / "results"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
told = {r["case"]: r for r in csv.DictReader((res / "predictions.csv").open())}
cases = (("ctf-047", "Close to focus"), ("ctf-055", "Far from focus"), ("ctf-056", "Astigmatic"), ("ctf-005", "Astigmatic, low dose"))

fig = plt.figure(figsize=(5.0, 2.32))
for i, (case, name) in enumerate(cases):
    for j, kind in enumerate(("image", "spectrum")):
        ax = fig.add_axes([0.035 + i * 0.2425, 0.445 - j * 0.445, 0.2375, 0.44])
        ax.imshow(plt.imread(pics / f"{case}-{kind}.png"), cmap="gray")
        if j:
            rings = plt.imread(pics / f"{case}-rings.png").copy()
            rings[:, : rings.shape[1] // 2, 3] = 0  # right half only, so the data stay visible
            ax.imshow(rings)
        ax.axis("off")
        if j == 0:
            r = told[case]
            z, a = (float(next(v for k, v in r.items() if w in k and "deg" not in k)) for w in ("defocus", "astig"))
            ax.set_title(f"{name}\n" + rf"${z:.1f}$ nm, ${a:.1f}$ nm", fontsize=7.5, pad=2, linespacing=1.05)
for y, t in ((0.65, "Image"), (0.215, "Spectrum")):
    fig.text(0.014, y, t, rotation=90, va="center", ha="center")
(here / "figures").mkdir(exist_ok=True)
fig.savefig(here / "figures/rings.pdf", dpi=300)

val = list(csv.DictReader((res / "ctf-validation.csv").open()))
assert len(val) == json.loads((res / "ctf.json").read_text())["all"]["n"] == 1000
fig, ax = plt.subplots(figsize=(2.6, 1.2))
ax.axvspan(0, 3, color="0.88", lw=0)
ax.plot([float(r["true_astigmatism_nm"]) for r in val], [float(r["score"]) for r in val], ".", ms=2, mew=0, alpha=0.6)
ax.text(4, 71, "shaded: below 3 nm,\nmean 94.1", fontsize=7)
ax.set(xlabel=r"true astigmatism $A_1$ (nm)", ylabel="score", xlim=(0, None), ylim=(66, 101))
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(here / "figures/scores.pdf", bbox_inches="tight", pad_inches=0.01)
