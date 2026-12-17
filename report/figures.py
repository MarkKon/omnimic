"""Figures of the 3.8 report. uv run --no-project --with matplotlib,pillow python report/figures.py"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
frames, data = here.parent / "film/assets/replay", here.parent / "challenges/3.8/results"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})

replay = json.loads((frames / "replay.json").read_text())
step, names = replay["frames_per_round"], ("Start", "3 images", "6 images", "9 images")
fig = plt.figure(figsize=(5.5, 1.75))
for i, frame in enumerate(replay["frames"][::step]):
    for j, kind in enumerate(("ronch", "stem")):
        ax = fig.add_axes([0.045 + i * 0.133, 0.415 - j * 0.415, 0.129, 0.405])
        ax.imshow(plt.imread(frames / f"{kind}-{i * step:03d}.jpg"), cmap="gray")
        ax.set(xticks=[], yticks=[])
        ax.axis("off")
        if j == 0:
            ax.set_title(f"{names[i]}\n" + rf"$E={frame['phase_error']:.1f}$", fontsize=7.5, pad=1.5, linespacing=1.0)
for y, t in ((0.62, "Ronchigram"), (0.2, "Graphene")):
    fig.text(0.018, y, t, rotation=90, va="center", ha="center", fontsize=7.5)
fig.text(0.0, 0.94, "(a)", fontsize=8, weight="bold")
fig.text(0.6, 0.94, "(b)", fontsize=8, weight="bold")

ax = fig.add_axes([0.685, 0.215, 0.31, 0.7])
runs = [r for r in json.loads((data / "study-101.json").read_text()) if r["condition"] == "standard" and r["method"] == "combine, stop"]
assert len(runs) == 50
for r in sorted(runs, key=lambda r: r["seed"] == 101):
    e = [r["start"]["phase_error"]] + [s["phase_error"] for s in r["states"]]
    main = r["seed"] == 101
    ax.plot(range(0, 3 * len(e), 3), e, color="C0" if main else "0.65", lw=1.4 if main else 0.5, zorder=3 if main else 1)
ax.axhline(1, color="k", lw=0.7, ls="--")
ax.text(0.1, 0.8, "full points", fontsize=7, va="top")
ax.set(yscale="log", xlabel="images used", ylabel=r"phase error $E$", xticks=range(0, max(len(r["states"]) for r in runs) * 3 + 1, 3))
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(width=0.6, length=2.5)
(here / "figures").mkdir(exist_ok=True)
fig.savefig(here / "figures/alignment.pdf", dpi=300)
