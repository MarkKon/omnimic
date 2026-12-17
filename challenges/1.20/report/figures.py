"""Figures of the 1.20 report. uv run --no-project --with matplotlib,pillow python challenges/1.20/report/figures.py"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
res = here.parent / "results"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
tiles, examples = np.load(res / "tiles.npz"), json.loads((res / "example.json").read_text())

fig = plt.figure(figsize=(5.5, 1.5))
titles = ("(a) Input", "(b) Map from the model", "(c) Columns, typical crop", "(d) Columns, worst crop")
for i, (pic, dots) in enumerate(((tiles["x"][0, 0], None), (tiles["pred"][0], None), (tiles["x"][0, 0], examples[0]), (tiles["x"][1, 0], examples[1]))):
    ax = fig.add_axes([i * 0.2525, 0, 0.2425, 0.89])
    ax.imshow(pic, cmap="gray", vmin=0 if i == 1 else None, extent=(-0.5, 127.5, 127.5, -0.5))
    if dots:
        ax.plot(*np.array(dots["all_columns_xy"]).T, "o", mfc="none", mec="#ff7f0e", mew=0.9, ms=4.5)
    ax.set(xlim=(-0.5, 127.5), ylim=(127.5, -0.5))
    ax.axis("off")
    ax.set_title(titles[i], fontsize=8, pad=2)
(here / "figures").mkdir(exist_ok=True)
fig.savefig(here / "figures/columns.pdf", dpi=300)
