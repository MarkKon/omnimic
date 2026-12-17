# Challenge 1.9 · TEM image and diffraction analysis

**Question.** How far was the lens out of focus, how strong is its astigmatism, and which crystal made this diffraction pattern?
The classical way fits dark rings in the spectrum of the image. We show the image to OmniMic and ask.

**Method.** The TEM image, its pixel size, voltage and dose go in with the questions. The token head answers with defocus and
astigmatism, averaged over 8 rotations and mirror images. With a diffraction pattern and its camera length, the same weights
choose between gold, silicon and SrTiO₃. The lattice constant is then **looked up** for that crystal, not measured.

## Results

Simulated validation data of our own, 1,000 images and 1,000 patterns, scored with the challenge's formula.

| | OmniMic | Classical ring fit |
|---|---:|---:|
| Focus and astigmatism, all images | **98.7** | 96.8 |
| At 50 counts per pixel | **98.5** | 96.5 |
| Astigmatism below 3 nm (58 images) | 94.1 | not recorded |
| Mean focus error | 0.17 nm | 0.20 nm |
| Crystal named correctly | 1,000 of 1,000 | not tested |

The ring fit is our own. Its constant focus error of 1.7 nm, measured on training images, is removed. Without that it scores 85.6. Only its [scores](results/grid-fit.json) are in this repository, not its code.

[All 92 public cases are answered](results/predictions.csv) in the format of the official scorer. They are **not officially scored**.

## Limits

- Everything is simulated: gold at 200 kV, one pixel size, one spherical aberration.
- Trained and tested on negative defocus only. A [separate ring fit of both signs](results/sign-check.csv) found **no positive case** among the 60 public images.
- Weak astigmatism is the weak spot, because almost round rings hide their direction.
- Only three crystals are possible, and their simulated patterns are very similar from case to case.

## Reproduce

Download the test set of the challenge (`cases.csv`, `ctf/`, `diffraction/`), then from the repository root:

```bash
python challenges/1.9/run.py <test set> --out predictions.csv --compare challenges/1.9/results/predictions.csv
python challenges/1.9/sign_check.py <test set>   # about 5 minutes, overwrites results/sign-check.csv
```

The first command takes under half a minute on a laptop CPU. Our CPU run differed from the stored GPU answers by at most 0.10 nm in
defocus and 0.05 nm in astigmatism, with the same crystal in every case. The 1,000 validation images are not in the repository,
but [every answer and true value](results/ctf-validation.csv) is.

Files: [validation scores](results/ctf.json) · [ring fit](results/grid-fit.json) · [diffraction](results/diff.json) ·
[report](report/report.pdf) · [film](film/index.html) (`film/build.py` takes the shared scenes from the [3.8 film](../../film))
