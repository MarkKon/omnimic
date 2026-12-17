# Challenge 1.20: atomic distances in In₂Se₃

**Question.** Where are the atomic columns in a STEM image of In₂Se₃, and how far apart are they in plane, out of plane and across the van der Waals gap? How does this compare with Atomap?

**Method.** OmniMic gets the image, its pixel size and the question `centre + atom_column`. Its flow head draws one round spot per column. A parabola through each peak gives the position to a fraction of a pixel. We average the maps over eight rotations and mirror images. The same weights answer all our other questions.

**Result.** 100 simulated test images, each cut into four crops, none used in training. Values in pm.

| | OmniMic | OmniMic, single pass | Atomap 0.4.2 |
|---|---:|---:|---:|
| Position error, mean ± SD | **1.53 ± 1.04** | 1.69 ± 1.11 | 6.36 ± 4.86 |
| In plane distance, bias ± SD | **−0.03 ± 1.07** | −0.02 ± 1.33 | +0.08 ± 6.58 |
| Out of plane distance, bias ± SD | **0.00 ± 0.86** | 0.00 ± 1.15 | +0.06 ± 7.82 |
| Van der Waals gap distance, bias ± SD | **−0.06 ± 1.10** | −0.07 ± 1.39 | +4.09 ± 7.60 |
| Columns found, F1 | **1.000** | 1.000 | 0.910 |
| Position error, 50 pm per missed or extra column | **1.53** | 1.69 | 13.54 |

Sources: [OmniMic](results/spacing.json) (`turns` is the average over eight orientations), [Atomap](results/native.json), [Atomap settings](results/atomap.json).

**Read this with care**

- Only simulated images. The model was trained on 800 images of the same simulation. No real image was tested.
- Position and distance errors count found columns only (within 50 pm of a true one). Atomap misses some, so the pairs differ slightly. Columns within 4 pixels of a crop edge are not scored.
- Atomap: best of 12 settings on 64 validation crops, positions refined by centre of mass. A different tuning or a 2D Gaussian fit might do better.
- The crop with the largest single-pass error has 4.4 pm with eight orientations (`results/example.json`).
- Small atom shifts make In₂Se₃ ferroelectric, which is why picometres matter. We did not measure polarisation, and the six test images we could check are not polar ([middle Se layer](results/middle_layer.json)).

**Reproduce** from the repository root:

```sh
uv run --no-sync python challenges/1.20/measure.py            # two test crops: model, positions, distances
uv run --no-sync python challenges/1.20/film/build.py         # film, built from film/index.html
uv run --no-project --with matplotlib,pillow python challenges/1.20/report/figures.py   # figures; report/main.tex is the text
```

`measure.py` uses the middle-ranked and the worst test crop ([tiles.npz](results/tiles.npz)), which agree with the saved test run to 0.3 pm. The full table needs the challenge's 1,000 images. `src/omnimic/tasks/spacing.py` prepares and scores them.

[Film](film/index.html) · [report](report/report.pdf)
