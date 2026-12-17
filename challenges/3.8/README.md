# Challenge 3.8 · Autonomous microscope alignment

Given a misaligned 200 kV simulator, set the TEM focus and astigmatism and
flatten the STEM probe to 30 mrad. The controller sees measurements and public
controls only. TEM allows 60 acquisitions or analyses in 120 seconds, STEM
150 in 300 seconds. Both use the same OmniMic checkpoint.

## Run both tasks

From the repository root with Python 3.12+, Node.js 20+ and Git installed:

```sh
python -m pip install -e .
omnimic download
python challenges/3.8/run.py --seeds 151-155 --out ours.json
python challenges/3.8/run.py --baseline --seeds 151-155 --out baseline.json
```

Use `--seeds 151-200` for the whole table. The wrapper fetches missing files
before scoring. **Run `omnimic download` first when invoking the official
scorer directly**, so downloads stay outside timed episodes. No environment
variables are needed. Absolute paths also work from another directory.

```sh
python vendor/scorers/align_3_8/evaluate.py challenges/3.8/submission.py --seeds 151-155
```

## How it works

1. **Read.** Take three Ronchigrams at focus offsets 0, +30 and −30 nm.
   OmniMic estimates ten lens errors from the three images together.
2. **Calibrate.** Subtract the measured bias for this range of phase error.
3. **Combine.** A Kalman filter weights each reading by its precision.
   When a reading strongly contradicts previous ones, reduce their weight.
4. **Correct.** Move all ten controls and allow for 3% uncertainty in each move.
5. **Stop.** Estimate the largest remaining phase error inside 30 mrad.
   Stop below 0.8 units of π/4 or after six rounds.

For TEM, the public two-point fit finds the sign of defocus. We move to
−80 nm, on the side the model knows. OmniMic then corrects focus and
astigmatism twice, ending at the requested focus.

## Results and limits

One run of the official program on **our seeds 151–200**, 50 simulated starts
per task. The organisers use secret seeds. The program averages the rounded
task means.

| Controller | TEM | STEM | Overall |
| --- | ---: | ---: | ---: |
| [OmniMic](results/official-151-200.json) | 97.5 | 100 | **98.8** |
| [Public baseline](results/official-151-200-baseline.json) | 93.8 | 0 | 46.9 |

The baseline leaves the STEM probe untouched. OmniMic reached phase error
at most π/4 on all 50 STEM starts, using 9.7 images on average and at most 12.

We measured bias and spread on seeds 1–50, froze the method, then tested it
on [101–150](results/final-seeds101-150.txt) before running the official
program. In that separate STEM test 49/50 reached π/4 and all 50 scored 100
after rounding. The simulator uses the same noiseless carbon film as training.
On [16 development starts](results/development-seeds1-16.txt) the score fell
to about **9** on a different film and **0** with shot noise at 30 electrons
per pixel. We have not tested a real microscope.

## Files

- [submission.py](submission.py) exports `align(tem, task)` and reads the frozen
  [calibration table](readings38.json) beside it.
- [study/](study/) contains offline calibration and ablation scripts. Only
  calibration uses revealed lens errors. The submitted controller never does.
- [results/](results/) includes the original freeze hashes, per-episode scores,
  single readings on other films and a compact copy of the study retaining
  all phase trajectories and the full correction log for the seed 101 example.
- [Two-page report](../../report/report.pdf) · [Offline film](../../film/index.html)
