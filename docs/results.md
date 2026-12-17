# What OmniMic measured

One 27.5M-parameter checkpoint trained from scratch on 13 tasks. Unless indicated otherwise, these are single-run results using its exponential moving average (EMA). The sparse and steel comparisons use separately adapted copies. All seeds are ours. No experiment controlled physical hardware.

## 3.8 · Align a simulated microscope

The [official evaluator](../challenges/3.8/) gave **98.8/100** on seeds 151–200, 50 episodes per task. The [public controller](../challenges/3.8/results/official-151-200-baseline.json) scored 46.9. These are [local results](../challenges/3.8/results/official-151-200.json) on fresh seeds, separate from the organisers’ secret evaluation.

| Task | OmniMic controller | Public controller | Procedure |
|---|---:|---:|---|
| STEM probe correction | 100 | 0 | Three Ronchigrams per round. Combine calibrated model estimates and stop when corrections are small. Mean 9.7 acquisitions, maximum 12 of 150. The baseline skips this task. |
| TEM focus and astigmatism | 97.5 | 93.8 | TEM-view’s two-point fit resolves the focus sign first. OmniMic refines focus and astigmatism twice. |

An [earlier fixed controller](../results/fixed-controller-51-100.csv) scored 97.2 on seeds 51–100. All 100 episodes succeeded. STEM scored 97.0 with six images (worst 82), TEM 97.5. The public baseline scored 46.9, with 93.7 on TEM.

After calibration on seeds 1–50, the [separate STEM test](../challenges/3.8/results/final-seeds101-150.txt) on seeds 101–150 scored 100 with 9.8 images on average. The probe was flat to 30 mrad in 49/50 cases, up from 12/50. With about 10% actuator error, the calibrated controller scored 99.9 versus 60.3 for two fixed rounds.

**Failure under distribution shift.** Training and standard evaluation use the same noise-free carbon film. The controller scored **9** on a different film and **0** with realistic shot noise (30 electrons/pixel). [Measurements on 24 more films](../challenges/3.8/results/films.json) show film-dependent offsets in individual readings. Those measurements did not run complete alignments.

## 1.9 · Read optical settings and diffraction

On 1,000 simulated gold validation images at 200 kV, averaging eight orientations gave [98.72/100](../results/optics/ctf.json) versus [96.75](../results/optics/grid-fit.json) for a classical 2D CTF grid fit after correcting a defocus bias measured on training data (85.60 before correction). Mean absolute defocus error was 0.17 nm. At 50 counts/pixel the score was 98.50. Below 3 nm astigmatism it fell to 94.14. Both training and validation covered negative defocus only.

![Validation scores against astigmatism](../results/figures/optics.png)

[Diffraction](../results/optics/diff.json) classified all 1,000 internal validation patterns correctly. Only gold, silicon and SrTiO₃ were possible. The lattice constant was looked up by material. [All 92 public predictions](../results/optics/predictions.csv) remain unscored.

## 1.27 · Fill missing measurements

On 24 real validation images with simulated missing strips and a square hole, [normalised RMSE](../results/benchmarks/core-validation.json) was **0.102** versus 0.127 for blur interpolation. We measure error only on missing pixels and divide by the image range. The 122 challenge images remain unscored. We did not validate per-pixel uncertainty.

## 1.25 · Detect defects in real WSe₂

**Fully observed images.** The frozen model [found 1,509 of 1,513 sites](../results/defects/full.json) with 155 additional detections on ten 1,024 × 1,024 test images. F1 was **0.950** with eight orientations, 0.940 with one and 0.952 for a second training seed with eight. A matched filter fitted on 85 labelled images averaged 0.891 across three fits. The core model learned from simulated crystal defects and labelled SEM wafer defects. No WSe₂ labels were used to train it. The loader gave [46 WSe₂ entries](../results/defects/exclusions.json) zero sampling weight.

**Frozen model on sparse validation tiles.** On 768 fixed tiles from 12 images, [fill then detect](../results/defects/transfer.json) gave 0.886 F1 at 50% random pixels and 0.488 at 20%. Sampling half the rows instead gave 0.761.

**Five-image adaptation.** All following sparse tests use five labelled WSe₂ training images per selection, averaged over three selections. We simulated missing measurements on existing images. Each method saw the same masks within a comparison. We matched peaks one-to-one within five pixels and ignored a four-pixel border.

![Defect F1 across sampling rates for direct detection and two reconstruction methods](../results/figures/sparse.png)

On [140 random 128 × 128 test crops per rate](../results/defects/sparse.csv), direct detection at 20% scored 0.706 versus 0.578 after learned filling and 0.532 after Gaussian interpolation. The [paired 95% bootstrap interval](../results/defects/paired-f1-intervals.csv) for the gain over learned filling was 0.091–0.162, resampling source images with training selections fixed. Direct detection improved recall but lost precision. At 5% it failed (0.078 versus 0.118 after learned filling). At 75% the difference was inconclusive. The direct scratch control reached 0.711 at 20%, so pretraining cannot explain the advantage over reconstructing first.

**Choosing the next pixels.** On different, non-overlapping tiles we drew eight fills and ranked regions by local disagreement between their defect maps. Half the extra pixels were uniform random draws. The rest went to high-disagreement regions. The final direct detector and pixel budget were identical across methods.

| Measured fraction | Random top-up F1 | Guided top-up F1 | Paired wins |
|---|---:|---:|---:|
| 10% → 20% | 0.68 | 0.75 | 9/9 |
| 20% → 35% | 0.87 | 0.89 | 8/9 |

The [adaptive test](../results/defects/adaptive.csv) combines three mask repeats with each training selection. These pairs share images. The 0.75 and 0.706 scores come from different crops and cannot be compared directly. [Averaging fills](../results/defects/flow.csv) and [adding reconstruction supervision](../results/defects/joint.csv) gave no clear benefit. These exploratory follow-ups reuse the test split. Neither beam dose savings nor scan feasibility were measured.

## 1.20 · Locate atomic columns

On 100 held-out simulated In₂Se₃ images (400 tiles), compare [eight-orientation predictions](../results/columns/spacing.json) with [Atomap 0.4.2](../results/columns/native.json) using centre-of-mass refinement. We selected one of [12 settings](../results/columns/atomap.json) on 64 validation tiles and checked its native coordinates.

| Test metric | OmniMic | Atomap |
|---|---:|---:|
| Matched position error, mean ± SD (pm) | 1.53 ± 1.04 | 6.36 ± 4.86 |
| Detection F1 | 1.000 | 0.910 |
| Error charging 50 pm per missing or extra column (pm) | 1.53 | 13.54 |
| In-plane distance error SD (pm) | 1.07 | 6.58 |
| Out-of-plane distance error SD (pm) | 0.86 | 7.82 |
| Across-gap distance error SD (pm) | 1.10 | 7.60 |

## Other measurements

| Task | Model | Comparison and limits |
|---|---|---|
| [2.8 lattice side a](../results/benchmarks/lattice.json) | 0.074 Å MAE, 352 simulated test images | Autocorrelation 0.573 Å on validation. The model scored 0.090 Å on validation. No full crystal structure prediction. |
| [1.19 bacterial membranes](../results/benchmarks/bacteria.json) | 0.895 mean IoU, 624 real test tiles, single pass | Threshold 0.465 on validation. The model scored 0.914 on validation. |
| [SEM wafer defects](../results/benchmarks/wafer.json) | 0.934 IoU, 439 validation images, eight orientations | Threshold 0.341 |
| [3.7 instrument settings](../results/benchmarks/core-validation.json) | 72.8 on simulated validation | Ridge regression 65.8. The [public instrument](../results/optics/instrument-prediction.json) has hidden settings. |
| [1.21 DP800 steel](../results/steel/steel.csv) | 0.794 phase IoU after five labels, three selections, seven test images | Scratch 0.760, ImageNet U-Net 0.790. Damage IoU was only 0.233. Scratch catches up by 20 images. This does not evaluate agent design. |

The [full validation record](../results/benchmarks/core-validation.json) includes restoration, simulated crystals, SEM classification and basal lamina segmentation. The latter has only two validation images. In a separate Kikuchi experiment, pretraining performed worse than training from scratch. We found no consistent advantage from sharing across every task or over ImageNet pretraining on steel.

See [training](training.md) and [evaluation scripts](../scripts/README.md) for reproduction limits.
