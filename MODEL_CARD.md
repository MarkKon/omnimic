---
license: mit
library_name: pytorch
tags:
  - microscopy
  - image-segmentation
  - image-to-image
  - multi-task-learning
---

# OmniMic

A research model for microscopy by Jasper De Landsheere, Leonard Galustian and Konstantin Mark (Heid Lab, TU Wien).
Use the [repository](https://github.com/MarkKon/omnimic) for inference and the alignment controller.

## Architecture and training

A convolutional encoder makes one token per 16 × 16 pixels. An eight-layer transformer of width 384 combines views, instrument metadata and questions built from shared word embeddings.
A token head predicts numbers and classes. A conditioned U-Net predicts maps and images, either directly or through flow sampling.

We trained 27.5 million parameters from scratch for 40,000 steps on two L40S GPUs in 5 h 31 min.
The release contains the exponential moving average weights in float32, question names and settings.
Load the directory containing `model.pt` and `metrics.json` with `omnimic.model.OmniMic.from_run`.

## The 13 training tasks

| Task | Inputs and supervision |
|---|---|
| fill | Real microscopy images with pixels hidden for reconstruction |
| ctf | Simulated TEM images with known defocus and astigmatism |
| diff | Simulated diffraction patterns, camera calibration and three crystal classes |
| ronch | Simulated Ronchigram triplets with ten lens errors |
| instrument | Multiple simulated views from one instrument with known settings |
| lattice | Simulated STEM images of C2DB materials with in-plane cells |
| spacing | Simulated In₂Se₃ HAADF-STEM with atomic column positions |
| crystal | Synthetic lattices with missing or substituted atoms and region masks |
| bacteria | TileBac cryo-EM images with inner and outer membrane annotations |
| membrane | Human lung electron micrographs with basal lamina masks |
| wafer | Carinthia-S chip SEM images with defect masks and classes |
| sem_kind | NFFA-EUROPE SEM images with structure classes |
| self | Images from multiple datasets with added blur and noise, original pixels and available metadata |

See [data credits](https://github.com/MarkKon/omnimic/blob/main/THIRD_PARTY.md) and [training details](https://github.com/MarkKon/omnimic/blob/main/docs/training.md).

## Intended use and evaluation

Use for exploratory analysis, microscopy research and testing alignment algorithms in simulation.
The [tool interface](https://github.com/MarkKon/omnimic/tree/main/plugin) adds tiling, image checks and postprocessing.

- The controller scored 98.8/100 versus the public baseline’s 46.9 on our simulated seeds 151–200, one run of the official challenge 3.8 scorer. STEM scored 100 and TEM 97.5. The TEM controller includes an initial simulator fit. These were our seeds, separate from the organisers’ secret evaluation.
- Mean atomic column position error with eight-orientation averaging was 1.53 pm on 100 simulated In₂Se₃ test images.
- On ten full real WSe₂ test images, combining eight orientations gave defect F1 of 0.950 without WSe₂ labels. The model learned from labelled synthetic crystals. The adaptive sparse sampling study used five labelled WSe₂ images per selection for fine-tuning.

## Limitations

The STEM controller relies on a familiar, noise-free carbon film. Its score fell to 9 on another film and 0 with realistic noise.
No physical microscope was controlled. Do not use for unattended hardware control or clinical decisions.
Check scale and modality against instrument metadata. Reconstructions may invent fine structure, and masks may be wrong outside the training domain.
In a separate Kikuchi experiment, pretraining performed worse than training from scratch. We found no clear advantage over ImageNet pretraining on steel.
See the [evaluation protocols](https://github.com/MarkKon/omnimic/blob/main/docs/results.md).
