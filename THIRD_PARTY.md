# Data and software credits

Licences below apply to the named upstream material. “Not stated” means we could not verify a licence for the particular release. It does not imply permission to redistribute. Challenge numbers refer to the [Microscopy Hackathon 3 challenge board](https://miro.com/app/board/uXjVH5mMH78=/). The repository excludes raw training archives and the challenge input folders.

## Simulators, scoring and public inputs

| Source | Licence | Use |
|---|---|---|
| Roberto dos Reis, [TEM-view, 54f8bba](https://github.com/Advanced-EM/TEM-view/tree/54f8bba11a448ea0872020695580ede2923d27b8) | [PolyForm Noncommercial 1.0.0 for software](https://github.com/Advanced-EM/TEM-view/blob/54f8bba11a448ea0872020695580ede2923d27b8/LICENSE) | Separately obtained digital twin. Generates CTF, diffraction, Ronchigram and instrument data. Runs simulated alignment and the interactive microscope. |
| Roberto dos Reis, [TEM-view hackathon kit, 8cc3755](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc) | [Hackathon licence](vendor/LICENSE.md), participant use and follow-up through 31 December 2027, subject to its terms | [Vendored files](vendor/README.md) include the Python client, Node driver, patch, simulator revision, challenge 3.8 evaluator and baseline, and 1.9 analysis scorer. The TEM controller uses the baseline focus fit. |
| [Kit challenges](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges) | [Hackathon licence](vendor/LICENSE.md) | 1.9 public cases from `03-analysis-ground-truth/data`, 3.7 from `01-twin-vs-reality/data/mystery-A`. For the film scripts, place these under `data/t1_9_test` and `data/t3_7_mystery_A`. The unused 1.10 series come from `05-sample-instrument-beam/data`. |

The synthetic crystal generator, lattice redraws, Kikuchi simulations, masks and blur/noise corruptions are implemented in OmniMic. The simulated challenges use the upstream data or simulator indicated here.

## Images and annotations

| Source | Licence | Use |
|---|---|---|
| [EMSeek, gary23ai](https://huggingface.co/datasets/gary23ai/EMSeek) | not stated | Real EM corpus. The 1.25 WSe₂ subset has zero sampling weight during core training. Separate experiments use its bounding boxes for evaluation, filter fitting and five-image adaptation. |
| [SICM, Zenodo 24306933](https://zenodo.org/records/24306933) | not stated | `Images.zip`, scanning ion conductance images for the original fill corpus. Access may require authorisation. |
| [Holograms, Zenodo 22226804](https://zenodo.org/records/22226804) | CC BY 4.0 | `Extracted.zip`, holography for the original fill corpus |
| [NFFA-EUROPE Majority SEM](https://b2share.eudat.eu/records/t2v4p-2x965) | CC BY 4.0 | SEM category classification, fill corpus and cropped demo. Text bars removed. |
| [afMLevel, Heath AFM Lab](https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data) | CC BY 4.0 | AFM training images for filling |
| [Warwick STEM, Stemson-AI](https://huggingface.co/datasets/Stemson-AI/Warwick-STEM) | CC BY 4.0 | STEM tiles for filling |
| [TileBac ULDM, LynnMass](https://huggingface.co/datasets/LynnMass/tilebac-ULDM-benchmark-dataset) | MIT per dataset card | 1.19 cryo-EM, 2048p COCO polygons for bacterial membranes and a held-out demo crop |
| [Carinthia-S, Zenodo 16895427](https://zenodo.org/records/16895427) | CC BY 4.0 | SEM wafer defect segmentation and classification |
| [DP800 steel, Zenodo 11224127](https://zenodo.org/records/11224127) | CC BY 4.0 | 1.21 transfer controls on phase and damage masks |
| [1.11, NOMAD lung tissue](https://miro.com/app/board/uXjVH5mMH78=/) | not stated | TEM and SBF-SEM micrographs with basal lamina annotations |
| [1.20, simulated In₂Se₃](https://miro.com/app/board/uXjVH5mMH78=/) | not stated | `datasets_In2Se3/N1000_clean10_low0_high90`, HAADF-STEM column positions and distances |
| [2.8, simulated STEM of C2DB materials](https://miro.com/app/board/uXjVH5mMH78=/) | not stated | Train and test Parquet images and structure answers for in-plane lattice estimation |
| [1.28, FluCam](https://miro.com/app/board/uXjVH5mMH78=/) | not stated | Kikuchi geometry calibration and exploratory tilt tests |
| [ImageNet](https://www.image-net.org/) and [timm ResNet-18](https://huggingface.co/timm/resnet18.a1_in1k) | Dataset licence not stated here. Weights Apache-2.0 per model card. | Pretrained comparison encoder only. OmniMic was trained from scratch. |

[Demo credits](demo/README.md), [film tile provenance](film/assets/wall/sources.json) and [team slide credits](film/assets/team/SOURCES.md) identify individual assets. The Vienna photograph by Böhringer is CC BY-SA 3.0 AT. Licence not stated for the TU Wien signet and team portraits.

The [NeurIPS 2025 LaTeX style](https://neurips.cc/Conferences/2025/PaperInformation/StyleFiles) formats the reports. They are not NeurIPS papers.

## Software

Direct dependencies are listed in [pyproject.toml](pyproject.toml). The [lockfile](uv.lock) records resolved packages. The following are upstream package licences, including multi-licence metadata where applicable. Bundled libraries may have additional notices.

| Source | Licence | Use |
|---|---|---|
| [PyTorch](https://pypi.org/project/torch/) | Apache-2.0, Apache-2.0 with LLVM exception, BSD-2/3-Clause, BSL-1.0, ISC, MIT, Zlib | Network, optimisation, inference |
| [NumPy](https://pypi.org/project/numpy/) and [SciPy](https://pypi.org/project/scipy/) | NumPy BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0. SciPy BSD-3-Clause | Arrays, image filters, interpolation and matching |
| [OpenCV headless](https://pypi.org/project/opencv-python-headless/) and [Pillow](https://pypi.org/project/pillow/) | Apache-2.0 and MIT-CMU respectively | Image decoding, sampling, masks and overlays |
| [tifffile](https://pypi.org/project/tifffile/), [imagecodecs](https://pypi.org/project/imagecodecs/), [h5py](https://pypi.org/project/h5py/), [pandas](https://pypi.org/project/pandas/) | BSD-3-Clause | TIFF, compressed holograms, NeXus data and tables |
| [PyArrow](https://pypi.org/project/pyarrow/) | Apache-2.0 | Parquet engine for lattice data |
| [timm](https://pypi.org/project/timm/) and [Weights & Biases](https://pypi.org/project/wandb/) | Apache-2.0 and MIT respectively | ImageNet control and optional training logs |
| [Atomap 0.4.2](https://pypi.org/project/atomap/0.4.2/) and [HyperSpy](https://pypi.org/project/hyperspy/) | GPL v3 and GPL-3.0-or-later respectively | Separate centre-of-mass comparator |
| [MCP Python SDK](https://pypi.org/project/mcp/) and [Pydantic](https://pypi.org/project/pydantic/) | MIT | Tool interface and validation |
| [Starlette](https://pypi.org/project/starlette/) and [Uvicorn](https://pypi.org/project/uvicorn/) | BSD-3-Clause | Local HTTP interface |
| [Node.js](https://nodejs.org/en/about/previous-releases) | [MIT with bundled notices](https://github.com/nodejs/node/blob/main/LICENSE) | JavaScript runtime for TEM-view |
| [Hatchling](https://pypi.org/project/hatchling/), [pytest](https://pypi.org/project/pytest/), [Ruff](https://pypi.org/project/ruff/) | MIT | Packaging, tests and linting |
