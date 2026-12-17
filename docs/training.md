# Training OmniMic

The published model has **27,511,422 parameters**. It trained from scratch for 40,000 steps on two L40S GPUs in 5 h 31 min. For inference or [alignment](../challenges/3.8/README.md), use the released weights. Training data and separate fine-tuned checkpoints are not bundled.

## Model

Each view contributes one token per 16 × 16 pixels. The transformer also sees instrument metadata, supplied values and questions. Unknown and irrelevant metadata have distinct encodings. Each question sums learned word embeddings. For example, column centres and defect centres share the word for centre. The model learned column centres and defect regions on simulated crystals while the defect-centre question was held out.

A token head predicts numbers and classes. A small U-Net predicts up to two maps or fills missing pixels. Flow time runs from noise at 0 to data at 1. During filling, measured pixels stay fixed and the loss covers only missing pixels. Half the flow samples start at zero with no noise for a single-step mean prediction. The self-supervised task adds known blur and noise, asks for the corruption parameters and reconstructs the image.

Each step combines separately clipped task gradients. GPUs divide the tasks between them. The original run used Muon on hidden transformer matrices and AdamW elsewhere. Evaluation uses the exponential moving average of the weights.

## Prepare data on a Linux compute server

Install Python 3.12 or later, uv, Node.js and a CUDA-enabled PyTorch environment. From the repository root, set these paths to your own copies. See [sources and terms](../THIRD_PARTY.md) before downloading. The simulator kit patches its checkout, so use a writable copy.

```bash
uv sync --extra train --extra mcp
export D="$PWD/data" TEMVIEW_ROOT="$PWD/TEM-view" HACKATHON_KIT="$PWD/TEM-view-hackathon-2026"
export OMNIMIC_PREP="$D/prep" BACTERIA_RAW="$D/prep/bacteria" MEMBRANE_RAW="$D/prep/membrane"
export LATTICE_DATA="$D/prep/lattice"
mkdir -p "$D"/{shards,shards_ronch_xl,real_corpus,tasks}
```

**Optics and probe simulation.** The loader expects 48 CTF and 10 diffraction shards, with the last of each reserved for validation. Only the gold half of each CTF shard supplies optical labels. The other specimens contribute to filling after blank-frame filtering. The first Ronchigram file reserves its last 192 states for validation. Each seed produces two states. Use disjoint seed ranges for the additional training shard and all controller tests.

```bash
uv run --no-sync python scripts/generate_temview_shards.py --temview_root "$TEMVIEW_ROOT" --out_dir "$D/shards" --kind ctf --n_shards 48 --per_shard 2000
uv run --no-sync python scripts/generate_temview_shards.py --temview_root "$TEMVIEW_ROOT" --out_dir "$D/shards" --kind diff --n_shards 10 --per_shard 1000
uv run --no-sync python scripts/generate_ronch_shards.py --temview_root "$TEMVIEW_ROOT" --out_path "$D/shards/tem_ronch_0000.npz" --seed_start 1001 --n_seeds 1200
uv run --no-sync python scripts/generate_ronch_shards.py --temview_root "$TEMVIEW_ROOT" --out_path "$D/shards_ronch_xl/tem_ronch_xl.npz" --seed_start 3001 --n_seeds 10000
```

These commands give a compatible dataset. The precise seed and worker configuration of the additional shard was not archived here. Worker count affects ordering.

**Real images.** The original fill corpus starts from 809 images in `real_corpus/train_real.npz` and a separate `dev_cal.npz`. To rebuild them, place SICM `Images.zip` as `$D/prep/corpus/sicm_images.zip`, Holograms `Extracted.zip` as `holo_extracted.zip` alongside it, and EMSeek images in a sibling `EMSeek/` directory with repository-relative paths intact. Preserve these names because they determine the parent-group split.

```bash
uv run --with imagecodecs --extra train --extra mcp python scripts/prepare_corpus.py "$D/prep/corpus" "$D/real_corpus"
```

The script selects up to 800 EMSeek images across material groups, deduplicates all sources by perceptual hash and reserves validation groups by name hash. The original source manifest is unavailable here. Access to SICM may be restricted, and different file versions or decoding failures can change the split. These limits prevent a guarantee of exact retraining.

Place the NFFA category tar files under `prep/real/nffa`, afMLevel TIFFs under `prep/real/afm/train/Image` and Warwick tar files under `prep/real/warwick_stem`. Run `uv run --no-sync python -m omnimic.real_images "$D"` to build `train_xl.npz`. The loader sets the sampling weight of WSe₂ entries to zero for the core run.

**Task archives.** Paths below are relative to the data root. The [task modules](../src/omnimic/tasks/) specify file formats and splits.

| Task | Inputs |
|---|---|
| instrument | TEM-view and hackathon kit, including mystery-A for prediction only |
| lattice | Train and test Parquet files under `$LATTICE_DATA` |
| spacing | `prep/spacing/raw/datasets_In2Se3/N1000_clean10_low0_high90/{images,labels.csv}` |
| crystal | Built-in lattice simulator |
| bacteria | `prep/bacteria/raw/{train,valid,test}` with COCO files and `prep/bacteria/tree.json`, a list of source path records mapping tiles to montages |
| membrane | `prep/membrane/raw/{TEM_nxs_files,SEM_nxs_files,orig}` with masks and unannotated TIFFs |
| wafer, sem_kind | `prep/real/carinthia/x/data` and NFFA archives |
| defects, steel (adaptation only) | `prep/defects/raw/{image,bbox}` and `prep/steel/raw/Microstructure_Segmetation/0_nnU_Net/nnU_Net.zip` |

```bash
uv run --no-sync python - <<'PY'
import os
from pathlib import Path
from omnimic.tasks import PLUGINS
for task in "instrument lattice spacing crystal bacteria membrane wafer sem_kind".split():
    PLUGINS[task].prepare(Path(os.environ["D"]) / "tasks" / task)
PY
```

## Train and evaluate

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=2 -m omnimic.train \
  --root "$D" --out "$D/runs/core-1" --seed 1 --steps 40000 --batch 64 \
  --width 384 --depth 8 --head 128 --rope --endpoint --compile \
  --tasks fill,ctf,diff,ronch,instrument,lattice,spacing,crystal,bacteria,membrane,wafer,sem_kind,self \
  --rest instrument,diff,sem_kind,membrane --twice self,fill
```

The four tasks in `--rest` run every fourth step. Those in `--twice` get two batches per step. Logging is optional with `--wandb NAME`. A run writes `metrics.json`, `items.npz` and `model.pt`. Compare runs with `uv run --no-sync python -m omnimic.evaluate joint=RUN ctf=CTF_RUN`. Match steps per task and validation sets. See [evaluation scripts](../scripts/README.md) for individual benchmarks.

To adapt, prepare the new task archive and use `--tasks defects --init "$D/runs/core-1" --few defects=5 --seed 1` with the training entry point. The seed picks source images before selecting their crops. Omit `--init` for scratch or use `--imagenet` alone for the ResNet-18 control. Keep test evaluation off until settings are fixed.

## Add a task

Create a module in [tasks](../src/omnimic/tasks/__init__.py) with `SPEC`, `prepare(out)` and `score(pred, d)`. Define metadata, given values, questions, units and a baseline. Split by source, specimen or seed **before** cropping. Save uncompressed train and validation NPZs and an optional test archive. Use NaN for missing numbers, −1 for missing classes and 1 for measured pixels. Represent astigmatism as (A cos 2φ, A sin 2φ).

Discovery is automatic. Reuse shared words in [data.py](../src/omnimic/data.py) when the meaning matches. Reserved names preserve the checkpoint’s output rows and random streams. New questions change the vocabulary and require compatible training weights. Test the task contract, metric and split isolation before training.
