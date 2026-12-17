# Evaluation scripts

Run from the repository root after [preparing data](../docs/training.md). Use `uv run --no-sync python scripts/evaluation/NAME.py` with the training extra. Model benchmarks use CUDA. Set `D` to the data root, `OMNIMIC_PREP="$D/prep"`, `CORE` to the folder containing the checkpoint and `OUT` to a new writable directory. Large intermediate arrays stay there. For [alignment](../challenges/3.8/README.md) use the separate challenge entry point.

| Script | Archived files under [results](../results/) |
|---|---|
| `bench.py` | `columns/spacing.json` and task JSONs in `benchmarks/`. The training run supplies `benchmarks/core-validation.json`. |
| `optics.py` | `optics/{ctf,diff,instrument-prediction}.json` and `predictions.csv`. Copy the kit’s `challenges/03-analysis-ground-truth/data` to `$D/t1_9_test`. The classical fit has only its archived summary. |
| `atom.py`, then `positions.py` | `columns/atomap.json` and `native.json`. Run with `uv run --with atomap==0.4.2 --extra train python scripts/evaluation/NAME.py`. |
| `python -m omnimic.full_defects "$D" "$CORE" --test --filter 85 --picks 3` | Printed counts, transcribed in `defects/full.json`. The second seed requires another run. |
| `transfer.py` | `defects/{transfer,exclusions}.json`, frozen validation |
| `sparse.py`, then `summarize.py "$OUT"` | `defects/sparse.json`, `sparse.csv` and `paired-f1-intervals.csv` |
| `sparse_study.py`, `joint125.py`, `adaptive125.py` | `defects/pickN/{flow,joint,adaptive}.json`. Set `PICK` to 1, 2 or 3 and `OUT` to its own `pickN` directory. The joint study trains two copies. |
| `collect125.py PARENT` | Reads all three pick folders and writes `flow.csv`, `joint.csv` and `adaptive.csv`. |
| `steel.py` | `steel/steel.json`. The CSV averages selections by initialisation and training size. |

Sparse and steel comparisons need separate checkpoints under `$D/runs/few-START-TASK/TASK-nN-pickP/model.pt` for starts `core-1`, `scratch` and `imagenet`, picks 1–3, and N = 5 for defects or 1, 5, 20, 127 for steel. These weights are not part of the core release. The exact original tuning schedules and the standalone classical baselines are unavailable here.

Recompute the sparse tables from archived counts without a GPU or image data.

```bash
uv run --no-sync python scripts/evaluation/summarize.py results/defects
uv run --no-sync python scripts/evaluation/collect125.py results/defects
```
