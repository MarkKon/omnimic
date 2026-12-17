# Working on OmniMic

Read [training](docs/training.md), [results](docs/results.md) and the [task contract](src/omnimic/tasks/__init__.py). For simulator work start with [challenge 3.8](challenges/3.8/README.md). Respect [third-party terms](THIRD_PARTY.md).

- Install with `uv sync --extra mcp --extra train`. Run `OMP_NUM_THREADS=2 uv run --no-sync pytest` and lint changed Python files with `uv run --no-sync ruff check`.
- Use a compute server for training and data preparation. Keep raw images, credentials, weights and run logs out of git. Do not redistribute WSe₂ images.
- Split by source, specimen or seed before cropping. Keep validation, test and challenge evaluation cases out of training. Report split, baseline, seeds, adaptation and failures.
- Preserve checkpoint question order, shared words and task random streams. Add task modules through the existing contract. Keep vendor code unchanged.
- Flow time runs from noise at 0 to data at 1. An observation mask of 1 means measured. Astigmatism uses (A cos 2φ, A sin 2φ). Missing number and class labels are NaN and −1 respectively.
