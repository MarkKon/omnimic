"""One fixed EMA. Test splits when available, otherwise validation. Never use test for selection."""

import numpy as np
from common import OUT, dataset, load, save

from omnimic.data import TASKS
from omnimic.evaluate import evaluate_plugin, predict

model = load()
for task in ["spacing", "bacteria", "lattice", "wafer", "crystal", "membrane", "sem_kind"]:
    split = "test" if task in ("spacing", "bacteria", "lattice") else "val"
    data = dataset(task, split)
    d = data.raw[f"{task}/{split}"]
    items = {}
    scores = evaluate_plugin(model, data, task, items, include_test=True)
    save(task + ".json", {"task": task, "split": split, "items": len(d["x"]), "scores": scores})
    print(task, scores)
    if not TASKS[task]["maps"]:
        continue
    e = next(iter(items.values()))
    ix = np.argsort(e)[[0, len(e) // 2, -1]]
    ix = np.r_[ix, np.arange(10)]
    maps = TASKS[task]["maps"]

    def run(pic, data=data, task=task, ix=ix, split=split):
        return predict(
            model,
            data,
            task,
            ix,
            split=split,
            picture=pic,
            turns=TASKS[task].get("dihedral", False),
        )["map"]

    pred = np.concatenate([run(pic) for pic in maps], 1) if TASKS[task].get("one_of") else run("")
    mean, std = np.array(list(maps.values()), np.float32).T[:, :, None, None]
    np.savez_compressed(
        OUT / (task + ".npz"),
        index=ix,
        error=e,
        x=d["x"][ix],
        truth=d["map"][ix],
        pred=pred * std + mean,
    )
