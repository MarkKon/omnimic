"""Evaluate the fixed steel learning curves on seven whole test images (four tiles each)."""

import numpy as np
from common import OUT, dataset, load, save

from omnimic.evaluate import predict
from omnimic.tasks import steel

data = dataset("steel", "test")
d = data.raw["steel/test"]
assert len(np.unique(d["source"])) == 7
mean, std = np.array(list(steel.SPEC["maps"].values()), np.float32).T[:, :, None, None]
results = []
for start in ["core-1", "scratch", "imagenet"]:
    for n in [1, 5, 20, 127]:
        for pick in [1, 2, 3]:
            model = load("steel", start, n, pick)
            maps = (
                np.concatenate(
                    [
                        predict(
                            model, data, "steel", np.arange(len(d["x"])), split="test", picture=pic
                        )["map"]
                        for pic in steel.SPEC["maps"]
                    ],
                    1,
                )
                * std
                + mean
            )
            scores, _ = steel.score({"map": maps}, d)
            results.append(dict(start=start, n=n, pick=pick, **scores))
            if n == 5 and pick == 1:
                np.savez_compressed(
                    OUT / f"steel-{start}.npz",
                    x=d["x"],
                    truth=d["map"],
                    valid=d["valid"],
                    source=d["source"],
                    pred=maps,
                )
            save("steel.json", results)
        print(start, n, np.mean([r["steel_iou"] for r in results[-3:]]))
