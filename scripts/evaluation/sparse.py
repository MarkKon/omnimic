"""Paired sparse STEM benchmark. All methods use the stored masks, observed values and coordinates.
Five-source fine-tunes, three fixed picks. Track preprocessing, inference and peak extraction separately.
"""

from time import perf_counter

import numpy as np
import torch
from common import OUT, dataset, device, load, save

from omnimic.contracts import blur_fill, standardize
from omnimic.data import describe
from omnimic.tasks import defects

core = load()
split = "test"
data = dataset("defects", split)
d = data.raw["defects/" + split]
fractions = np.unique(d["fraction"])
print(torch.cuda.get_device_name(), fractions, np.unique(d["source"]))
rows = []


def meta(n, **extra):
    fields = dict(modality="STEM", kV=None, dose=None, pixel_nm=None, **extra)
    return tuple(torch.from_numpy(v).to(device) for v in describe(fields, n))


def infer(model, idx, how):
    b = data.get("defects", split, idx)
    if how != "direct":
        x, mask = data.x["defects/" + split][idx].to(device).float().split(1, 1)
        obs = (mask > 0).float()
        x = standardize(x, obs)
        if how == "fill":
            full = core(
                {
                    "task": "fill",
                    "x": x,
                    "obs": obs,
                    "meta": meta(len(x)),
                    "known": None,
                    "map": None,
                }
            )["fill"]
        else:
            full = blur_fill(x, obs, 1.5)
        b.update(
            x=torch.cat([standardize(full), torch.zeros_like(x)], 1),
            meta=meta(len(x), measured=1.0),
        )
    pred = model(b)["map"][:, 0].float() * 0.05 + 0.004
    return pred.cpu().numpy()


# Fixed inference batch of 20. CPU peak search is included, matching ground truth is excluded.
for start in ["core-1", "scratch", "imagenet"]:
    for pick in [1, 2, 3]:
        model = load("defects", start, 5, pick)
        for how in ["direct", "fill", "blur"] if start == "core-1" else ["direct"]:
            with torch.autocast("cuda", torch.bfloat16):
                infer(model, np.arange(20), how)
                for f in fractions:
                    ids = np.where(d["fraction"] == f)[0]
                    torch.cuda.synchronize()
                    t0 = perf_counter()
                    maps = np.concatenate(
                        [infer(model, ids[i : i + 20], how) for i in range(0, len(ids), 20)]
                    )
                    net = perf_counter() - t0
                    points = [defects.peaks(m) for m in maps]
                    elapsed = perf_counter() - t0
                    matches = [
                        defects.match(p, t[np.isfinite(t[:, 0])])
                        for p, t in zip(points, d["pts"][ids])
                    ]
                    counts = np.asarray([m[:3] for m in matches])
                    hit, extra, miss = map(int, counts.sum(0))
                    dist = np.concatenate([m[3] for m in matches])
                    row = {
                        "start": start,
                        "pick": pick,
                        "method": how,
                        "pct": round(100 * float(f)),
                        "crops": len(ids),
                        "hit": hit,
                        "extra": extra,
                        "miss": miss,
                        "precision": hit / max(hit + extra, 1),
                        "recall": hit / (hit + miss),
                        "f1": 2 * hit / (2 * hit + extra + miss),
                        "pos_px": float(dist.mean()) if dist.size else None,
                        "net_ms": 1000 * net / len(ids),
                        "total_ms": 1000 * elapsed / len(ids),
                        "by_image": {
                            str(s): counts[d["source"][ids] == s].sum(0).tolist()
                            for s in np.unique(d["source"])
                        },
                    }
                    rows.append(row)
                    if start == "core-1" and pick == 1:
                        np.savez_compressed(
                            OUT / f"sparse-{how}-{row['pct']}.npz",
                            idx=ids,
                            x=d["x"][ids, :1],
                            pts=d["pts"][ids],
                            maps=maps,
                            counts=counts,
                            source=d["source"][ids],
                        )
                print(start, pick, how, [round(r["f1"], 3) for r in rows[-len(fractions) :]])
                save("sparse.json", rows)
