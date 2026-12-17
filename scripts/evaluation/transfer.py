"""One frozen model, no WSe2 labels for fitting. Same validation areas across measurement budgets.
Compare simple mean substitution, Gaussian interpolation, and the checkpoint's own gap-filling head.
"""

import numpy as np
import torch
from common import OUT, D, device, load, save

from omnimic.contracts import blur_fill, encode_uint8_robust, standardize
from omnimic.data import describe
from omnimic.full_defects import SPLITS, middles
from omnimic.tasks.defects import load as read_image
from omnimic.tasks.defects import match

m = load()
with np.load(D / "real_corpus/train_xl.npz") as corpus:
    src = corpus["sources"].astype(str)
    excluded = [s for s in src if "wse2" in s.lower()]
    print("WSe2 zero-weight exclusions", len(excluded), excluded[:2])
    save(
        "exclusions.json", {"total": len(src), "excluded": len(excluded), "examples": excluded[:3]}
    )

# Non-overlapping tiles. No patch choice based on the labels.
images, truth, source = [], [], []
for s in SPLITS["val"]:
    a, t = read_image(int(s))
    for r in range(0, 1024, 128):
        for c in range(0, 1024, 128):
            images.append(a[r : r + 128, c : c + 128])
            loc = t - (r, c)
            truth.append(loc[((loc >= -4) & (loc < 132)).all(axis=1)])
            source.append(int(s))
x = np.stack(images)
rng = np.random.default_rng(20261217)
pixels = rng.random(x.shape, dtype=np.float32)
rows = rng.random((*x.shape[:2], 1), dtype=np.float32)
records = []
for mode in ["random", "line"]:
    for pct in [5, 10, 20, 35, 50, 75, 100]:
        mask = np.broadcast_to((pixels if mode == "random" else rows) < pct / 100, x.shape).copy()
        observed = np.stack(
            [
                encode_uint8_robust(np.where(b, a, np.nan))[0]
                if b.any()
                else np.zeros_like(a, dtype=np.uint8)
                for a, b in zip(x, mask)
            ]
        )
        obs = torch.from_numpy(mask[:, None]).float().to(device)
        inp = standardize(torch.from_numpy(observed[:, None]).to(device), obs) * obs
        for method in ["mean", "blur", "learned"]:
            maps = []
            for i in range(0, len(inp), 48):
                v, o = inp[i : i + 48], obs[i : i + 48]
                meta = tuple(
                    torch.from_numpy(a).to(device)
                    for a in describe(
                        {"modality": "STEM", "pixel_nm": None, "kV": None, "dose": None}, len(v)
                    )
                )
                with torch.autocast("cuda", torch.bfloat16):
                    if method == "blur":
                        v = blur_fill(v, o, 1.5)
                    elif method == "learned":
                        v = m(
                            {
                                "task": "fill",
                                "x": v,
                                "obs": o,
                                "meta": meta,
                                "known": None,
                                "map": None,
                            }
                        )["fill"]
                    maps.append(
                        m(
                            {
                                "task": "crystal",
                                "pictures": ["wafer_defect"],
                                "x": standardize(v),
                                "obs": None,
                                "meta": meta,
                                "known": None,
                                "map": torch.zeros_like(v),
                            }
                        )["map"][:, 0]
                        .float()
                        .cpu()
                        .numpy()
                        * 0.3
                        + 0.1
                    )
            pred = np.concatenate(maps)
            matches = [match(middles(p), t) for p, t in zip(pred, truth)]
            counts = np.asarray([a[:3] for a in matches])
            h, e, b = map(int, counts.sum(0))
            dist = np.concatenate([a[3] for a in matches])
            rec = {
                "mode": mode,
                "method": method,
                "pct": pct,
                "actual": mask.mean(),
                "hits": h,
                "extra": e,
                "missed": b,
                "f1": 2 * h / (2 * h + e + b),
                "precision": h / max(h + e, 1),
                "recall": h / (h + b),
                "px": dist.mean() if len(dist) else None,
            }
            print(rec)
            records.append(rec)
            save("transfer.json", records)
            if method == "learned" and mode == "random":
                ix = np.arange(64)
                np.savez_compressed(
                    OUT / f"field{pct}.npz",
                    source=source[0],
                    x=x[ix],
                    measured=observed[ix],
                    pred=pred[ix],
                    counts=counts[ix],
                )
