"""1.25 follow-up. Score the same crops, annotations and observations within each comparison."""

import os
from time import perf_counter

import numpy as np
import torch
from common import OUT, dataset, device, load, save

from omnimic.contracts import blur_fill, standardize
from omnimic.data import describe
from omnimic.tasks import defects

PICK = int(os.environ["PICK"])
K = 8
STEPS = 12


def meta(n, **kwargs):
    fields = dict(modality="STEM", kV=None, dose=None, pixel_nm=None, **kwargs)
    return tuple(torch.from_numpy(x).to(device) for x in describe(fields, n))


def fill_batch(x, mask):
    return {"task": "fill", "x": x, "obs": mask, "map": None, "known": None, "meta": meta(len(x))}


def predict(model, x, mask=None, rate=1.0):
    if mask is None:
        mask = torch.zeros_like(x)
    b = {
        "task": "defects",
        "x": standardize(torch.cat([x, mask], 1)),
        "known": None,
        "obs": None,
        "meta": meta(len(x), measured=rate),
        "map": x.expand(-1, 2, -1, -1),
    }
    return model(b)["map"][:, 0].float() * 0.05 + 0.004


def score(maps, truth, sources, name, **tags):
    assert len(maps) == len(truth) == len(sources) and np.isfinite(maps).all()
    matches = [
        defects.match(defects.peaks(m), t[np.isfinite(t[:, 0])]) for m, t in zip(maps, truth)
    ]
    counts = np.asarray([r[:3] for r in matches])
    h, e, m = map(int, counts.sum(0))
    dist = np.concatenate([r[3] for r in matches])
    return dict(
        method=name,
        pick=PICK,
        **tags,
        n=len(maps),
        hit=h,
        extra=e,
        miss=m,
        precision=h / max(h + e, 1),
        recall=h / max(h + m, 1),
        f1=2 * h / max(2 * h + e + m, 1),
        pos_px=float(dist.mean()) if dist.size else None,
        by_image={str(k): counts[sources == k].sum(0).tolist() for k in np.unique(sources)},
    )


def draws(core, model, obs_x, mask):
    b = fill_batch(obs_x, mask)
    z = core.encode(b, None)[0]
    for _ in range(K):
        sample = core.sample(b, z, STEPS)
        yield sample, predict(model, sample)


@torch.no_grad()
def flow(core, model, split, rows):
    data = dataset("defects", split)
    d = data.raw["defects/" + split]
    for pct in [20, 50, 5, 10, 35, 75, 100]:
        ix = np.flatnonzero(np.isclose(d["fraction"], pct / 100))
        chunks, pictures = [], {}
        torch.manual_seed(91000 + pct + (split == "test") * 1000)
        start = perf_counter()
        for ids in np.array_split(ix, int(np.ceil(len(ix) / 20))):
            b = data.get("defects", split, ids)
            x, mask = data.x["defects/" + split][ids].to(device).float().split(1, 1)
            mask = (mask > 0).float()
            obs_x = standardize(x, mask) * mask
            with torch.autocast("cuda", torch.bfloat16):
                direct = model(b)["map"][:, 0].float() * 0.05 + 0.004
                mean = core(fill_batch(obs_x, mask))["fill"]
                blur = blur_fill(obs_x, mask, 1.5)
                out = {
                    "direct": direct,
                    "mean": predict(model, mean),
                    "mean_mask": predict(model, mean, mask, pct / 100),
                    "blur": predict(model, blur),
                    "blur_mask": predict(model, blur, mask, pct / 100),
                }
                images, predictions = zip(*draws(core, model, obs_x, mask))
                images, predictions = torch.stack(images), torch.stack(predictions)
                assert ((images - obs_x) * mask).abs().max() == 0
                out.update(
                    sample=predictions[0],
                    detect_mean_image=predict(model, images.mean(0)),
                    mean_detection=predictions.mean(0),
                    mean_detection4=predictions[:4].mean(0),
                    sample_mask=predict(model, images[0], mask, pct / 100),
                )
            if not chunks and PICK == 1:
                pictures = {
                    "draws": images[:, :6].cpu().numpy(),
                    "mean_image": mean[:6].cpu().numpy(),
                    "obs": obs_x[:6].cpu().numpy(),
                    "mask": mask[:6].cpu().numpy(),
                }
            chunks.append(
                {k: v.cpu().numpy() for k, v in dict(**out, spread=predictions.std(0)).items()}
            )
        maps = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        np.savez_compressed(
            OUT / f"flow-{split}-{pct}.npz",
            **maps,
            **pictures,
            ids=ix,
            pts=d["pts"][ix],
            source=d["source"][ix],
        )
        for k, v in maps.items():
            if k != "spread":
                rows.append(score(v, d["pts"][ix], d["source"][ix], k, pct=pct, split=split))
        save("flow.json", rows)
        print(
            split,
            pct,
            round(perf_counter() - start, 1),
            {
                r["method"]: round(r["f1"], 4)
                for r in rows
                if r["pct"] == pct and r["split"] == split
            },
            flush=True,
        )


if __name__ == "__main__":
    print("flow", PICK, STEPS, K, torch.cuda.get_device_name())
    core, detector, rows = load(), load("defects", "core-1", 5, PICK), []
    for split in ("val", "test"):
        flow(core, detector, split, rows)
