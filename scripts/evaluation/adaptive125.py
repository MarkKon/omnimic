"""Simulate two acquisitions on matched fields. Policies see only first-round pixels."""

from time import perf_counter

import numpy as np
import torch
from common import OUT, device, load, save
from sparse_study import PICK, draws, predict, score
from torch.nn.functional import avg_pool2d

from omnimic.contracts import encode_uint8_robust, standardize
from omnimic.full_defects import SPLITS
from omnimic.tasks.defects import load as read_image

N = 128**2


def fields(split):
    crops, labels, src = [], [], []
    for k in SPLITS[split]:
        img, t = read_image(int(k))
        for r in range(0, 1024, 128):
            for c in range(0, 1024, 128):
                crops.append(img[r : r + 128, c : c + 128])
                p = t - (r, c)
                labels.append(p[((p >= -4) & (p < 132)).all(axis=1)])
                src.append(k)
    return np.stack(crops), labels, np.array(src)


def observe(raw, mask):
    # Clip and scale using only currently revealed measurements, including on the second pass.
    known = np.where(mask.cpu().numpy()[:, 0], raw, np.nan)
    values = np.stack([encode_uint8_robust(x)[0] for x in known])
    x = torch.as_tensor(values, device=device)[:, None].float()
    avg = ((x * mask).sum((2, 3), keepdim=True) / mask.sum((2, 3), keepdim=True)).round()
    return torch.where(mask, x, avg)


def add(mask, priority, count):
    eligible = priority.flatten(1).masked_fill(mask.flatten(1), -torch.inf)
    ix = eligible.topk(count, dim=1).indices
    return mask.flatten(1).scatter(1, ix, True).view_as(mask)


def choose(core, model, x, mask, lo, hi, uniform):
    m = mask.float()
    direct = predict(model, x, m, lo / 100)
    inp = standardize(x, m) * m
    samples, maps = zip(*draws(core, model, inp, m))
    uncertainty = torch.stack(maps).std(0)
    pixel_sd = torch.stack(samples).std(0)[:, 0]
    extra = round(N * hi / 100) - round(N * lo / 100)
    # Half of the top-up always explores. Rank the remainder using only first-stage information.
    base = add(mask, uniform, extra // 2)
    result = {"random": add(mask, uniform, extra)}
    for name, val in [
        ("direct_score", direct.clamp_min(0)),
        ("map_sd", uncertainty),
        ("pixel_sd", pixel_sd),
    ]:
        priority = avg_pool2d(val[:, None], 9, 1, 4, count_include_pad=False)
        assert torch.isfinite(priority).all()
        result[name] = add(base, priority + 1e-7 * uniform, extra - extra // 2)
    return result, direct, uncertainty, pixel_sd


@torch.no_grad()
def run(core, model, split, lo, hi, rep, fields_data):
    raw, pts, src = fields_data
    seed = 1200000 + 1000 * rep + 10 * lo + int(split == "test")
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    predictions, masks, stats = {}, {}, []
    t0 = perf_counter()
    for i in range(0, len(raw), 24):
        batch = raw[i : i + 24]
        rank = torch.rand((len(batch), 1, 128, 128), device=device, generator=gen)
        start = add(torch.zeros_like(rank, dtype=torch.bool), rank, round(N * lo / 100))
        uniform = torch.rand(rank.shape, device=device, generator=gen)
        x = observe(batch, start)
        with torch.autocast("cuda", torch.bfloat16):
            selected, initial, map_sd, pixel_sd = choose(core, model, x, start, lo, hi, uniform)
        stats.append(torch.stack([map_sd, pixel_sd], 1).cpu().numpy())

        def store(name, mask, values):
            masks.setdefault(name, []).append(np.packbits(mask.cpu().numpy()[:, 0], axis=2))
            predictions.setdefault(name, []).append(values.cpu().numpy())

        store("initial", start, initial)
        for name, mask in selected.items():
            assert (mask | ~start).all() and (mask.flatten(1).sum(1) == round(N * hi / 100)).all()
            x2 = observe(batch, mask)
            with torch.autocast("cuda", torch.bfloat16):
                store(name, mask, predict(model, x2, mask.float(), hi / 100))
    predictions = {k: np.concatenate(v) for k, v in predictions.items()}
    result = [
        score(
            m,
            pts,
            src,
            name,
            split=split,
            rep=rep,
            seed=seed,
            initial=lo,
            pct=lo if name == "initial" else hi,
        )
        for name, m in predictions.items()
    ]
    if rep == 0:
        np.savez_compressed(
            OUT / f"scan-{split}-{lo}-{hi}.npz",
            source=src,
            **{"mask_" + k: np.concatenate(v) for k, v in masks.items()},
            **{k: v.astype(np.float16) for k, v in predictions.items()},
            spread=np.concatenate(stats).astype(np.float16),
        )
    print(
        split,
        lo,
        hi,
        rep,
        round(perf_counter() - t0, 1),
        {r["method"]: round(r["f1"], 4) for r in result},
        flush=True,
    )
    return result


if __name__ == "__main__":
    core, detector, rows = load(), load("defects", "core-1", 5, PICK), []
    for split in ("val", "test"):
        data = fields(split)
        for rep in range(3):
            for lo, hi in [(10, 20), (20, 35)]:
                rows.extend(run(core, detector, split, lo, hi, rep, data))
                save("adaptive.json", rows)
