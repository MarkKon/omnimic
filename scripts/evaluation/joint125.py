"""Paired adaptation from the same EMA. Extra reconstruction supervision is restricted to the same five train sources."""

import copy
from time import perf_counter

import numpy as np
import torch
from common import CORE, OUT, D, dataset, device, save
from sparse_study import PICK, fill_batch, score

from omnimic.contracts import standardize
from omnimic.data import NAMES, Data
from omnimic.full_defects import SPLITS
from omnimic.model import OmniMic
from omnimic.tasks import defects
from omnimic.train import FLOW_NORM, lr_at

STEPS = 1200
BATCH = 32


def fill_examples(images, rng):
    n = len(images)
    ids = rng.integers(n, size=BATCH)
    y, x = rng.integers(897, size=(2, BATCH))
    crop = np.stack([images[i][r : r + 128, c : c + 128] for i, r, c in zip(ids, y, x)])
    raw = torch.as_tensor(crop, device=device)[:, None].float()
    f = torch.as_tensor(
        np.exp(rng.uniform(np.log(0.05), 0, (BATCH, 1, 1, 1))), device=device
    ).float()
    obs = (torch.rand_like(raw) < f).float()
    # Full target used by the masked loss only. The encoder and flow conditioning mask it.
    return fill_batch(standardize(raw, obs), obs)


def train(mode):
    torch.manual_seed(PICK)
    rng = np.random.default_rng([PICK, 125])
    data = Data(D, [], device, PICK, {"defects": 5})
    data._load_plugin("defects", "train", D / "tasks/defects/train.npz")
    sources = data.picked["defects"]
    assert len(sources) == 5 and not set(sources).intersection(np.r_[SPLITS["val"], SPLITS["test"]])
    print("start", mode, sources, flush=True)
    imgs = [defects.load(int(s))[0] for s in sources] if mode == "joint" else None
    model, args = OmniMic.from_run(CORE)
    model = model.to(device, memory_format=torch.channels_last).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.01},
            {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
        ],
        lr=0.0003,
        betas=(0.9, 0.99),
        fused=True,
    )
    start = perf_counter()
    for i in range(STEPS):
        for group in opt.param_groups:
            group["lr"] = lr_at(i, STEPS, 0.0003, 240)
        b = data.train_batch("defects", BATCH, i)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = model(b, train_flow=True)["flow_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if mode == "joint":
            det = [p.grad for p in params]
            opt.zero_grad(set_to_none=True)
            aux = fill_examples(imgs, rng)
            with torch.autocast("cuda", torch.bfloat16):
                extra = model(aux, train_flow=True)["flow_loss"] / FLOW_NORM
            extra.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            for p, g in zip(params, det):
                if g is not None:
                    p.grad = g if p.grad is None else p.grad.add_(g)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), params, 1 - min(0.999, (i + 1) / (i + 10)))
            for e, p in zip(ema.buffers(), model.buffers()):
                e.copy_(p)
        if i == 0 or (i + 1) % 100 == 0:
            print(
                mode,
                i + 1,
                float(loss.detach()),
                float(extra.detach()) if imgs else "-",
                round(perf_counter() - start, 1),
                flush=True,
            )
    out = OUT / mode
    out.mkdir(exist_ok=True)
    args = dict(
        args,
        tasks="defects,fill" if imgs else "defects",
        seed=PICK,
        init=str(CORE),
        steps=STEPS,
        batch=BATCH,
        lr=0.0003,
        warmup=240,
        few="defects=5",
        muon=False,
    )
    torch.save(
        {"ema": ema.state_dict(), "names": NAMES, "args": args, "step": STEPS, "sources": sources},
        out / "model.pt",
    )
    return ema


@torch.no_grad()
def evaluate(model, mode, split):
    ds = dataset("defects", split)
    d = ds.raw["defects/" + split]
    ps = []
    for ids in np.array_split(np.arange(len(d["x"])), 48):
        with torch.autocast("cuda", torch.bfloat16):
            m = model(ds.get("defects", split, ids))["map"][:, 0].float() * 0.05 + 0.004
        ps.append(m.cpu().numpy())
    maps = np.concatenate(ps)
    np.savez_compressed(
        OUT / mode / (split + ".npz"),
        maps=maps,
        pts=d["pts"],
        source=d["source"],
        fraction=d["fraction"],
    )
    rows = []
    for pct in [5, 10, 20, 35, 50, 75, 100]:
        sel = np.isclose(d["fraction"], pct / 100)
        rows.append(score(maps[sel], d["pts"][sel], d["source"][sel], mode, split=split, pct=pct))
    print(mode, split, [round(r["f1"], 4) for r in rows], flush=True)
    return rows


if __name__ == "__main__":
    torch.set_grad_enabled(True)
    torch.set_float32_matmul_precision("high")
    results = []
    for mode in ("joint", "paired_direct"):
        trained = train(mode)
        for split in ("val", "test"):
            results.extend(evaluate(trained, mode, split))
            save("joint.json", results)
        del trained
