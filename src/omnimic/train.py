"""One training loop for any subset of the tasks.

    python -m omnimic.train --root $D --out <dir> --tasks fill,ctf,diff,ronch --steps 20000
    python -m omnimic.train ... --memorize     # sanity: learn one fixed batch per task, report speed
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from omnimic.data import NAMES, TASKS, Data, make_holes, same_scale, task_order
from omnimic.evaluate import evaluate, nrmse
from omnimic.model import FLOW_ZERO_SHARE, OmniMic

FLOW_NORM = 1.0 * FLOW_ZERO_SHARE + 2.0 * (1 - FLOW_ZERO_SHARE)  # predicting zero: var(x1), or var(x1) + var(x0)


HUBER = 0.1  # errors above this count linearly; 1.0 was 22% worse on Ronchigrams and 12% on lattices


def huber(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean over the labelled entries; NaN means no label."""
    ok = y.isfinite()
    return (F.huber_loss(pred, torch.where(ok, y, 0.0), reduction="none", delta=HUBER) * ok).sum() / ok.sum().clamp_min(1)


def number_norms(data: Data, tasks: list[str]) -> dict[str, float]:
    """Huber loss of always predicting the training mean."""
    ys = {t: data.y[f"{t}/train"] for t in tasks if TASKS[t]["ask"] and t != "self"}
    unit = torch.randn(10000, generator=torch.Generator().manual_seed(0))  # the answers of "self" have about unit spread
    return {t: max(huber(y.nanmean(0, keepdim=True).expand_as(y), y).item(), 1e-3) for t, y in ys.items()} | {"self": huber(0 * unit, unit).item()}


def losses(out: dict, b: dict, norms: dict[str, float]) -> dict[str, torch.Tensor]:
    r = {}
    if b["y"] is not None:
        r["numbers"] = huber(out["numbers"], b["y"]) / norms[b["task"]]
    if b["label"] is not None:
        per = []
        for i, n in enumerate(TASKS[b["task"]]["classes"].values()):
            ce = F.cross_entropy(out["logits"][:, i], b["label"][:, i], ignore_index=-1, reduction="sum")
            per.append(ce / (b["label"][:, i] >= 0).sum().clamp_min(1) / math.log(n))
        r["class"] = torch.stack(per).mean()
    if "flow_loss" in out:
        r["flow"] = out["flow_loss"] / (FLOW_NORM if b["obs"] is not None or TASKS[b["task"]].get("flow") else 1.0)
    return r


def lr_at(step: int, steps: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def fixed_batches(data: Data, tasks: list[str], size: int) -> list[dict]:
    """One batch per task, plus a masked ctf batch and both kinds of fill batch."""
    out = []
    for t in tasks:
        if t == "fill":
            out += [data.train_batch(t, size, s) for s in (0, 1)]
            continue
        idx = np.arange(size)
        out.append(data.get(t, "train", idx))
        if t == "ctf":
            out.append(data.get(t, "train", idx + size, make_holes(size, 224, data.gens[t])))
    return out


@torch.no_grad()
def memorized(model, b: dict, amp) -> dict[str, float]:
    with amp():
        out = model(b, passes=2 if b["task"] == "ctf" and b["obs"] is not None else 1)
    r = {}
    if b["y"] is not None:
        r["number_err"] = (out["numbers"] - b["y"]).abs().nanmean().item()
    if b["label"] is not None:
        r["acc"] = (out["logits"].argmax(-1) == b["label"])[b["label"] >= 0].float().mean().item()
    if b["map"] is not None:
        w = torch.ones_like(b["map"]) if b["valid"] is None else b["valid"].expand_as(b["map"])
        r["map_mse"] = (((out["map"].float() - b["map"]) ** 2 * w).sum() / w.sum()).item()
    if b["obs"] is not None:
        r["nrmse"] = float(nrmse(out["fill"].float(), b["x"], b["obs"]).mean())
    return r


# Measured milliseconds of one batch (27.5M parameters, A100), only to share the tasks fairly between GPUs.
COST = {"fill": 71, "ctf": 54, "diff": 44, "ronch": 90, "instrument": 150, "lattice": 66, "spacing": 28, "crystal": 27,
        "bacteria": 80, "membrane": 80, "wafer": 71, "sem_kind": 43, "self": 66}


def share_tasks(tasks: list[str], twice: set[str], rest: set[str], gpus: int) -> list[list[str]]:
    """Every task belongs to one GPU, so it sees the same batches as with one GPU. Largest first, to the least loaded."""
    cost = {t: COST.get(t, 70) * (2 if t in twice else 0.25 if t in rest else 1) for t in tasks}
    groups = [[] for _ in range(gpus)]
    for t in sorted(tasks, key=lambda t: -cost[t]):
        min(groups, key=lambda g: sum(cost[s] for s in g)).append(t)
    return groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="fill,ctf,diff,ronch")
    ap.add_argument("--per-step", type=int, default=0, help="tasks trained per step, in rotation; 0 = all")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--muon-lr", type=float, default=0.0, help="own rate for the transformer matrices; 0 = --lr")
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--evals", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--head", type=int, default=64, help="channels of the drawing head")
    ap.add_argument("--fine", action="store_true", help="test: the drawing head also sees the sharp features of the input network")
    ap.add_argument("--test", action="store_true", help="also score the test sets at the end; only for frozen settings")
    ap.add_argument("--rest", default="", help="tasks trained every 4th step only")
    ap.add_argument("--twice", default="", help="tasks that get two batches per step")
    ap.add_argument("--endpoint", action="store_true", help="test: the head predicts the clean picture, not the velocity")
    ap.add_argument("--one-stem", action="store_true", help="test: image and spectrum share one input network")
    ap.add_argument("--flow-maps", action="store_true", help="test: flow matching and recycling for maps too")
    ap.add_argument("--pure-flow", action="store_true", help="test: all pictures from noise in 20 steps, never direct")
    ap.add_argument("--same-scale", action="store_true", help="word test: one scale for all outlines and positions")
    ap.add_argument("--ask-all", action="store_true", help="word test, control: also ask the held-out question")
    ap.add_argument("--huber", type=float, default=0.1, help="where the number loss turns from squared to linear")
    ap.add_argument("--rope", action="store_true", help="test: attention sees the distance between image tokens")
    ap.add_argument("--no-muon", dest="muon", action="store_false", help="AdamW for the transformer too")
    ap.add_argument("--imagenet", action="store_true", help="control: an ImageNet ResNet-18 U-Net, one task only")
    ap.add_argument("--init", default="", help="start from the weights of this run")
    ap.add_argument("--few", default="", help="task=n: train that task on n source images only, picked by the seed")
    ap.add_argument("--memorize", action="store_true")
    ap.add_argument("--compile", action="store_true", help="compile the transformer blocks with dynamic sequence length")
    ap.add_argument("--wandb", default="", help="run name; empty = no logging")
    a = ap.parse_args()
    global HUBER
    HUBER = a.huber
    tasks = a.tasks.split(",")
    assert set(tasks) <= set(TASKS), tasks
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank, gpus = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    if gpus > 1:  # started by torchrun
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if device.type == "cuda" else device
        if device.type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=30))

    def amp():
        return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")

    if a.same_scale:
        same_scale()
    if a.ask_all:
        for s in TASKS.values():
            s.pop("never_ask", None)
    t0 = time.time()
    few = {t: int(n) for t, n in (p.split("=") for p in a.few.split(",") if p)}
    data = Data(a.root, tasks, device, a.seed, few)
    print(f"data loaded in {time.time() - t0:.0f}s:", {k: len(v) for k, v in data.x.items()}, flush=True)
    for t, picked in data.picked.items():
        print(f"{t}: learns from {len(picked)} examples: {picked[:100]}", flush=True)
    norms = number_norms(data, tasks)
    start = torch.load(Path(a.init) / "model.pt", map_location="cpu", weights_only=False) if a.init else None
    if start:  # same size as the start run
        for k in ("width", "depth", "head", "fine", "rope", "endpoint", "one_stem", "flow_maps", "pure_flow"):
            setattr(a, k, start["args"].get(k, getattr(a, k)))
    model = OmniMic(a.width, a.depth, heads=a.width // 64, endpoint=a.endpoint, one_stem=a.one_stem,
                    flow_maps=a.flow_maps, pure_flow=a.pure_flow, head=a.head, fine=a.fine, rope=a.rope).to(device)
    if a.imagenet:
        from omnimic.imagenet import ImageNetUNet

        k = f"{tasks[0]}/train"
        model = ImageNetUNet(tasks[0], data.x[k].shape[1], data.known[k].shape[1] if k in data.known else 0).to(device)
    if start:
        assert start["names"] == NAMES, "the start run used other names"
        model.load_state_dict(start["ema"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    if a.compile and device.type == "cuda" and not a.imagenet:
        model._run_blocks = torch.compile(model._run_blocks, dynamic=True)
    params, ema_params = list(model.parameters()), list(ema.parameters())
    print(f"{sum(p.numel() for p in params) / 1e6:.2f}M parameters, loss norms {norms}", flush=True)
    decay = [p for p in params if p.ndim > 1]
    rest = [p for p in params if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.99), fused=device.type == "cuda")
    muon = None
    if a.muon and not a.imagenet:
        hidden = [p for p in model.blocks.parameters() if p.ndim == 2]
        ids = {id(p) for p in hidden}
        opt.param_groups[0]["params"] = [p for p in decay if id(p) not in ids]
        muon = torch.optim.Muon(hidden, lr=a.lr, weight_decay=0.01, adjust_lr_fn="match_rms_adamw")
    total = [torch.zeros_like(p) for p in params]  # gradient summed over tasks
    run = None
    if a.wandb and rank == 0:
        import wandb

        run = wandb.init(project="omni-mic-lean", name=a.wandb, config=vars(a), dir=str(out_dir))

    fixed = fixed_batches(data, tasks, a.batch) if a.memorize else None
    rngs = {t: np.random.default_rng([a.seed + 1, i]) for i, t in enumerate(task_order())}
    order = list(np.random.default_rng(a.seed).permutation(tasks)) if a.per_step else tasks
    task_steps = {t: 0 for t in tasks}
    rest_tasks = set(a.rest.split(","))
    mine = share_tasks(tasks, set(a.twice.split(",")), rest_tasks, gpus)[rank]
    if gpus > 1:
        torch.manual_seed(1000 * a.seed + rank)  # other noise for the pictures on each GPU; the start weights are equal
        print(f"GPU {rank} trains {mine}", flush=True)
    log: dict[str, list[torch.Tensor]] = {}
    t_log, n_log, skipped = time.time(), 0, 0
    for step in range(a.steps):
        for o, peak in ((opt, a.lr), (muon, a.muon_lr or a.lr)):
            for g in o.param_groups if o else []:
                g["lr"] = lr_at(step, a.steps, peak, min(a.warmup, a.steps // 5))
        step_loss, norms_now = torch.zeros((), device=device), [torch.zeros((), device=device)]
        k = a.per_step or len(tasks)
        now = [order[i % len(tasks)] for i in range(step * k, step * k + k)]
        now = [t for t in now if t not in rest_tasks or (step + tasks.index(t)) % 4 == 0] or now
        now = [t for t in now if t in mine]
        def next_batches(now=now):
            for t in now + [t for t in now if t in a.twice.split(",")]:
                b = data.train_batch(t, a.batch, task_steps[t])
                task_steps[t] += 1
                yield b

        for b in fixed or next_batches():
            rng = rngs[b["task"]]
            masked_ctf = b["task"] == "ctf" and b["obs"] is not None
            passes = int(rng.integers(1, 3)) if masked_ctf or (model.flow_maps and b["map"] is not None) else 1
            blur = masked_ctf and rng.random() < 0.5
            with amp():
                out = model(b, passes=passes, blur_guess=blur, train_flow=True)
                parts = losses(out, b, norms)
            task_loss = sum(parts.values())
            task_loss.backward()
            step_loss += task_loss.detach()
            for k, v in parts.items():
                log.setdefault(f"loss/{b['task']}_{k}", []).append(v.detach())
            # each task is clipped on its own, so a task is treated alike in joint and single runs
            norms_now.append(torch.nn.utils.clip_grad_norm_(params, 1.0))
            log.setdefault(f"grad_norm/{b['task']}", []).append(norms_now[-1])
            used = [(g, p.grad) for g, p in zip(total, params) if p.grad is not None]
            torch._foreach_add_([g for g, _ in used], [g for _, g in used])
            model.zero_grad(set_to_none=True)  # all weights, also those of the other optimiser
        log.setdefault("loss/total", []).append(step_loss)
        for p, g in zip(params, total):
            p.grad = g
        norm = torch.stack(norms_now).sum()
        if gpus > 1:  # each task is clipped already, so the sum over GPUs is the sum over tasks
            for w in [dist.all_reduce(g, async_op=True) for g in [*total, norm, step_loss]]:
                w.wait()
        if norm.isfinite():
            opt.step()
            if muon:
                muon.step()
        else:  # skip a non-finite batch
            skipped += 1
            print(f"step {step + 1} skipped, gradient not finite", flush=True)
            assert skipped <= 3 + step // 100, "too many bad gradients"
        model.zero_grad(set_to_none=True)
        torch._foreach_zero_(total)
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, params, 1 - min(a.ema, (step + 1) / (step + 10)))
            for e, p in zip(ema.buffers(), model.buffers()):  # batch norm statistics of the ImageNet control
                e.copy_(p)

        n_log += 1
        if gpus > 1 and (step + 1) % 100 == 0:  # rounding must not let the copies of the weights drift apart
            with torch.no_grad():
                for p in params:
                    dist.broadcast(p, 0)
        if (step + 1) % 100 == 0:
            m = {k: torch.stack(v).float().nan_to_num(0, 0, 0).mean().item() for k, v in log.items()}
            if gpus > 1:
                parts = [None] * gpus
                dist.all_gather_object(parts, m)
                m = {k: v for p in parts for k, v in p.items()}
            m["steps_per_s"] = n_log / (time.time() - t_log)
            t_log, n_log, log = time.time(), 0, {}
            if rank == 0:
                print(step + 1, {k: round(v, 4) for k, v in m.items()}, flush=True)
            if run:
                run.log(m, step=step + 1)
        last = step + 1 == a.steps
        if rank == 0 and not a.memorize and (last or (step + 1) % max(1, a.steps // a.evals) == 0):
            metrics, items = evaluate(ema, data, tasks, include_test=last and a.test, turns=last)
            print("EVAL", step + 1, {k: round(v, 4) for k, v in metrics.items()}, flush=True)
            if run:
                run.log({f"val/{k}": v for k, v in metrics.items()}, step=step + 1)
            (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
            np.savez(out_dir / "items.npz", **items)
            torch.save({"ema": ema.state_dict(), "model": model.state_dict(), "step": step + 1, "args": vars(a),
                        "names": NAMES},
                       out_dir / "model.pt")
            t_log, n_log = time.time(), 0
    if a.memorize:
        for b in fixed:
            holes = "" if b["obs"] is None else " (holes)"
            print("MEMORIZED", b["task"] + holes, memorized(model, b, amp), flush=True)
    if device.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    if run:
        run.finish()
    if gpus > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
