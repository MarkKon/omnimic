"""Validation metrics, and the joint against single-task table.

    python -m omnimic.evaluate joint=<run> ctf=<run> fill=<run> diff=<run> ronch=<run>
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from omnimic.contracts import blur_fill, cartesian_to_polar
from omnimic.data import (
    CTF,
    CTF_CENTER,
    CTF_SCALE,
    RONCH,
    TASKS,
    Data,
    make_discs,
    make_holes,
    one_picture,
)
from omnimic.tasks import PLUGINS

_scorer = Path(__file__).parents[2] / "vendor/scorers/score_analysis.py"
if not _scorer.exists():  # wheel layout
    _scorer = Path(__file__).parents[1] / "plugin/python/vendor/scorers/score_analysis.py"
_spec = importlib.util.spec_from_file_location("score_analysis", _scorer)
score_analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score_analysis)


def fill_eval_masks(n_val: int, n: int = 24, size: int = 256) -> tuple[np.ndarray, torch.Tensor]:
    """The 24 real validation images and masks for the fill benchmark (1 = measured)."""
    rng = np.random.default_rng(2026)
    obs = np.ones((n, 1, size, size), dtype=np.float32)
    for m in obs[:, 0]:
        for _ in range(5):
            y, h = int(rng.integers(0, size - 16)), int(rng.integers(10, 20))
            m[y : y + h] = 0
        y, x = int(rng.integers(0, size - 48)), int(rng.integers(0, size - 48))
        m[y : y + 48, x : x + 48] = 0
    return np.linspace(0, n_val - 1, n).astype(int), torch.from_numpy(obs)


def nrmse(pred: torch.Tensor, x: torch.Tensor, obs: torch.Tensor) -> np.ndarray:
    """RMSE on missing pixels over the image's range; unchanged by any scale or offset."""
    miss = 1 - obs
    mse = ((pred - x) ** 2 * miss).sum((1, 2, 3)) / miss.sum((1, 2, 3))
    return (mse.sqrt() / (x.amax((1, 2, 3)) - x.amin((1, 2, 3)))).cpu().numpy()


def detail(x: torch.Tensor) -> torch.Tensor:
    """Power of everything finer than about 7 pixels."""
    p = torch.fft.rfft2(x.float(), norm="ortho").abs() ** 2
    f = torch.hypot(torch.fft.fftfreq(x.shape[-2], device=x.device)[:, None], torch.fft.rfftfreq(x.shape[-1], device=x.device))
    return (p * (f > 0.15)).sum((1, 2, 3)) + 1e-6


def ctf_scores(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Official challenge 1.9 score per image, from scaled (defocus, A cos 2phi, A sin 2phi)."""
    def row(v):
        df, x, y = v * CTF_SCALE + CTF_CENTER
        amp, deg = cartesian_to_polar(float(x), float(y), 2)
        return {"defocus_nm": str(df), "astigmatism_nm": str(amp), "astigmatism_deg": str(deg)}

    return np.array([score_analysis.case_score(row(p), row(t)) for p, t in zip(pred, true)])


def turn(x: torch.Tensor, k: int, back: bool = False) -> torch.Tensor:
    """One of the 8 rotations and mirror images of a square picture, or its inverse."""
    if back:
        return torch.rot90(x.flip(-1) if k > 3 else x, -(k % 4), (-2, -1))
    x = torch.rot90(x, k % 4, (-2, -1))
    return x.flip(-1) if k > 3 else x


@torch.no_grad()
def predict(model, data: Data, task: str, idx, obs=None, batch: int = 100, split: str = "val", picture: str = "", turns: bool = False, **kw) -> dict:
    """`turns` averages the maps, or the numbers of ctf, over the 8 rotations and mirror images of the input."""
    out: dict[str, list] = {}
    for i in range(0, len(idx), batch):
        b = data.get(task, split, idx[i : i + batch], None if obs is None else obs[i : i + batch])
        if picture:
            b = one_picture(b, picture)
        with torch.autocast(data.device.type, torch.bfloat16, enabled=data.device.type == "cuda"):
            r = model(b, **kw)
            if turns:
                if task == "ctf":  # the answers turn with the image, see Data.train_batch
                    sign = [torch.tensor([1, q, -q if k > 3 else q], device=b["x"].device) for k in range(8) for q in [1 - 2 * (k % 2)]]
                    r["numbers"] = sum(model(b | {"x": turn(b["x"], k)}, **kw)["numbers"] * sign[k] for k in range(8)) / 8
                else:
                    r["map"] = sum(turn(model(b | {"x": turn(b["x"], k)}, **kw)["map"].float(), k, back=True) for k in range(8)) / 8
        if b["y"] is not None:
            r["true"] = b["y"]
        if b["label"] is not None:
            r["label"] = b["label"]
        if b["obs"] is not None:
            r["nrmse"] = torch.from_numpy(nrmse(r["fill"].float(), b["x"], b["obs"]))
            r["nrmse_blur"] = torch.from_numpy(nrmse(blur_fill(b["x"], b["obs"]), b["x"], b["obs"]))
        for k, v in r.items():
            if v is not None and k != "fill":
                out.setdefault(k, []).append(v.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def evaluate_plugin(model, data: Data, task: str, items: dict, include_test: bool = False, turns: bool = True) -> dict[str, float]:
    """One-pass metrics on val, and on test when `include_test` is set."""
    spec, m = TASKS[task], {}
    for split in (("val", "test") if include_test else ("val",)):
        if f"{task}/{split}" not in data.raw:
            continue
        d = data.raw[f"{task}/{split}"]
        everything = np.arange(len(d["x"]))

        def run(everything=everything, split=split, **kw):
            if spec.get("one_of"):
                return {"map": np.concatenate([predict(model, data, task, everything, split=split, picture=n, **kw)["map"] for n in spec["maps"]], 1)}
            return predict(model, data, task, everything, batch=64, split=split, passes=1, **kw)

        r = run()
        pred = {"y": r.get("numbers")}
        if spec["classes"]:
            e = np.exp(r["logits"] - r["logits"].max(-1, keepdims=True))
            prob = e / e.sum(-1, keepdims=True)
            pred["prob"] = {q: prob[:, i, :n] for i, (q, n) in enumerate(spec["classes"].items())}
        if spec["maps"]:
            mean, std = np.array(list(spec["maps"].values()), dtype=np.float32).T[:, :, None, None]
            pred["map"] = r["map"] * std + mean
        metrics, err = PLUGINS[task].score(pred, d)
        pre = f"{task}/" if split == "val" else f"{task}/test_"
        m |= {pre + k: v for k, v in metrics.items()}
        items[task if split == "val" else f"{task}_test"] = np.asarray(err)
        if turns and spec.get("dihedral") and spec["maps"]:
            s = PLUGINS[task].score(pred | {"map": run(turns=True)["map"] * std + mean}, d)[0]
            m |= {pre + "turns_" + k: v for k, v in s.items()}
        if model.flow_maps and spec["maps"] and split == "val":
            for name, kw in (("p2", {"passes": 2}), ("sample20", {"steps": 20}), ("p2_sample20", {"passes": 2, "steps": 20})):
                r = predict(model, data, task, np.arange(len(d["x"])), batch=64, split=split, **kw)
                s = PLUGINS[task].score(pred | {"map": r["map"] * std + mean}, d)[0]
                m |= {f"{task}/{name}_{k}": v for k, v in s.items()}
    return m


@torch.no_grad()
def evaluate(model, data: Data, tasks: list[str], include_test: bool = False, turns: bool = True) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Returns a flat metric dict and per-item errors for the bootstrap comparison."""
    was_training = model.training
    model.eval()
    m: dict[str, float] = {}
    items: dict[str, np.ndarray] = {}
    if "ctf" in tasks:
        idx = np.arange(data.n("ctf/val"))
        holes = make_holes(len(idx), 224, torch.Generator().manual_seed(7))
        modes = {"p1": (None, {"passes": 1}), **({"turns": (None, {"passes": 1, "turns": True})} if turns else {}), "masked_p1": (holes, {"passes": 1}),
                 "masked_p2_own": (holes, {"passes": 2}), "masked_p2_blur": (holes, {"passes": 2, "blur_guess": True})}
        for name, (obs, kw) in modes.items():
            r = predict(model, data, "ctf", idx, obs, **kw)
            err, sc = np.abs(r["numbers"] - r["true"]), ctf_scores(r["numbers"], r["true"])
            m[f"ctf/{name}_score"], m[f"ctf/{name}_err"] = sc.mean(), err.mean()
            if "nrmse" in r:
                m[f"ctf/{name}_nrmse"], m["ctf/masked_blur_nrmse"] = r["nrmse"].mean(), r["nrmse_blur"].mean()
            items[f"ctf_{name}"] = err.mean(1)
            if name == "p1":
                items["ctf"], items["ctf_score"] = err.mean(1), sc
                m |= {f"ctf/mae_{n}_nm": e for n, e in zip(CTF, err.mean(0) * CTF_SCALE)}
    if "ronch" in tasks:
        r = predict(model, data, "ronch", np.arange(data.n("ronch/val")), batch=48, passes=1)
        err = np.abs(r["numbers"] - r["true"])
        m["ronch/p1_err"], m["ronch/p1_err_corrected"] = err.mean(), err[1::2].mean()
        items["ronch"] = err.mean(1)
        m |= {f"ronch/err_{n}": e for n, e in zip(RONCH, err.mean(0))}
    if "fill" in tasks:
        idx, obs = fill_eval_masks(data.n("fill/val"))
        r = predict(model, data, "fill", idx, obs, batch=24, passes=1)
        m["fill/p1_nrmse"], m["fill/blur_nrmse"] = r["nrmse"].mean(), r["nrmse_blur"].mean()
        items["fill"], items["fill_blur"] = r["nrmse"], r["nrmse_blur"]
        for s in [s for s in ("crystal", "spacing") if f"{s}/val" in data.x]:  # round holes in crystals; 1 = only the mean brightness
            b = data.get(s, "val", np.arange(64), make_discs(64, data.x[f"{s}/val"].shape[-1], torch.Generator().manual_seed(3)))
            b = {k: None for k in b} | {k: b[k] for k in ("x", "obs", "meta")} | {"task": "fill"}
            b["x"], hole = b["x"][:, :1], 1 - b["obs"]
            for name, kw in (("average", {}), ("drawn", {"steps": 20})):
                with torch.autocast(data.device.type, torch.bfloat16, enabled=data.device.type == "cuda"):
                    p = model(b, **kw)["fill"].float()
                m[f"fill/{s}_discs_{name}"] = ((((p - b["x"]) ** 2 * hole).sum() / (b["x"] ** 2 * hole).sum()) ** 0.5).item()
    if "diff" in tasks:
        r = predict(model, data, "diff", np.arange(data.n("diff/val")), passes=1)
        items["diff"] = np.abs(r["numbers"] - r["true"])[:, 0] * 0.05
        m["diff/acc"] = (r["logits"].argmax(-1) == r["label"]).mean()
        m["diff/cal_err"] = items["diff"].mean()
    if "self" in tasks:
        err, right, clean, drawn, damaged, sharp = [], [], [], [], [], []
        for b in data.self_val():
            with torch.autocast(data.device.type, torch.bfloat16, enabled=data.device.type == "cuda"):
                r, one = model(b), model(b, steps=20)["map"].float()
            sharp.append(torch.stack([detail(v) / detail(b["map"]) for v in (b["x"], r["map"].float(), one)], 1).cpu().numpy())
            err.append((r["numbers"] - b["y"]).abs().cpu().numpy())
            right.append((r["logits"].argmax(-1) == b["label"])[b["label"] >= 0].cpu().numpy())
            clean.append(((r["map"].float() - b["map"]) ** 2).mean((1, 2, 3)).sqrt().cpu().numpy())
            drawn.append(((one - b["map"]) ** 2).mean((1, 2, 3)).sqrt().cpu().numpy())  # the sharp picture we show
            damaged.append(((b["x"] - b["map"]) ** 2).mean((1, 2, 3)).sqrt().cpu().numpy())
        m |= {f"self/err_{n[5:]}": e for n, e in zip(TASKS["self"]["ask"], np.nanmean(np.concatenate(err), 0))}
        m |= {"self/kind_acc": np.concatenate(right).mean(), "self/clean_nrmse": np.concatenate(clean).mean(),
              "self/drawn_nrmse": np.concatenate(drawn).mean(),
              "self/damaged_nrmse": np.concatenate(damaged).mean()}
        # fine detail relative to the true picture, 1 = as sharp: damaged input, average picture, one drawn picture
        m |= {f"self/detail_{n}": v for n, v in zip(("damaged", "average", "drawn"), np.median(np.concatenate(sharp), 0))}
        items["self"] = np.concatenate(clean)
    for t in [t for t in tasks if t in PLUGINS]:
        m |= evaluate_plugin(model, data, t, items, include_test, turns)
    model.train(was_training)
    return {k: float(v) for k, v in m.items()}, items


def ratio_interval(joint: np.ndarray, single: np.ndarray, group: int = 1, n: int = 4000) -> tuple[float, ...]:
    """Joint/single mean error with a paired 95% bootstrap interval; `group` consecutive rows stay together."""
    j, s = joint.reshape(-1, group).mean(1), single.reshape(-1, group).mean(1)
    i = np.random.default_rng(0).integers(len(j), size=(n, len(j)))
    lo, hi = np.percentile(j[i].mean(1) / s[i].mean(1), [2.5, 97.5])
    return float(j.mean() / s.mean()), float(lo), float(hi)


def main() -> None:
    runs = {k: Path(v) for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    ckpt = {k: torch.load(p / "model.pt", map_location="cpu", weights_only=True) for k, p in runs.items()}
    tasks = set(ckpt["joint"]["args"]["tasks"].split(","))
    assert set(runs) - {"joint"} <= tasks, "a run whose task is not in the joint run"
    skip = ("tasks", "out", "wandb", "steps", "per_step")  # compare these by eye: tasks may take turns in the joint run
    for k, c in ckpt.items():
        assert c["step"] == c["args"]["steps"], f"{k}: unfinished"
        assert set(c["args"]["tasks"].split(",")) == (tasks if k == "joint" else {k}), f"{k}: wrong tasks"
        differ = [n for n, v in c["args"].items() if n not in skip and v != ckpt["joint"]["args"][n]]
        assert not differ, f"{k}: settings differ from the joint run: {differ}"
    joint = np.load(runs["joint"] / "items.npz")
    m = {k: json.loads((p / "metrics.json").read_text()) for k, p in runs.items()}
    print(f"{'metric':28s} {'joint':>8s} {'alone':>8s}")
    for k, v in m["joint"].items():
        alone = m.get(k.split("/")[0], {}).get(k, float("nan"))
        print(f"{k:28s} {v:8.4f} {alone:8.4f}")
    if "fill" in tasks:
        r, lo, hi = ratio_interval(joint["fill"], joint["fill_blur"])
        print(f"fill against a blur fill: {r:.3f} [{lo:.3f}, {hi:.3f}]")
    print("task    joint     alone     joint/alone [95% bootstrap over validation items]")
    for t in [t for t in runs if t != "joint"]:
        single = np.load(runs[t] / "items.npz")[t]
        r, lo, hi = ratio_interval(joint[t], single, group=2 if t == "ronch" else 1)
        print(f"{t:6s}  {joint[t].mean():.4f}    {single.mean():.4f}    {r:.3f} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
