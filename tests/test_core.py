from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from omnimic import contracts as C
from omnimic import evaluate as E
from omnimic.data import (
    CTF_CENTER,
    CTF_SCALE,
    KNOWN,
    NAMES,
    NOT_RELEVANT,
    TASKS,
    UNKNOWN,
    Data,
    ctf_targets,
    describe,
    has_contrast,
    make_holes,
)
from omnimic.model import OmniMic
from omnimic.tasks import PLUGINS
from omnimic.train import losses

BUILTIN = [t for t in TASKS if t not in PLUGINS]
REAL_PLUGINS = dict(PLUGINS)

# a made-up plug-in task that uses every feature of the format
TASKS["demo"] = {"meta": {"modality": "SEM", "pixel_nm": lambda d: 10.0 ** d["known"][:, 0], "kV": None},
                 "view": "image", "known": ["_demo_px", "demo_k"], "ask": ["demo_a", "demo_b"], "classes": {"demo_p": 3, "demo_q": 5},
                 "maps": {"demo_u": (2.0, 4.0), "demo_v": (0.0, 1.0)}, "dihedral": True, "main": "err"}
NAMES += ["demo_k", "demo_a", "demo_b", "demo_p", "demo_q", "demo_u", "demo_v"]


def demo_score(pred, d):
    err = np.abs(pred["map"] - d["map"]).mean((1, 2, 3))
    assert pred["prob"]["demo_q"].shape == (len(err), 5) and np.allclose(pred["prob"]["demo_p"].sum(1), 1)
    return {"err": err.mean(), "y": np.nanmean(np.abs(pred["y"] - d["y"]))}, err


PLUGINS["demo"] = SimpleNamespace(score=demo_score)


def demo_files(root, n=6):
    r = np.random.default_rng(0)
    (root / "tasks/demo").mkdir(parents=True)
    for s in ("train", "val", "test"):
        y = r.normal(size=(n, 2)).astype(np.float32)
        y[0, 1] = np.nan
        label = r.integers(0, 3, (n, 2))
        label[:, 1] = -1
        np.savez(root / f"tasks/demo/{s}.npz", x=r.integers(0, 256, (n, 3, 80, 80), dtype=np.uint8), y=y, label=label,
                 known=np.zeros((n, 2), np.float32), map=r.normal(2, 4, (n, 2, 80, 80)).astype(np.float16),
                 valid=r.integers(0, 2, (n, 1, 80, 80), dtype=np.uint8))


def fake_data(n=8) -> Data:
    """Small random stand-in for every task, without files."""
    d = Data("/nonexistent", [], torch.device("cpu"))
    r = np.random.default_rng(0)
    for s in ("train", "val"):
        u8 = lambda *shape: r.integers(0, 256, shape, dtype=np.uint8)
        d._put("ctf", s, u8(n, 224, 224), r.normal(size=(n, 3)), meta={"modality": "TEM", "kV": 200.0})
        d._put("fill", s, u8(n, 256, 256))
        d.fill_weight = torch.full((n,), 1 / n)
        d._put("diff", s, u8(n, 256, 256), r.normal(size=(n, 1)), {"camera_mm": np.full(n, 900)}, r.integers(0, 3, n))
        d._put("ronch", s, u8(n, 3, 224, 224), r.normal(size=(n, 10)))
    d._put("sim", "train", r.integers(0, 256, (n, 224, 224), dtype=np.uint8))
    return d


def tiny() -> OmniMic:
    torch.manual_seed(0)
    return OmniMic(d=96, depth=1, heads=3)


def test_encode_keeps_tiny_units():
    img = np.random.default_rng(0).normal(size=(64, 64)) * 1e-11
    assert C.encode_uint8_robust(img)[0].std() > 30


def test_standardize_uses_measured_pixels_only():
    x = torch.rand(2, 1, 32, 32) * 50 + 7
    obs = torch.ones_like(x)
    obs[..., :10, :] = 0
    other = torch.where(obs > 0, x, x * 100)
    a, b = C.standardize(x, obs), C.standardize(other, obs)
    assert torch.allclose(a[obs > 0], b[obs > 0])
    assert abs(a[obs > 0].mean()) < 1e-4 and abs(a[0][obs[0] > 0].std() - 1) < 0.01
    assert torch.allclose(C.standardize(x * 1e-11, obs), a, atol=1e-3)


def test_ctf_targets_round_trip_to_full_score():
    r = np.random.default_rng(1)
    t = ctf_targets(r.uniform(-150, -20, 50), r.uniform(0, 30, 50), r.uniform(0, 180, 50))
    assert E.ctf_scores(t, t).min() > 99.9
    off = t + np.array([5 / CTF_SCALE[0], 0, 0], dtype=np.float32)
    assert E.ctf_scores(off, t).mean() == pytest.approx(100 * np.exp(-1), abs=0.1)
    assert CTF_CENTER[0] == -85


def test_spectrum_ring_position():
    y = torch.arange(224).float()
    img = torch.sin(2 * torch.pi * 28 * y / 224)[None, None, :, None].expand(1, 1, 224, 224)
    s = C.log_spectrum(img)
    assert s.shape == (1, 1, 224, 112)
    assert divmod(int(s.argmax()), 112) in [(112 - 28, 0), (112 + 28, 0)]


def test_blank_frames_are_found():
    r = np.random.default_rng(0)
    wave = 1 + 0.2 * np.sin(np.arange(224) / 5)[None] * np.ones((224, 1))
    flat = np.ones((224, 224))
    raw = [r.poisson(200 * flat), r.poisson(200 * wave), flat + r.normal(size=flat.shape) * 1e-3, wave]
    enc = [C.encode_uint8_robust(a) for a in raw]
    keep = has_contrast(np.stack([e[0] for e in enc]), np.array([e[1:] for e in enc]), np.array([200, 200, 0, 0]))
    assert keep.tolist() == [False, True, False, True]


def test_stem_gives_one_token_per_16_pixels():
    for size in (80, 128, 224):
        x = torch.zeros(1, 4, size, size)
        assert OmniMic(d=96, depth=1).stem(x).shape == (1, 96, size // 16, size // 16)


@pytest.mark.parametrize("task", BUILTIN)
@pytest.mark.parametrize("passes", [1, 2, 3])
def test_forward_backward(task, passes):
    d, m = fake_data(), tiny()
    with torch.autocast("cpu", torch.bfloat16):
        out = m(d.train_batch(task, 2, 0), passes=passes, train_flow=True)
    sum(v.sum() for v in (out["numbers"], out["logits"], out.get("flow_loss")) if v is not None).backward()
    used = m.flow.out[-1] if task == "fill" else m.blocks[0].qkv  # the flow head starts at zero output
    assert used.weight.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())


def test_missing_pixels_never_leak():
    """Changing what is under the holes changes neither numbers nor fill, at any number of passes."""
    d, m = fake_data(), tiny()
    torch.nn.init.normal_(m.flow.out[-1].weight, std=0.1)
    obs = make_holes(4, 224, torch.Generator().manual_seed(0))
    a = d.get("ctf", "val", np.arange(4), obs)
    b = {**a, "x": torch.where(a["obs"] > 0, a["x"], torch.randn_like(a["x"]) * 9)}
    for kw in ({"passes": 1}, {"passes": 3}, {"passes": 2, "blur_guess": True}):
        with torch.no_grad():
            p, q = m(a, **kw), m(b, **kw)
        assert torch.allclose(p["numbers"], q["numbers"], atol=1e-5)
        assert torch.allclose(p["fill"], q["fill"], atol=1e-5)
        assert torch.equal(p["fill"][a["obs"] > 0], a["x"][a["obs"] > 0])


def test_guess_reaches_second_pass():
    d, m = fake_data(), tiny()
    b = d.get("ronch", "val", np.arange(2))
    with torch.no_grad():
        _feat, n1, _ = m.encode(b, None)
        a = m.encode(b, {"fill": None, "numbers": n1, "probs": None})[1]
        c = m.encode(b, {"fill": None, "numbers": n1 + 1, "probs": None})[1]
    assert not torch.allclose(a, c)


def test_evaluate_runs():
    metrics, items = E.evaluate(tiny(), fake_data(), BUILTIN)
    assert {"ctf/p1_score", "ctf/masked_p1_score", "ctf/masked_p2_own_score", "ctf/masked_p2_blur_score",
            "ronch/p1_err", "fill/p1_nrmse", "diff/acc"} <= set(metrics)
    assert len(items["fill"]) == 24 and len(items["ctf"]) == 8
    r, lo, hi = E.ratio_interval(items["ronch"], items["ronch"], group=2)
    assert r == lo == hi == 1


def test_holes():
    obs = make_holes(256, 224, torch.Generator().manual_seed(0))
    assert obs.shape == (256, 1, 224, 224) and set(obs.unique().tolist()) == {0.0, 1.0}
    share = obs.mean((1, 2, 3))
    assert share.max() < 1 and share.min() > 0.05 and 0.6 < share.mean() < 0.85


def test_flat_crop_does_not_explode():
    """Resampling a constant region leaves rounding noise, which must not be scaled up."""
    for value in (1, 128, 255):
        x = torch.full((1, 1, 256, 256), float(value))
        x[..., 100:150, 100:150] = torch.rand(50, 50) * 255
        grid = F.affine_grid(torch.tensor([[[0.8, 0, 0.07], [0, 0.8, -0.03]]]), x.shape, align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
        obs = torch.ones_like(x)
        obs[..., 60:200, 60:200] = 0
        assert C.standardize(x, obs).abs().max() < 300


def test_same_batches_in_joint_and_single_runs():
    a, b = fake_data(), fake_data()
    for t in ("fill", "ctf", "diff"):
        a.train_batch(t, 2, 0)
    assert torch.equal(a.train_batch("ronch", 2, 0)["x"], b.train_batch("ronch", 2, 0)["x"])


def test_plugin_task(tmp_path):
    demo_files(tmp_path)
    d, m = Data(tmp_path, ["demo"], torch.device("cpu")), tiny()
    for passes in (1, 2, 3):
        b = d.train_batch("demo", 4, 0)
        parts = losses(m(b, passes=passes, train_flow=True), b, {"demo": 1.0})
        assert set(parts) == {"numbers", "class", "flow"}
        sum(parts.values()).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    metrics, items = E.evaluate(m, d, ["demo"], include_test=False)
    assert "demo/err" in metrics and "demo/test_err" not in metrics
    metrics, items = E.evaluate(m, d, ["demo"], include_test=True)
    assert {"demo/err", "demo/test_err"} <= set(metrics)
    assert np.isfinite(list(metrics.values())).all() and len(items["demo"]) == 6


def test_map_targets_turn_with_the_image(tmp_path):
    demo_files(tmp_path)
    d = Data(tmp_path, ["demo"], torch.device("cpu"))
    d.map["demo/train"] = d.x["demo/train"][:, :2].clone()  # the map is a copy of the image
    for _ in range(5):
        b = d.train_batch("demo", 4, 0)
        assert torch.allclose(C.standardize(b["map"]), b["x"][:, :2], atol=1e-3)


def test_maps_are_drawn_from_the_image_and_the_guess():
    m = tiny()
    torch.nn.init.normal_(m.flow.out[-1].weight, std=0.1)
    b = {"task": "demo", "x": torch.randn(2, 3, 80, 80), "obs": None, "known": torch.zeros(2, 1),
         "meta": tuple(torch.from_numpy(a) for a in describe({}, 2)), "y": None,
         "label": None, "map": torch.zeros(2, 2, 80, 80), "valid": None}
    with torch.no_grad():
        one, two = m(b, passes=1)["map"], m(b, passes=2)["map"]
        other = m({**b, "map": torch.randn(2, 2, 80, 80)}, passes=2)["map"]
        x = b["x"].clone()
        x[:, 2] += torch.randn(80, 80)
        moved = m({**b, "x": x}, passes=1)["map"]
    assert one.shape == (2, 2, 80, 80) and not torch.allclose(one[:, 0], one[:, 1])  # each map has its own name
    assert not torch.allclose(one, two) and not torch.allclose(one, moved)
    assert torch.equal(two, other)  # the true map never leaks


@pytest.mark.parametrize("task", list(REAL_PLUGINS))
def test_plugin_spec(task):
    s = REAL_PLUGINS[task].SPEC
    assert {"meta", "view", "known", "ask", "classes", "maps", "dihedral", "main", "higher", "baseline"} <= set(s)
    assert (len(s["maps"]) <= 2 or s.get("one_of")) and all(2 <= n <= 16 for n in s["classes"].values())


def test_image_description():
    kind, value, state = describe({"modality": "SEM", "pixel_nm": np.array([1.0, np.nan, np.inf]), "kV": None}, 3)
    assert state[:, 0].tolist() == [KNOWN, UNKNOWN, NOT_RELEVANT]
    assert (state[:, 1] == UNKNOWN).all() and (state[:, 2:] == NOT_RELEVANT).all()
    assert value[0, 0] == pytest.approx(0.7) and (value[1:] == 0).all() and len(set(kind)) == 1


def test_description_reaches_the_model_and_is_sometimes_hidden():
    d, m = fake_data(), tiny()
    b = d.get("ctf", "val", np.arange(2))
    kind, value, state = b["meta"]
    with torch.no_grad():
        a = m(b)["numbers"]
        for other in ((kind * 0, value, state), (kind, value + 1, state), (kind, value, state * 0 + UNKNOWN)):
            assert not torch.allclose(a, m({**b, "meta": other})["numbers"])
        hidden = (kind, value, state * 0 + UNKNOWN)
        assert torch.equal(m({**b, "meta": hidden})["numbers"],
                           m({**b, "meta": (kind, value + 1, hidden[2])})["numbers"])  # a hidden value cannot leak
    states = torch.cat([d.train_batch("ctf", 8, 0)["meta"][2][:, 1] for _ in range(20)])
    assert 0.02 < (states == UNKNOWN).float().mean() < 0.35


def test_every_name_has_its_own_set_of_words():
    from omnimic.data import WORDS

    assert set(WORDS) <= set(NAMES)
    sets = [frozenset(WORDS.get(n, [n])) for n in NAMES]
    assert len(set(sets)) == len(sets)


def test_sampling_reaches_the_target_when_the_velocity_is_right():
    m, b = tiny(), {"x": torch.zeros(2, 1, 32, 32), "obs": None, "map": torch.randn(2, 1, 32, 32)}
    for m.endpoint in (False, True):
        m.draw = lambda b, feat, x, t: b["map"] if m.endpoint else (b["map"] - x) / (1 - t)[:, None, None, None]
        assert torch.allclose(m.sample(b, None, 8), b["map"], atol=1e-4)


def test_checkpoint_question_order_and_seed_slots():
    from omnimic.data import task_order

    assert task_order().index("wafer") == 22
    assert NAMES[25:29] == ["cascade_theta", "cascade_eps", "cascade_w01", "spacing_spots"]
    assert NAMES[76:78] == ["wafer_kind", "fill"]


def test_self_supervised_questions():
    from omnimic.data import blur, self_batch

    x = torch.zeros(1, 1, 64, 64)
    x[..., 32, 32] = 1
    b = blur(x, torch.tensor([4.0]), torch.tensor([0.5]), torch.tensor([0.0]))[0, 0]
    g = torch.arange(64.0) - 32
    assert b.sum() == pytest.approx(1, abs=1e-3)
    assert (b.sum(0) * g**2).sum() == pytest.approx(6, abs=0.05) and (b.sum(1) * g**2).sum() == pytest.approx(2, abs=0.05)
    kind, value, state = describe({"modality": "SEM", "pixel_nm": 10.0, "dose": 50.0}, 200)
    meta = tuple(map(torch.from_numpy, (kind, value, state)))
    q = self_batch(torch.rand(200, 1, 64, 64) * 255, meta, torch.Generator().manual_seed(0))
    hidden = q["meta"][2][:, 0] == UNKNOWN
    assert (q["y"][:, 4].isfinite() == hidden).all() and 60 < hidden.sum() < 140  # asked exactly when it is not told
    assert ((q["label"][:, 0] >= 0) == (q["meta"][0] == 0)).all()
    assert (q["meta"][1][hidden, 0] == 0).all() and (meta[2][:, 0] == KNOWN).all()  # no leak; the stored description is untouched
    assert not (q["meta"][2][:, 2] == KNOWN).any()


def test_discs_and_few_pictures(tmp_path):
    from omnimic.data import make_discs

    m = make_discs(50, 128, torch.Generator().manual_seed(0))
    assert m.shape == (50, 1, 128, 128) and (m.flatten(1).mean(1) < 1).all() and m.mean() > 0.6
    demo_files(tmp_path)
    pick = lambda n, seed: {v.tobytes() for v in Data(tmp_path, ["demo"], torch.device("cpu"), seed, {"demo": n}).x["demo/train"].numpy()}
    assert len(pick(3, 0)) == 3 and pick(1, 0) < pick(3, 0) and len({frozenset(pick(3, s)) for s in range(5)}) > 1


def test_imagenet_control():
    pytest.importorskip("timm", reason="ImageNet control requires the train extra")

    from omnimic.imagenet import ImageNetUNet

    x = torch.randn(2, 2, 128, 128)
    b = {"x": x, "known": None, "y": None, "map": torch.randn(2, 2, 128, 128), "valid": None}
    out = ImageNetUNet("defects", 2, 0, pretrained=False)(b, train_flow=True)
    assert out["map"].shape == (2, 2, 128, 128) and out["flow_loss"].isfinite()
    b |= {"map": None, "y": torch.zeros(2, 2), "known": torch.zeros(2, 3)}
    assert ImageNetUNet("kikuchi", 2, 3, pretrained=False)(b)["numbers"].shape == (2, 2)


def test_whole_image_score():
    from omnimic.full_defects import counts, f1

    t = np.array([[50.0, 50], [200, 300], [2, 500]])
    assert counts(np.array([[52.0, 50], [400, 400]]), t).tolist() == [1, 1, 1] and f1(np.array([1, 1, 1])) == 0.5


def test_turning_back_undoes_turning():
    from omnimic.evaluate import turn

    x = torch.rand(1, 2, 8, 8)
    assert all((turn(turn(x, k), k, back=True) == x).all() for k in range(8))
    assert len({turn(x, k).numpy().tobytes() for k in range(8)}) == 8


def test_turned_ctf_images_get_turned_answers():
    """The pattern cos(defocus + astigmatism) of a turned image is the one its new numbers describe."""
    g = torch.arange(-8.0, 9) / 8
    y, x = torch.meshgrid(g, g, indexing="ij")
    ring = lambda a, b: torch.cos(9 * (x**2 + y**2) + 3 * (a * (x**2 - y**2) + b * 2 * x * y))
    r = ring(0.7, 0.4)
    assert torch.allclose(torch.rot90(r, 1, (0, 1)), ring(-0.7, -0.4), atol=1e-4)
    assert torch.allclose(r.flip(-1), ring(0.7, -0.4), atol=1e-4)


def test_fine_tuning_starts_from_a_saved_run(tmp_path, monkeypatch):
    """Train, save, load into a run with another default size, and train on two pictures."""
    import sys

    from omnimic import train

    demo_files(tmp_path, n=8)
    common = ["train", "--root", str(tmp_path), "--tasks", "demo", "--steps", "2", "--evals", "1", "--batch", "2"]
    monkeypatch.setattr(sys, "argv", [*common, "--out", str(tmp_path / "a"), "--width", "64", "--depth", "1", "--head", "32"])
    train.main()
    monkeypatch.setattr(sys, "argv", [*common, "--out", str(tmp_path / "b"), "--init", str(tmp_path / "a"), "--few", "demo=2", "--seed", "1", "--test"])
    train.main()
    m, a = OmniMic.from_run(tmp_path / "b")
    assert (a["width"], a["head"]) == (64, 32) and sum(p.numel() for p in m.parameters()) > 0


def test_rotary_attention_depends_on_distance_only():
    from omnimic.model import rotate

    m = OmniMic(64, 1, heads=1, rope=True)
    a = m._angles([(5, 5)], 27, torch.device("cpu"))
    assert a.shape == (27, 32) and (a[25:] == 0).all()
    q, k = torch.randn(1, 1, 1, 64), torch.randn(1, 1, 1, 64)
    s = lambda i, j: (rotate(q, (a[i : i + 1].cos(), a[i : i + 1].sin())) * rotate(k, (a[j : j + 1].cos(), a[j : j + 1].sin()))).sum().item()
    assert s(0, 6) == pytest.approx(s(12, 18), abs=1e-4) and s(0, 6) != pytest.approx(s(0, 7), abs=1e-4)


def test_tasks_are_shared_fairly_between_gpus():
    from omnimic.train import COST, share_tasks

    tasks, twice, rest = list(COST), {"self", "fill"}, {"instrument", "diff", "sem_kind", "membrane"}
    for gpus in (1, 2, 4):
        groups = share_tasks(tasks, twice, rest, gpus)
        assert sorted(t for g in groups for t in g) == sorted(tasks)
        load = [sum(COST[t] * (2 if t in twice else 0.25 if t in rest else 1) for t in g) for g in groups]
        assert max(load) < 1.25 * sum(load) / gpus
