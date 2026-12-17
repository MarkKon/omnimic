"""Autonomous alignment for challenge 3.8. The scorer calls align(tem, task)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from omnimic import weights
from omnimic.contracts import encode_uint8_robust
from omnimic.data import CTF_CENTER, CTF_SCALE, RONCH_SCALE, Data
from omnimic.evaluate import predict, turn
from omnimic.model import OmniMic

# evaluate.py loads this file by path, without adding its directory to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vendor/scorers/align_3_8"))
from baseline_submission import _move, _signed, _stig


def align(tem, task):
    """Use only the public controls and measurements of the sealed microscope."""
    torch.set_num_threads(2)
    model = OmniMic.from_run(weights.path())[0].eval()
    if task["id"] == "tem-focus-stig":
        focus(tem, task["target"]["df_true_nm"], model)
    elif task["id"] == "corrector-ronch":
        correct(tem, model)
    else:
        raise ValueError(f"Unknown alignment task {task['id']!r}")


def polar(x, y, fold):
    return math.hypot(x, y), math.degrees(math.atan2(y, x)) / fold % (360 / fold)


def apply(tem, k):
    tem.set(defocus_nm=float(k[0]))
    tem.aberrations(
        A1=polar(*k[1:3], 2),
        B2=polar(*k[3:5], 1),
        A2=polar(*k[5:7], 3),
        Cs_um=float(k[7]),
        A3=polar(*k[8:10], 4),
    )


def view(a):
    t = torch.as_tensor(np.asarray(a, dtype=np.float32).copy())[None, None]
    x = torch.nn.functional.interpolate(t, (224, 224), mode="bilinear", align_corners=False)
    return encode_uint8_robust(x[0, 0].numpy())[0]


def read(m, task, views, meta):
    data = Data(".", [], torch.device("cpu"))
    data._put(task, "val", np.stack(views)[None], meta=meta)
    return predict(m, data, task, [0], turns=task == "ctf")["numbers"][0]


def focus(tem, target, model):
    """Use the public signed fit to reach the side of focus the model knows."""
    start = tem.state()["defocus_nm"]
    for offset in (0, -60, 60, -120, 120):
        tem.set(defocus_nm=start + offset)
        df, _, _, ok = _signed(tem)
        if ok:
            _move(tem, -80, df)
            break
    tem.set(fov_nm=20)
    for goal in (-80, target):
        im = view(tem.acquire().arrays["image"])
        meta = {"modality": "TEM", "kV": 200, "pixel_nm": 20 / 224, "dose": None}
        df, x, y = read(model, "ctf", [im], meta) * CTF_SCALE + CTF_CENTER
        _stig(tem, *polar(x, y, 2))
        _move(tem, goal, float(df))


def correct(tem, model):
    tem.set(mode="ronch")
    k = np.zeros(10)

    def probe(off):
        tem.set(defocus_nm=float(k[0] + off))
        return tem.acquire().arrays["pattern"]

    def move(dx):
        k[:] += dx
        apply(tem, k)

    apply(tem, k)
    tune(probe, move, Table(), model)


# Probe coefficients: C1, A1x/y, B2x/y, A2x/y (nm), C3 and A3x/y (um).
LAM = 2.5079e-12  # m, electrons at 200 kV
TERMS = {"C1": [0], "A1": [1, 2], "B2": [3, 4], "A2": [5, 6], "C3": [7], "A3": [8, 9]}
FOLD = np.array([0, 2, 2, 1, 1, 3, 3, 0, 4, 4])
IS_Y = np.array([0, 0, 1, 0, 1, 0, 1, 0, 0, 1], bool)
METRES = np.array([1e-9] * 7 + [1e-6] * 3)


def basis(n_r=24, n_phi=72, ref=30e-3):
    """Phase of one unit of each coefficient on the simulator's scoring grid: (points, 10)."""
    r, phi = np.meshgrid(
        np.arange(1, n_r + 1) / n_r * ref, np.arange(n_phi) / n_phi * 2 * np.pi, indexing="ij"
    )
    r, phi = r.ravel(), phi.ravel()
    radial = [r**2 / 2] * 3 + [r**3] * 2 + [r**3 / 3] * 2 + [r**4 / 4] * 3
    angle = [
        np.ones_like(phi) if f == 0 else (np.sin if y else np.cos)(f * phi)
        for f, y in zip(FOLD, IS_Y)
    ]
    return (
        np.stack([a * b for a, b in zip(radial, angle)], 1) * METRES * 2 * np.pi / LAM / (np.pi / 4)
    )


BASIS = basis()
UNIT = 1 / np.abs(BASIS).max(0)  # how much of each coefficient alone costs one unit of phase error


def phase(x):
    """Largest phase error inside 30 mrad, all aberrations together."""
    return np.abs(np.asarray(x) @ BASIS.T).max(-1)


def ranking(x):
    """Phase error of each aberration alone: what to fix first."""
    return {n: float(np.linalg.norm(np.asarray(x)[i] / UNIT[i])) for n, i in TERMS.items()}


def turn_numbers(x, k, sense, back=False):
    """Coefficients after the picture is turned as in omnimic.evaluate.turn: k % 4 quarter turns, then a left-right flip."""
    x = np.array(x, float)
    for f, (i, j) in ((2, (1, 2)), (1, (3, 4)), (3, (5, 6)), (4, (8, 9))):
        z = x[..., i] + 1j * x[..., j]
        q = np.exp(1j * f * sense * np.pi / 2 * (k % 4))

        def flip(z, fold=f):
            return (-1) ** fold * np.conj(z)  # phi -> pi - phi

        if back:
            z = (flip(z) if k > 3 else z) / q
        else:
            z = flip(z * q) if k > 3 else z * q
        x[..., i], x[..., j] = z.real, z.imag
    return x


PRIOR = np.array(
    [24, 50, 50, 1000, 1000, 1000, 1000, 35, 2.5, 2.5]
)  # spread of misalignments before any image
LIMIT = 29.6  # chi-square with 10 degrees of freedom exceeds this once in 1,000
META = {"modality": "STEM", "kV": None}


def read_turns(model, views, turns=8):
    """The model's raw answers for each of the 8 turned copies of the same three pictures, in nm and um: (turns, 10)."""
    x = torch.as_tensor(np.stack(views))[None]
    stack = np.concatenate([turn(x, k).numpy() for k in range(turns)])
    data = Data(".", [], torch.device("cpu"))
    data._put("ronch", "val", stack, meta=META)
    return predict(model, data, "ronch", np.arange(len(stack)))["numbers"] * RONCH_SCALE


class Table:
    """Offset and spread of the model's readings, by how far the lens is from aligned."""

    def __init__(self, *, turns=False, zero=True):
        self.turns, self.zero = turns, zero
        t = json.loads(Path(__file__).with_name("readings38.json").read_text())
        self.level, self.sense = np.array(t["level"]), t["sense"]
        n = "turned" if self.turns else "single"
        self.offset, self.spread = np.array(t[n]["offset"]), np.array(t[n]["spread"])

    def __call__(self, y):
        x = np.log(np.maximum(phase(y), 1e-3))

        def at(t):
            return np.array([np.interp(x, np.log(self.level), c) for c in t.T])

        return at(self.offset) * self.zero, at(self.spread)

    def read(self, model, views):
        n = 8 if self.turns else 1
        y = read_turns(model, views, n)
        return np.mean([turn_numbers(y[k], k, self.sense, back=True) for k in range(n)], 0)


def expected_phase(var, n=200):
    draw = np.random.default_rng(0).standard_normal((n, 10)) * np.sqrt(var)
    return float(phase(draw).mean())


def tune(probe, move, table, model, log=None, *, rounds=6, stop=0.8, check=True, combine=True):
    """probe(offset nm) -> Ronchigram at the present knobs, move(change of the ten knobs)."""
    var = PRIOR.astype(float) ** 2
    knob = 0.03  # fractional uncertainty introduced by a move
    for i in range(rounds):
        y = table.read(model, [view(probe(off)) for off in (0, 30, -30)])
        offset, spread = table(y)
        y, noise = y - offset, spread**2
        surprise = float((y**2 / (var + noise)).sum())  # we moved to where we expect zero
        if check and i and surprise > LIMIT:
            var = np.maximum(var, y**2)
        gain = var / (var + noise) if combine else np.ones(10)
        x = gain * y
        var = (1 - gain) * var if combine else noise
        move(-x)
        var = var + (knob * x) ** 2
        expect = expected_phase(var)
        if log is not None:
            log.append(
                {
                    "round": i + 1,
                    "reading": y.tolist(),
                    "moved": (-x).tolist(),
                    "phase_by_term": ranking(y),
                    "surprise": surprise,
                    "expected_phase": expect,
                }
            )
        if expect < stop:
            break
