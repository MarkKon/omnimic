"""Challenge 3.8 corrector: which step of the physics helps, and when does it break? SEEDS OUT

Truth is used for reporting only.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

from omnimic import weights

here = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(here), str(here.parents[1] / "vendor")]

import temview_kit
from submission import Table, apply, tune

from omnimic.model import OmniMic

OLD = {"ZERO": 0, "COMBINE": 0, "CHECK": 0}
METHODS = {
    "repeat, 2 rounds": OLD | {"ROUNDS": 2},
    "repeat, 3 rounds": OLD | {"ROUNDS": 3},
    "+ zero, 3 rounds": {"COMBINE": 0, "CHECK": 0, "ROUNDS": 3},
    "+ combine, 3 rounds": {"CHECK": 0, "ROUNDS": 3},
    "+ turns, 3 rounds": {"CHECK": 0, "ROUNDS": 3, "TURNS": 1},
    "+ turns, 4 rounds": {"ROUNDS": 4, "TURNS": 1},
    "combine, 4 rounds": {"ROUNDS": 4},
    "combine, 5 rounds": {"ROUNDS": 5},
    "combine, stop": {"ROUNDS": 6, "STOP": float(os.getenv("STOP_AT", "0.8"))},
}
STRESS = ["repeat, 2 rounds", "repeat, 3 rounds", "combine, 4 rounds", "combine, stop"]
CONDITIONS = {
    "standard": {},
    "knobs 5%": {"knob": 0.05},
    "knobs 10%": {"knob": 0.1},
    "30 e/px": {"noise": 30},
    "5 e/px": {"noise": 5},
    "other film": {"film": True},
}

if os.getenv("FINAL"):  # the frozen comparison on new seeds
    METHODS = {
        k: METHODS[k]
        for k in ("repeat, 2 rounds", "repeat, 3 rounds", "+ zero, 3 rounds", "combine, stop")
    }
    STRESS = list(METHODS)
    CONDITIONS = {k: CONDITIONS[k] for k in ("standard", "knobs 10%")}


def episode(m, model, seed, cond, c, name, env):
    rng = np.random.default_rng(seed)
    slip = 1 + c.get("knob", 0) * rng.normal(size=10)
    m.set(kV=200)
    m.challenge("corrector-ronch", seed=seed)
    m.set(mode="ronch")
    k = np.zeros(10)

    def probe(off):
        m.set(defocus_nm=float(k[0] + off))
        a = np.asarray(m.acquire().arrays["pattern"], np.float32)
        if c.get("noise"):
            a = rng.poisson(a * c["noise"] / a[a > 0].mean()).astype(np.float32)
        return a

    state = []

    def move(dx):
        k[:] += dx * slip
        apply(m, k)
        s = m.score()
        state.append({q: s[q] for q in ("score", "phase_error", "flat_mrad")})

    settings = {"stop": 0} | {k.lower(): v for k, v in env.items()}
    table = Table(turns=settings.pop("turns", False), zero=settings.pop("zero", True))
    log = []
    apply(m, k)
    start = m.score()
    tune(probe, move, table, model, log, **settings)
    s = m.score()
    return {
        "seed": seed,
        "condition": cond,
        "method": name,
        "images": 3 * len(log),
        "start": start,
        **s,
        "states": state,
        "log": log,
    }


def main(seeds, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = OmniMic.from_run(weights.path())[0].eval()
    rows, home = [], str(weights.temview())
    for film in (False, True):
        if film and not os.getenv("FILM2"):
            continue
        os.environ["TEMVIEW_ROOT"] = os.environ["FILM2"] if film else home
        m = temview_kit.connect()
        for seed in seeds:
            for cond, c in CONDITIONS.items():
                if c.get("film", False) != film:
                    continue
                for name, env in METHODS.items():
                    if cond != "standard" and name not in STRESS:
                        continue
                    rows.append(episode(m, model, seed, cond, c, name, env))
                    m.end_challenge()
            (out / f"study-{seeds[0]}.json").write_text(json.dumps(rows, default=float))
            print(seed, film, len(rows), flush=True)
        m.close()


if __name__ == "__main__":
    a, b = map(int, sys.argv[1].split("-"))
    main(range(a, b + 1), sys.argv[2])
