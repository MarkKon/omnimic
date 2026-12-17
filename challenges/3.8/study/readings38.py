"""How does the model misread the lenses? Truth against readings in the simulator, for challenge 3.8.

collect SEEDS OUT   development seeds only. States: the start, and random leftovers of 0 to 16 units of phase error.
                    Conditions: standard; another carbon film (FILM2 = a copy of TEM-view with its own film); noise.
fit FILES...        writes readings38.json (from the standard condition only) and prints what was found.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

from omnimic import weights

here = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(here), str(here.parents[1] / "vendor")]


SIZES = [0, 0.5, 0.5, 1, 1, 2, 4, 8, 16]
LEVEL = [0.7, 2, 6, 18, 80]  # centres of the table, in phase error
NOISE = [int(n) for n in os.getenv("NOISE", "30 5").split()]  # mean electrons per pixel


def collect(seeds, out):
    import temview_kit
    from submission import UNIT, apply, phase, read_turns, view

    from omnimic.model import OmniMic

    model = OmniMic.from_run(weights.path())[0].eval()
    os.environ["TEMVIEW_ROOT"] = str(weights.temview())
    rows = []
    for film in ["standard", "film2"] if os.getenv("FILM2") else ["standard"]:
        if film == "film2":
            os.environ["TEMVIEW_ROOT"] = os.environ["FILM2"]
        m = temview_kit.connect()
        for seed in seeds:
            rng = np.random.default_rng(seed)
            m.set(kV=200)
            m.challenge("corrector-ronch", seed=seed)
            h = m.reveal()["hidden"]["mis"]
            h = np.array([h["df"], *h["A1"], *h["B2"], *h["A2"], h["C3"], *h["A3"]])
            m.set(mode="ronch")
            for size in [None, *SIZES]:
                x = h if size is None else rng.normal(size=10) * UNIT
                if size is not None:
                    x = x * size / phase(x)
                k = x - h
                apply(m, k)
                raw = []
                for off in (0, 30, -30):
                    m.set(defocus_nm=float(k[0] + off))
                    raw.append(np.asarray(m.acquire().arrays["pattern"], np.float32))
                for n in [0] + (NOISE if film == "standard" else []):
                    p = [
                        rng.poisson(a * n / a[a > 0].mean()).astype(np.float32) if n else a
                        for a in raw
                    ]
                    y = read_turns(model, [view(a) for a in p])
                    rows.append(
                        {
                            "seed": seed,
                            "film": film,
                            "noise": n,
                            "size": size,
                            "true": x.tolist(),
                            "read": y.tolist(),
                        }
                    )
            m.end_challenge()
            print(film, seed, len(rows), flush=True)
            Path(out).write_text(json.dumps(rows))
        m.close()


def fit(files):
    from submission import TERMS, UNIT, phase, turn_numbers

    rows = [r for f in files for r in json.loads(Path(f).read_text())]
    true, read = np.array([r["true"] for r in rows]), np.array([r["read"] for r in rows])
    ok = np.array([r["film"] == "standard" and r["noise"] == 0 for r in rows])
    back = {
        s: np.stack([turn_numbers(read[:, k], k, s, back=True) for k in range(8)], 1)
        for s in (1, -1)
    }
    small = ok & (phase(true) < 10)
    cost = {s: float((np.abs(b[small] - true[small, None]) / UNIT).mean()) for s, b in back.items()}
    sense = -1  # from the phase formula, checked on turned phase pictures; the data should agree
    print(
        "mean error per term when turned back with either sense:",
        cost,
        "| unturned:",
        float((np.abs(read[small, 0] - true[small]) / UNIT).mean()),
    )
    table = {"level": LEVEL, "sense": sense}
    for name, est in (("single", read[:, 0]), ("turned", back[sense].mean(1))):
        err, lev = est - true, np.log(np.maximum(phase(est), 1e-3))
        offset, spread = [], []
        for c in LEVEL:
            w = np.exp(-((lev - np.log(c)) ** 2) / (2 * 0.6**2)) * ok
            w /= w.sum()
            off = w @ err
            offset.append((off if c < 30 else 0 * off).tolist())
            spread.append(np.sqrt(w @ (err - off) ** 2).tolist())
        table[name] = {"offset": offset, "spread": spread}
        print(f"\n{name}: offset and spread in phase units")
        for c, o, s in zip(LEVEL, offset, spread):
            print(
                f"  level {c:5}",
                {
                    n: (
                        round(float(np.linalg.norm(np.array(o)[i] / UNIT[i])), 2),
                        round(float(np.linalg.norm(np.array(s)[i] / UNIT[i])), 2),
                    )
                    for n, i in TERMS.items()
                },
            )
        for film, n in sorted({(r["film"], r["noise"]) for r in rows}):
            s = np.array([r["film"] == film and r["noise"] == n for r in rows])
            print(
                "  ",
                film,
                n,
                "phase error of the reading, by true size:",
                {
                    str(z): round(
                        float(phase(err[s & np.array([r["size"] == z for r in rows])]).mean()), 2
                    )
                    for z in [None, 0, 0.5, 1, 2, 4, 8, 16]
                },
            )
    Path("readings38.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        a, b = map(int, sys.argv[2].split("-"))
        collect(range(a, b + 1), sys.argv[3])
    else:
        fit(sys.argv[2:])
