"""Challenge 3.7, track A: recover the hidden profile of a simulated microscope from the images it recorded.

The official input is a fixed set of 7 images from one secret instrument ("mystery-A"), not an interactive session.
We draw random instruments from the published allowed ranges and record 5 of those 7 views with the same settings and
the same specimen area: gold on carbon at -150, -90 and -30 nm, gold diffraction (log), and HAADF-STEM of SrTiO3.

prepare() needs TEM-view (TEMVIEW_ROOT), node on PATH, and the hackathon kit (HACKATHON_KIT = a clone of
Advanced-EM/TEM-view-hackathon-2026). test.npz holds the one official instrument. Its answer is secret, so the test
score only measures agreement with our own fit (MYSTERY_FIT). export_profile() gives the values to submit.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from omnimic.contracts import encode_uint8_robust

# name -> (lowest, highest, tolerance): the ranges in mystery-A/README.json and the tolerances in score_profile.py
RANGES = {
    "CsUnc": (0.8, 2.8, 0.05), "Cc": (1.0, 3.0, 0.15), "dE": (0.3, 1.2, 0.08), "convTEM": (0.03, 0.15, 0.015),
    "magCal": (0.92, 1.08, 0.005), "camLCal": (0.9, 1.1, 0.005), "ellip": (0.0, 0.04, 0.003),
    "ellipAng": (-90.0, 90.0, 5.0), "sourceSize": (0.4, 1.5, 0.1), "scanAspect": (0.95, 1.05, 0.005),
    "scanShear": (-3.0, 3.0, 0.3),
}
PLAIN = [k for k in RANGES if not k.startswith("ellip")]
LO, HI, TOL = (np.array([r[i] for r in RANGES.values()]) for i in range(3))
E_STD = 0.04 / np.sqrt(6)  # rms of ellip * cos(2 angle) over the allowed range
DEFOCUS = (-150.0, -90.0, -30.0)
COUNTS = 200.0  # mean electrons per pixel, as in the official files

# Our own fit of the simulator to the 7 official images (correlation 0.98 TEM, 0.98 diffraction, 0.996 STEM), in the
# order of RANGES. NOT the secret answer; Cc and dE are weakly determined, because TEM contrast depends on their product.
MYSTERY_FIT = (2.3267, 1.6566, 0.6647, 0.1064, 0.9687, 1.047, 0.0338, 24.09, 0.8465, 1.0397, -0.6859)

SPEC = {
    "meta": {"modality": "TEM", "pixel_nm": 20 / 224, "kV": 200.0, "dose": None},  # nominal, of the TEM views
    "view": "image",
    "spectrum": True,  # focus rings and crystal spots are plain to see there
    "known": [],
    "ask": [f"instrument_{k}" for k in PLAIN] + ["instrument_ellip_cos", "instrument_ellip_sin"],
    "classes": {},
    "maps": {},
    "dihedral": False,
    "main": "instrument_score",
    "higher": True,
    "baseline": 65.8,  # ridge regression on log power spectra and the diffraction pattern, on val; constant prediction: 12.3
}


def encode(p: np.ndarray) -> np.ndarray:
    """Real units (N, 11), in the order of RANGES -> scaled targets. The ellipse axis becomes a vector, so it never jumps."""
    i = [list(RANGES).index(k) for k in PLAIN]
    z = (p[:, i] - (LO[i] + HI[i]) / 2) / ((HI[i] - LO[i]) / np.sqrt(12))
    e, a = p[:, list(RANGES).index("ellip")], np.radians(2 * p[:, list(RANGES).index("ellipAng")])
    return np.c_[z, e * np.cos(a) / E_STD, e * np.sin(a) / E_STD].astype(np.float32)


def decode(y: np.ndarray) -> np.ndarray:
    i = [list(RANGES).index(k) for k in PLAIN]
    p = np.empty((len(y), len(RANGES)))
    p[:, i] = y[:, :-2] * ((HI[i] - LO[i]) / np.sqrt(12)) + (LO[i] + HI[i]) / 2
    p[:, list(RANGES).index("ellip")] = np.hypot(y[:, -2], y[:, -1]) * E_STD
    p[:, list(RANGES).index("ellipAng")] = np.degrees(np.arctan2(y[:, -1], y[:, -2])) / 2
    return np.clip(p, LO, HI)


def export_profile(pred: dict) -> dict:
    """Predictions for test.npz -> the fitted fields of the profile JSON to submit."""
    return dict(zip(RANGES, decode(pred["y"])[0].round(5).tolist()))


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    """The official formula (score_profile.py) per instrument, averaged over many instruments instead of one."""
    p, t = decode(pred["y"]), d["params"]
    err = p - t
    j, e = list(RANGES).index("ellipAng"), list(RANGES).index("ellip")
    err[:, j] = (err[:, j] + 90) % 180 - 90
    s = 100 * np.exp(-np.abs(err) / TOL)
    w = np.ones_like(s)
    w[:, j] = np.minimum(1, t[:, e] / 0.01)
    total = (s * w).sum(1) / w.sum(1)
    parts = (s * w).sum(0) / w.sum(0)
    return {"instrument_score": float(total.mean()), **{f"instrument_{k}": float(v) for k, v in zip(RANGES, parts)}}, 100 - total


def _pack(tem: list, diff: np.ndarray, stem: np.ndarray) -> np.ndarray:
    logd = np.log1p(diff[16:240, 16:240])  # the direct beam stays at the centre; keeps k up to 0.77 1/A
    return np.stack([encode_uint8_robust(v)[0] for v in [*tem, logd, stem]])


def _render(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    import temview_kit as tk

    seed, n = job
    rng = np.random.default_rng(seed)
    t = tk.connect()
    base = t.profile()
    params = rng.uniform(LO, HI, (n, len(RANGES)))
    shot = lambda im: rng.poisson(np.clip(im, 0, None) * (COUNTS / im.mean())).astype(np.float64)
    xs = []
    for p in params:
        t.set_profile({**base, **dict(zip(RANGES, p.tolist()))})
        t.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
        tem = []
        for df in DEFOCUS:
            t.set(defocus_nm=df)
            tem.append(shot(t.acquire()["image"].astype(np.float64)))
        t.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000)
        diff = shot(t.acquire()["pattern"].astype(np.float64))
        t.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, convergence_mrad=22, detector="haadf")
        xs.append(_pack(tem, diff, shot(t.acquire()["image"].astype(np.float64))))
    t.close()
    return np.stack(xs), params


def prepare(out: Path, n_train: int = 11000, n_val: int = 600, chunk: int = 50) -> None:
    kit = Path(os.environ["HACKATHON_KIT"])
    sys.path.insert(0, str(kit / "kit"))
    import temview_kit as tk

    tk.connect().close()  # patches the simulator copy once, before the workers start
    out.mkdir(parents=True, exist_ok=True)
    m = kit / "challenges/01-twin-vs-reality/data/mystery-A"
    tem = np.load(m / "tem_focal_series.npz")
    keep = [int(np.flatnonzero(tem["defocus_nm_nominal"] == v)[0]) for v in DEFOCUS]
    x = _pack(list(tem["images"][keep]), np.load(m / "diffraction_au.npz")["pattern"], np.load(m / "stem_haadf_sto.npz")["image"])
    p = np.array([MYSTERY_FIT])
    np.savez(out / "test.npz", x=x[None], y=encode(p), params=p)
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for split, n, seed in (("val", n_val, 9_000_000), ("train", n_train, 1_000_000)):
            parts = list(ex.map(_render, [(seed + i, chunk) for i in range(n // chunk)]))
            p = np.concatenate([q for _, q in parts])
            np.savez(out / f"{split}.npz", x=np.concatenate([q for q, _ in parts]), y=encode(p), params=p)
            print(split, len(p), flush=True)
