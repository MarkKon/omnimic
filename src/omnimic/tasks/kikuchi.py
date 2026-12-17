"""Challenge 1.28: a convergent-beam Kikuchi pattern -> how far to tilt alpha and beta to reach the [110] zone axis.

Training data are simulated (kinematic discs, deficiency lines and Kikuchi bands of AlGaAs). test.npz holds the real FluCam
images. Geometry, fitted once to the real images: with a = tilt - zone tilt, the pole sits at
disc centre + px_per_deg * (a_beta * (cos r, -sin r) + a_alpha * (sin r, cos r)) in (x right, y down).
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPEC = {
    "meta": {"modality": "TEM", "kV": lambda d: 200 + 100 * d["known"][:, 0]},
    "view": "diffraction",
    "known": ["_kV", "kikuchi_rot_cos", "kikuchi_rot_sin", "kikuchi_px_per_deg"],
    "ask": ["kikuchi_alpha", "kikuchi_beta"],  # tilt corrections (zone axis minus present tilt) / 3 degrees
    "classes": {},
    "maps": {},
    "dihedral": False,
    "main": "kikuchi_tilt_err_deg",  # mean length of the (alpha, beta) error
    "higher": False,
    "baseline": 2.29,  # template matching against the training images
}
N, SCALE = 256, 3.0
ZONE = (-3.08, 2.88)  # the on-axis tilt at which the authors took their atomic-resolution image
# Pole minus disc centre read by eye from the known images (pixels, about +-5), keyed by the file-name tilt. Several file
# names disagree with it (e.g. "+075 +214" looks like alpha = -0.75), so test.npz keeps both and flags the good series.
EYE = {(75, 214): (-13, 41), (134, 202): (-34, 50), (-77, 288): (11, 41), (-82, 329): (51, 30), (-162, 202): (-51, -17),
       (-185, 288): (0, 18), (-267, 183): (0, 0), (-308, 288): (0, 0), (-387, 288): (-2, -29), (-518, 329): (36, -63),
       (-791, 288): (-17, -113), (-791, 302): (3, -113), (-791, 329): (10, -113), (-526, 288): (-4, -61)}  # fmt: skip
ROT, PX_PER_DEG = 10.5, 22.0  # camera against holder; disc radius 31 px = 24.46 mrad


def axes(rot_deg: float) -> np.ndarray:
    """Rows: image direction (x, y) in which the pole moves for +alpha and for +beta."""
    c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    return np.array([[s, c], [c, -s]])


def known(kv: float, rot: float, px: float) -> list[float]:
    return [(kv - 200) / 100, np.cos(np.radians(rot)), np.sin(np.radians(rot)), (px - 22) / 6]


def encode(counts: np.ndarray) -> np.ndarray:
    from omnimic.contracts import encode_diffraction

    return encode_diffraction(counts - np.percentile(counts, 1) + 30)


def reflections(a0: float, al: float, b_iso: float) -> tuple[np.ndarray, np.ndarray]:
    """g vectors (1/A) with z along [110], and |F|^2 relative to the strongest. Zincblende, screened-Coulomb atoms."""
    h = np.stack(np.meshgrid(*[np.arange(-19, 20)] * 3, indexing="ij"), -1).reshape(-1, 3)
    h = h[(h % 2 == h[:, :1] % 2).all(1) & (h != 0).any(1)]
    h = h[np.linalg.norm(h, axis=1) / a0 < 3.3]
    q2 = (h**2).sum(1) / a0**2
    f = lambda z: z / (q2 + (z ** (1 / 3) / (2 * np.pi * 0.4685)) ** 2)
    amp = (1 - al) * f(31) + al * f(13) + f(33) * np.exp(0.5j * np.pi * h.sum(1))
    inten = np.abs(amp) ** 2 * np.exp(-b_iso * q2 / 2)
    basis = np.array([[1, -1, 0], [0, 0, 1], [1, 1, 0]]) / np.array([[2**0.5], [1], [2**0.5]])
    return h @ basis.T / a0, inten / inten.max()


def simulate(seed: int) -> tuple[np.ndarray, list[float], np.ndarray]:
    from scipy.ndimage import gaussian_filter

    r = np.random.default_rng(seed)
    kv = 300.0 if r.random() < 0.7 else float(r.choice([80, 120, 200]))
    lam = 12.2643 / np.sqrt(kv * 1e3 * (1 + 0.978476e-6 * kv * 1e3))
    px, rot = r.uniform(16, 30), (r.normal(ROT, 4) if r.random() < 0.5 else r.uniform(-180, 180))
    conv = np.radians(1) * r.uniform(0.7, 1.7)
    rad = 6.5 * np.sqrt(r.random()) if r.random() < 0.8 else 1.5 * r.random()  # off-axis angle, degrees
    phi = r.uniform(0, 2 * np.pi)
    tilt = rad * np.array([np.sin(phi), np.cos(phi)])  # present minus zone tilt (alpha, beta)
    pole = np.radians(tilt @ axes(rot))  # image plane, radians
    g, inten = reflections(r.uniform(5.65, 5.662), r.uniform(0, 0.4), r.uniform(0.5, 1.2))
    az = r.uniform(0, 2 * np.pi)
    g[:, :2] = g[:, :2] @ np.array([[np.cos(az), -np.sin(az)], [np.sin(az), np.cos(az)]])
    # Incident direction p (angles from the optic axis). Elastic: s = -(g.p' + g^2 lam/2 - gz) with p' = p - pole.
    cen = N / 2 + r.normal(0, 4, 2) + [1, 4]
    yy, xx = np.mgrid[:N, :N]
    ang = np.radians(np.stack([xx - cen[0], yy - cen[1]], -1) / px)
    g2, gt = (g**2).sum(1), np.linalg.norm(g[:, :2], axis=1)
    c = g[:, 2] + g[:, :2] @ pole - g2 * lam / 2  # s(p) = c - g.p
    width = 1 / r.uniform(250, 1200)  # 1 / effective thickness, 1/A
    discs, loss = np.zeros((N, N)), np.zeros((N, N))
    direct = np.linalg.norm(ang, axis=-1) < conv
    py, pxx = np.nonzero(direct)
    p = ang[direct]
    for i in np.flatnonzero((np.abs(c) < gt * conv + 2 * width) & (inten > 1e-4)):
        rock = 1 / (1 + ((c[i] - p @ g[i, :2]) / width) ** 2)
        strength = inten[i] / (inten[i] + 0.03)  # strong reflections saturate (dynamical)
        loss[py, pxx] += 0.5 * strength * rock
        sh = np.round(np.degrees(g[i, :2] * lam) * px).astype(int)
        y, x = py + sh[1], pxx + sh[0]
        ok = (y >= 0) & (y < N) & (x >= 0) & (x < N)
        discs[y[ok], x[ok]] += strength * rock[ok]
    bands, half = np.zeros((N // 2, N // 2)), ang[::2, ::2]
    for i in np.argsort(-inten)[:160]:  # both signs of g are in the list, each gives one band edge
        if g[i, 2] ** 2 > 1e-9 and r.random() < 0.5:
            continue
        s = (np.abs(half @ g[i, :2] - g[i, :2] @ pole - g[i, 2]) - g2[i] * lam / 2) / (gt[i] + 1e-9)
        soft = np.radians(r.uniform(0.05, 0.12))
        bands += np.sqrt(inten[i]) * (1 / (1 + np.exp(np.clip(s / soft, -50, 50))) - 0.3 * np.exp(-((s / soft) ** 2)))
    bands = bands.repeat(2, 0).repeat(2, 1)
    bands = (bands - bands.mean()) / (bands.std() + 1e-9)
    rr = np.linalg.norm(ang, axis=-1) / conv
    tds = np.exp(-rr / r.uniform(0.8, 1.8)) * np.exp(r.uniform(0.15, 0.4) * np.clip(bands, -2.5, 2.5))
    spread = np.exp(-((rr / r.uniform(1.2, 3)) ** 2))
    img = (
        direct * r.uniform(0.6, 1.5) * np.exp(-loss)
        + r.uniform(0.05, 0.4) * discs * spread
        + r.uniform(0.05, 0.3) * tds
    )
    if r.random() < 0.35:  # the annular detector cuts everything beyond 1.65 disc radii
        img *= np.linalg.norm(ang - np.radians(r.normal(0, 1.5, 2) / px), axis=-1) < conv * r.uniform(1.5, 2)
    img = gaussian_filter(img, r.uniform(0.6, 1.5)) * 10 ** r.uniform(3.3, 4.7)
    img = r.poisson(img) + r.normal(0, r.uniform(5, 20), img.shape)
    return encode(img), known(kv, rot, px), -tilt


def template_match(x: np.ndarray, k: np.ndarray, train: dict) -> np.ndarray:
    """Baseline: the pole position (pixels) of the 5 most similar training images, turned into tilt corrections (deg)."""

    def small(a):
        a = a[:, 0].reshape(-1, 32, 8, 32, 8).mean((2, 4), dtype=np.float32).reshape(-1, 1024)
        a = a - a.mean(1, keepdims=True)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    def frame(k):  # (alpha, beta) in degrees -> pixels in the image
        return np.stack([np.stack([k[:, 2], k[:, 1]], 1), np.stack([k[:, 1], -k[:, 2]], 1)], 1) * (
            k[:, 3:, None] * 6 + 22
        )

    pole = np.einsum("ni,nij->nj", train["deg"], frame(train["known"]))
    top = np.argsort(-small(x) @ small(train["x"]).T, 1)[:, :5]
    return np.einsum("nij,nj->ni", np.linalg.inv(frame(k).transpose(0, 2, 1)), pole[top].mean(1))


def real(raw: Path) -> dict:
    """The 20 known FluCam images (labels from the file names) and the two 'unknown' ones (no label)."""
    import tifffile

    x, tilt, name = [], [], []
    for f in sorted(raw.rglob("FluCam*.tif")):
        a = tifffile.imread(f).astype(float)
        a = a[120:376, 128:384]
        x.append(encode(a))
        t = re.findall(r"[+-]\d{3}", f.stem)
        tilt.append([int(v) / 100 for v in t] if len(t) == 2 else [np.nan, np.nan])
        name.append(f.stem)
    eye = [EYE.get((round(a * 100), round(b * 100)), (np.nan, np.nan)) if not np.isnan(a) else (np.nan, np.nan) for a, b in tilt]
    eye = -np.array(eye) @ axes(ROT).T / PX_PER_DEG
    corr = np.array(ZONE) - np.array(tilt)
    return pack(x, [known(300, ROT, PX_PER_DEG)] * len(x), corr) | {
        "name": np.array(name),
        "deg_eye": eye.astype(np.float32),
        "consistent": np.abs(np.array(tilt)[:, 1] - ZONE[1]) < 0.01,
    }


def pack(x, k, corr) -> dict:
    corr = np.asarray(corr, np.float32)
    return {"x": np.stack(x)[:, None], "known": np.array(k, np.float32), "y": corr / SCALE, "deg": corr}


def prepare(out: Path) -> None:
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as ex:
        for split, n, first in (("train", 30000, 10**6), ("val", 1000, 0)):
            np.savez(out / f"{split}.npz", **pack(*zip(*ex.map(simulate, range(first, first + n), chunksize=50))))
    np.savez(out / "test.npz", **real(out.parents[1] / "prep/kikuchi/raw"))


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    diff = pred["y"] * SCALE - d["deg"]
    err = np.linalg.norm(diff, axis=1)
    m = {"kikuchi_tilt_err_deg": float(np.nanmean(err)), "kikuchi_median_err_deg": float(np.nanmedian(err))}
    m |= {f"kikuchi_{n}_mae_deg": float(np.nanmean(np.abs(diff[:, i]))) for i, n in enumerate(("alpha", "beta"))}
    if (
        "deg_eye" in d
    ):  # real images: error against the pole seen in the image, and on the file names that agree with it
        m["kikuchi_real_pole_err_deg"] = float(np.nanmean(np.linalg.norm(pred["y"] * SCALE - d["deg_eye"], axis=1)))
        m["kikuchi_real_consistent_err_deg"] = float(err[d["consistent"]].mean())
    return m, err
