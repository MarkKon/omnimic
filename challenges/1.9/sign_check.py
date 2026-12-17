"""Is any of the 60 TEM cases overfocused? An independent fit of the dark rings, without our model.

    python challenges/1.9/sign_check.py <folder with cases.csv>

The spectrum of an image has dark rings where the lens passes nothing. Spherical aberration shifts them differently
for positive and negative defocus, so the sign can be read. We compare the spectrum with the rings that each lens
setting should give, from a grid over -200 to 200 nm, and keep the best setting on each side of focus.
Writes results/sign-check.csv. The correlation is our own measure, not a score of the challenge.
"""
import csv
import sys
from functools import cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

LAM, CS, N, PIXEL = 0.0250793, 1.2e7, 224, 20 / 22.4  # angstrom: 200 kV, 1.2 mm, 224 pixels over 20 nm
f = np.fft.fftshift(np.fft.fftfreq(N, PIXEL))
KX, KY = np.meshgrid(f, f)
K2 = KX**2 + KY**2
C2, S2 = KX**2 - KY**2, 2 * KX * KY  # k^2 cos(2 phi), k^2 sin(2 phi)
BAND = (K2 > 0.06**2) & (K2 < 0.42**2)
WINDOW = np.hanning(N)[:, None] * np.hanning(N)


def flat(a):
    """Keep the rings, remove the slow background."""
    w = gaussian_filter(BAND.astype(float), 12) + 1e-9
    return a - gaussian_filter(np.where(BAND, a, 0), 12) / w


def spectrum(x):
    x = (x - x.mean()) / x.std()
    p = np.log(np.abs(np.fft.fftshift(np.fft.fft2(x * WINDOW))) ** 2 + 1e-3)
    lo, hi = np.percentile(p[BAND], [2, 98])  # gold reflections would dominate otherwise
    v = flat(gaussian_filter(np.clip(p, lo, hi), 0.8))[BAND]
    return (v - v.mean()) / v.std()


def rings(defocus, ax, ay):
    """log |sin chi|^2, with chi as in TEM-view and all lengths in nm."""
    chi = np.pi * LAM * 10 * (defocus * K2 + ax * C2 + ay * S2) + np.pi / 2 * CS * LAM**3 * K2**2
    return np.log(np.sin(chi) ** 2 + 0.05)


def match(v, p):
    m = flat(rings(*p))[BAND]
    return float((v * (m - m.mean())).mean() / m.std())


@cache
def grid(side):
    """All starts on this side of focus and their rings, computed once."""
    p = [(side * d, a * np.cos(2 * np.radians(t)), a * np.sin(2 * np.radians(t)))
         for d in np.arange(5, 201, 5) for a in (0, 7, 14, 21, 28, 35, 42) for t in (np.arange(0, 180, 15) if a else (0,))]
    m = np.stack([flat(rings(*q))[BAND] for q in p]).astype(np.float32)
    m -= m.mean(1, keepdims=True)
    return p, m / m.std(1, keepdims=True) / m.shape[1]


def best(v, side):
    """Best setting with this sign of defocus: grid, then refinement of the eight best starts."""
    starts, m = grid(side)
    first = m @ v.astype(np.float32)
    out = []
    for p in (starts[i] for i in np.argsort(-first)[:8]):
        r = minimize(lambda q: -match(v, q) if side * q[0] > 0 else 1, p, method="Nelder-Mead", 
                     options={"xatol": 0.05, "fatol": 1e-5, "initial_simplex": np.array(p) + np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 3]])})
        out.append((-r.fun, *r.x))
    return max(out)


def read(x):
    v = spectrum(np.asarray(x, float))
    return best(v, -1), best(v, 1)


def self_test():
    """Would we notice a positive defocus? Random thin specimens seen through a known lens, at 50 counts per pixel."""
    rng, right, n = np.random.default_rng(0), 0, 0
    for d in (-140, -100, -60, -25, 25, 60, 100, 140):
        for a in (2, 15, 35):
            t = rng.uniform(0, np.pi)
            chi = np.pi * LAM * 10 * (d * K2 + a * np.cos(2 * t) * C2 + a * np.sin(2 * t) * S2) + np.pi / 2 * CS * LAM**3 * K2**2
            wave = np.fft.fftshift(np.fft.fft2(np.exp(0.15j * rng.normal(size=(N, N))))) * np.exp(-1j * chi - (K2 / 0.4**2) ** 2)
            (m, *_), (mp, *_) = read(rng.poisson(50 * np.abs(np.fft.ifft2(np.fft.ifftshift(wave))) ** 2))
            right += (mp > m) == (d > 0)
            n += 1
    print(f"Self-test: {right} of {n} signs right, half of them positive.", flush=True)


def main(root):
    here = Path(__file__).resolve().parent
    ours = {r["case"]: r for r in csv.DictReader((here / "results/predictions.csv").open())}
    rows = []
    for c in csv.DictReader((root / "cases.csv").open()):
        if c["part"] != "ctf":
            continue
        (m, d, *_), (mp, dp, *_) = read(np.load(root / c["file"])["image"])
        told = float(ours[c["case"]]["defocus_nm"])
        rows.append([c["case"], c["counts_per_px"], round(told, 2), round(d, 2), round(m, 4), round(dp, 2), round(mp, 4), "negative" if m > mp else "POSITIVE"])
        print(*rows[-1], flush=True)
    with (here / "results/sign-check.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "counts_per_px", "omnimic_defocus_nm", "fit_negative_nm", "match_negative", "fit_positive_nm", "match_positive", "better_sign"])
        w.writerows(rows)
    diff = np.array([abs(r[2] - r[3]) for r in rows])
    print(f"{sum(r[-1] == 'POSITIVE' for r in rows)} of {len(rows)} fit better with positive defocus.",
          f"Smallest lead of negative over positive: {min(r[4] - r[6] for r in rows):.3f}.",
          f"Our model and this fit differ by {np.median(diff):.2f} nm (median), {diff.max():.2f} nm at most.")


if __name__ == "__main__":
    self_test()
    main(Path(sys.argv[1]))
