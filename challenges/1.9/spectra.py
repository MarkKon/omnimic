"""Pictures for the film and the report: four public images, their spectra, and the dark rings that follow from our answers.

    python challenges/1.9/spectra.py <folder with cases.csv>

Writes film/assets/<case>-{image,spectrum,rings}.png. The rings are calculated only from results/predictions.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sign_check import CS, LAM, PIXEL, WINDOW

CASES = ["ctf-047", "ctf-055", "ctf-056", "ctf-005"]  # near focus, far from focus, astigmatic, astigmatic at 50 counts
KMAX, SIZE, LINE = 0.42, 720, 2.6  # 1/angstrom at the edge, pixels, half line width
here = Path(__file__).resolve().parent
out = here / "film/assets"


def gray(a, lo=0.5, hi=99.5):
    lo, hi = np.percentile(a, [lo, hi])
    return np.uint8(np.clip((a - lo) / (hi - lo), 0, 1) * 255)


def main(root):
    told = {r["case"]: r for r in csv.DictReader((here / "results/predictions.csv").open())}
    x = (np.arange(SIZE) + 0.5) / SIZE * 2 * KMAX - KMAX
    kx, ky = np.meshgrid(x, x)
    k2 = kx**2 + ky**2
    for case in CASES:
        a = np.load(root / f"ctf/{case}.npz")["image"].astype(float)
        Image.fromarray(gray(a[56:168, 56:168])).resize((448, 448), Image.BICUBIC).save(out / f"{case}-image.png")  # centre, 10 nm
        n = 896  # zero padding makes the spectrum smooth
        p = np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) / a.std() * WINDOW, (n, n)))) ** 2
        p = np.log(gaussian_filter(p, 3.5) + 1e-3)
        h = round(KMAX * n * PIXEL)
        p = p[n // 2 - h : n // 2 + h + 1, n // 2 - h : n // 2 + h + 1]
        Image.fromarray(gray(p, 3, 99)).resize((SIZE, SIZE), Image.BICUBIC).save(out / f"{case}-spectrum.png")
        d, amp, t = (float(told[case][k]) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg"))
        c = d + amp * np.cos(2 * (np.arctan2(ky, kx) - np.radians(t)))
        chi = np.pi * LAM * 10 * c * k2 + np.pi / 2 * CS * LAM**3 * k2**2
        slope = np.hypot(*np.gradient(chi)) + 1e-9
        line = np.exp(-((np.abs(np.sin(chi)) / slope / LINE) ** 4)) * (k2 > 0.06**2) * (k2 < 0.41**2) * (slope > 0.004)
        mint = np.zeros((SIZE, SIZE, 4), np.uint8)
        mint[..., :3], mint[..., 3] = (100, 255, 203), np.uint8(line * 255)
        Image.fromarray(mint).save(out / f"{case}-rings.png", optimize=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
