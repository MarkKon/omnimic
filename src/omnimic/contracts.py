"""Conventions shared by data, model and evaluation.

Flow time: t=0 is noise, t=1 is data, velocity = x1 - x0.
Masks: `obs` is 1 where a pixel was measured, 0 where it is missing (the challenges use True = missing).
Images are stored as uint8 after a percentile clip. Standardising undoes any scale and offset, so the stored
(lo, scale) pair is never needed for training.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def encode_uint8_robust(img: np.ndarray, p_lo: float = 0.5, p_hi: float = 99.5) -> tuple[np.ndarray, float, float]:
    """Clip to percentiles of the finite pixels and quantise. No absolute floor, so 1e-11 m PFM images survive."""
    arr = np.asarray(img, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8), 0.0, 1.0
    lo, hi = (float(v) for v in np.percentile(finite, [p_lo, p_hi]))
    scale = hi - lo if hi > lo else 1.0
    q = np.nan_to_num(np.clip((arr - lo) / scale, 0.0, 1.0), nan=0.0)
    return np.round(q * 255.0).astype(np.uint8), lo, scale


def encode_diffraction(raw: np.ndarray) -> np.ndarray:
    """Raw diffraction counts -> uint8. The stored shards are already log1p, so they skip this log."""
    return encode_uint8_robust(np.log1p(np.clip(np.asarray(raw, dtype=np.float64), 0.0, None)))[0]


def standardize(x: torch.Tensor, obs: torch.Tensor | None = None) -> torch.Tensor:
    """Zero mean, unit variance per image, from measured pixels only. Missing pixels are scaled, not clipped."""
    x = x.float()
    if obs is None:
        mean = x.mean((-2, -1), keepdim=True)
        var = (x - mean).square().mean((-2, -1), keepdim=True)
    else:
        n = obs.sum((-2, -1), keepdim=True).clamp_min(1.0)
        mean = (x * obs).sum((-2, -1), keepdim=True) / n
        var = ((x - mean).square() * obs).sum((-2, -1), keepdim=True) / n
    flat = var <= (1e-4 * mean.abs()) ** 2  # rounding noise only, e.g. a constant region after resampling
    return (x - mean) / torch.where(flat, torch.ones_like(var), var).sqrt()


def log_spectrum(x: torch.Tensor) -> torch.Tensor:
    """Log power spectrum of the Hann-windowed image: (B,1,H,W) -> (B,1,H,W/2), zero frequency at (H/2, 0)."""
    H, W = x.shape[-2:]
    win = torch.hann_window(H, device=x.device)[:, None] * torch.hann_window(W, device=x.device)[None]
    x = x.float()
    power = torch.fft.rfft2((x - x.mean((-2, -1), keepdim=True)) * win).abs().square() / win.square().sum()
    return standardize(torch.log(torch.fft.fftshift(power, dim=-2)[..., : W // 2] + 1e-3))


def blur_fill(x: torch.Tensor, obs: torch.Tensor, sigma: float = 8.0) -> torch.Tensor:
    """Fill missing pixels with a mask-normalised Gaussian blur; measured pixels are kept."""
    r = int(4 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / sigma) ** 2)
    k = k / k.sum()

    def blur(a: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.conv2d(a, k.view(1, 1, -1, 1), padding=(r, 0)), k.view(1, 1, 1, -1), padding=(0, r))

    return torch.where(obs > 0, x, blur(x * obs) / blur(obs).clamp_min(1e-6))


def polar_to_cartesian(amp, deg, fold: int):
    """(A, angle) -> (A cos m*phi, A sin m*phi), so the angle never jumps."""
    rad = np.radians(deg) * fold
    return amp * np.cos(rad), amp * np.sin(rad)


def cartesian_to_polar(cx: float, cy: float, fold: int) -> tuple[float, float]:
    return math.hypot(cx, cy), (math.degrees(math.atan2(cy, cx)) / fold) % (360.0 / fold)
