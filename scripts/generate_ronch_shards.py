"""Generate three-probe Ronchigrams and ten Cartesian lens residuals.

Keep training and validation seeds separate from all controller evaluations.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
TARGET_SCALES = np.array([40.0, 60.0, 60.0, 1200.0, 1200.0, 1200.0, 1200.0, 25.0, 2.5, 2.5], dtype=np.float32)
PROBE_DF_NM = 30.0


def _cart_to_polar(x: float, y: float, fold: int) -> tuple[float, float]:
    import math

    return math.hypot(x, y), (math.degrees(math.atan2(y, x)) / fold) % (360.0 / fold)


def _apply_cart_knobs(m, knobs: np.ndarray) -> None:
    m.set(defocus_nm=float(knobs[0]))
    m.aberrations(
        A1=_cart_to_polar(float(knobs[1]), float(knobs[2]), 2),
        B2=_cart_to_polar(float(knobs[3]), float(knobs[4]), 1),
        A2=_cart_to_polar(float(knobs[5]), float(knobs[6]), 3),
        Cs_um=float(knobs[7]),
        A3=_cart_to_polar(float(knobs[8]), float(knobs[9]), 4),
    )


def _encode_u8(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    lo = float(np.percentile(arr, 0.5))
    hi = float(np.percentile(arr, 99.5))
    sc = max(hi - lo, 1e-6)
    q = np.round(np.clip((arr - lo) / sc, 0.0, 1.0) * 255.0).astype(np.uint8)
    return q, lo, sc


def _acquire_3probe_u8(m, cur_df: float) -> tuple[np.ndarray, np.ndarray]:
    qs, sts = [], []
    for off in (0.0, PROBE_DF_NM, -PROBE_DF_NM):
        if off != 0.0:
            m.set(defocus_nm=float(cur_df + off))
        pat = np.asarray(m.acquire().arrays["pattern"], dtype=np.float32)
        t = F.interpolate(torch.from_numpy(pat)[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
        q, lo, sc = _encode_u8(t)
        qs.append(q)
        sts.append((lo, sc))
    m.set(defocus_nm=float(cur_df))
    return np.stack(qs, axis=0), np.array(sts, dtype=np.float32)


def _worker(args: tuple):
    wid, seeds, temview_root = args
    sys.path.insert(0, str(REPO / "vendor"))
    os.environ["TEMVIEW_ROOT"] = temview_root
    import temview_kit as tk

    m = tk.connect()
    rng = np.random.default_rng(70000 + wid * 991)
    qs, sts, ys = [], [], []
    for seed in seeds:
        m.set(kV=200)
        m.challenge("corrector-ronch", seed=int(seed))
        rev = m.reveal()["hidden"]["mis"]
        mis = np.array(
            [
                rev["df"],
                rev["A1"][0], rev["A1"][1],
                rev["B2"][0], rev["B2"][1],
                rev["A2"][0], rev["A2"][1],
                rev["C3"],
                rev["A3"][0], rev["A3"][1],
            ],
            dtype=np.float32,
        )
        # 1. Initial state
        _apply_cart_knobs(m, np.zeros(10, dtype=np.float32))
        q0, s0 = _acquire_3probe_u8(m, 0.0)
        qs.append(q0); sts.append(s0); ys.append(mis.copy())

        # 2. Partially corrected residual state
        frac = float(rng.uniform(0.45, 0.96))
        noise = rng.normal(0.0, 0.12, size=10).astype(np.float32) * TARGET_SCALES * (1.0 - 0.5 * frac)
        knobs1 = -frac * mis + noise
        _apply_cart_knobs(m, knobs1)
        q1, s1 = _acquire_3probe_u8(m, float(knobs1[0]))
        qs.append(q1); sts.append(s1); ys.append((mis + knobs1).astype(np.float32))

    m.close()
    return np.stack(qs), np.stack(sts), np.stack(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--temview_root", required=True)
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--n_seeds", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed_start", type=int, default=1001, help="First challenge seed (never use dev seeds 1..10)")
    args = ap.parse_args()

    out_path = Path(args.out_path)
    if out_path.exists():
        print(f"Ronchigram shard already exists: {out_path} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)
        return

    t0 = time.time()
    all_seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    chunks = [all_seeds[i :: args.workers] for i in range(args.workers)]
    qs, sts, ys = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for q, s, y in ex.map(_worker, [(w + args.seed_start - 1001, c, args.temview_root) for w, c in enumerate(chunks)]):
            qs.append(q); sts.append(s); ys.append(y)

    probe_stacks = np.concatenate(qs, axis=0)      # (N, 3, 224, 224) uint8
    probe_stats = np.concatenate(sts, axis=0)      # (N, 3, 2) float32
    targets = np.concatenate(ys, axis=0)           # (N, 10) float32
    flat_imgs = probe_stacks.reshape(-1, 224, 224) # (3N, 224, 224) for UnifiedMicroscopyImageDataset
    flat_stats = probe_stats.reshape(-1, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        images=flat_imgs,
        stats=flat_stats,
        probe_stacks=probe_stacks,
        probe_stats=probe_stats,
        targets=targets,
    )
    os.replace(tmp, out_path)
    print(f"Wrote {out_path} ({len(targets)} 3-probe states = {len(flat_imgs)} frames, {out_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
