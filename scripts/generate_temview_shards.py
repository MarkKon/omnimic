"""Generate TEM-view CTF and diffraction shards. Reserve the final shard for validation."""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def _connect_tem(temview_root: str):
    sys.path.insert(0, str(REPO / "vendor"))
    os.environ["TEMVIEW_ROOT"] = temview_root
    import temview_kit as tk

    return tk.connect()


def _ensure_shape(arr: np.ndarray, size: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.shape == (size, size):
        return a
    lo, hi = float(np.percentile(a, 0.2)), float(np.percentile(a, 99.8))
    sc = max(hi - lo, 1e-6)
    u8 = np.round(np.clip((a - lo) / sc, 0.0, 1.0) * 255.0).astype(np.uint8)
    res = np.asarray(Image.fromarray(u8).resize((size, size), Image.BICUBIC), dtype=np.float32)
    return res * (sc / 255.0) + lo


def _encode_u8(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    a = np.asarray(arr, dtype=np.float32)
    lo = float(np.percentile(a, 0.5))
    hi = float(np.percentile(a, 99.5))
    sc = max(hi - lo, 1e-6)
    q = np.round(np.clip((a - lo) / sc, 0.0, 1.0) * 255.0).astype(np.uint8)
    return q, lo, sc


def generate_ctf_shard(args: tuple) -> str:
    """Diverse TEM frames: 50% Challenge-1.9-exact (Au, uncorrected Cs=1.2mm, fov=20nm, diverse stage),
    50% multi-specimen (gr, si, sto, mof, au) with randomized FOV & stage.
    The validation shard requests a separate stage region when supported by the simulator.
    """
    shard_idx, n_samples, n_shards, seed_base, out_dir, temview_root = args
    tem = _connect_tem(temview_root)
    rng = np.random.default_rng(seed_base + shard_idx * 10007)
    is_val_shard = shard_idx == (n_shards - 1) and n_shards > 1

    imgs = np.empty((n_samples, 224, 224), dtype=np.uint8)
    stats = np.empty((n_samples, 2), dtype=np.float32)
    # labels: (df_realized, a1_nm, a1_deg, dose, kV, spec_id, fov_nm)
    labels = np.empty((n_samples, 7), dtype=np.float32)
    specs = ["au", "gr", "si", "sto", "mof"]
    doses = [0.0, 0.0, 50.0, 200.0, 1000.0]  # 40% noise-free

    for i in range(n_samples):
        is_19_regime = (i % 2 == 0)
        if is_19_regime:
            sp_idx = 0  # au
            fov = 20.0
        else:
            sp_idx = int(rng.integers(0, len(specs)))
            fov = float(rng.choice([12.0, 16.0, 20.0, 28.0]))

        df = float(rng.uniform(-150.0, -20.0))
        a1 = float(rng.uniform(0.0, 42.0))
        ang = float(rng.uniform(0.0, 180.0))
        dose = float(doses[i % len(doses)])

        # Disjoint stage region for validation shard vs training shards!
        if is_val_shard:
            sx = float(rng.uniform(40.0, 90.0))
            sy = float(rng.uniform(40.0, 90.0))
        else:
            sx = float(rng.uniform(-90.0, 30.0))
            sy = float(rng.uniform(-90.0, 30.0))

        tem.set(mode="tem", specimen=specs[sp_idx], kV=200, corrector=False, fov_nm=fov, defocus_nm=df)
        tem.aberrations(A1=(a1, ang))
        try:
            # Move stage relative to reset position for genuine FOV diversity
            tem.fresh_specimen()
            tem.move(dx_nm=sx, dy_nm=sy)
        except Exception:  # noqa: BLE001, S110 - optional simulator control
            pass

        st = tem.state()
        df_real = float(st.get("defocus_nm", df))
        im = _ensure_shape(tem.acquire().arrays["image"], 224)
        if dose > 0:
            im = rng.poisson(np.clip(im, 0.0, None) * (dose / max(float(im.mean()), 1e-3))).astype(np.float32)
        q, lo, sc = _encode_u8(im)
        imgs[i] = q
        stats[i] = (lo, sc)
        labels[i] = (df_real, a1, ang, dose, 200.0, float(sp_idx), fov)

    tem.close()
    out_path = Path(out_dir) / f"tem_ctf_{shard_idx:04d}.npz"
    tmp = Path(out_dir) / f".tmp_tem_ctf_{shard_idx:04d}.npz"
    np.savez_compressed(tmp, images=imgs, stats=stats, labels=labels)
    os.replace(tmp, out_path)
    return str(out_path)


def generate_diff_shard(args: tuple) -> str:
    """Diverse diffraction patterns with randomized camera length, Poisson noise, and camera calibration."""
    shard_idx, n_samples, _n_shards, seed_base, out_dir, temview_root = args
    tem = _connect_tem(temview_root)
    rng = np.random.default_rng(seed_base + shard_idx * 20011)
    imgs = np.empty((n_samples, 256, 256), dtype=np.float16)
    labels = np.empty((n_samples, 4), dtype=np.float32)  # (spec_id, camL_mm, dose, camLCal)
    specs = ["au", "si", "sto"]
    cam_ls = [600.0, 800.0, 1000.0, 1500.0, 2000.0]
    doses = [50.0, 200.0, 1000.0, 0.0]
    base_prof = tem.profile()

    for i in range(n_samples):
        sp_idx = int(rng.integers(0, len(specs)))
        cam_l = float(cam_ls[int(rng.integers(0, len(cam_ls)))])
        dose = float(doses[i % len(doses)])
        # Vary camLCal slightly (+-5%) to synthesize genuine lattice/calibration diversity
        cam_cal = float(rng.uniform(0.95, 1.05))
        try:
            tem.set_profile({**base_prof, "camLCal": cam_cal})
        except Exception:  # noqa: BLE001 - older simulators have fixed calibration
            cam_cal = 1.0
        tem.set(mode="diff", specimen=specs[sp_idx], kV=200)
        try:
            tem.set(camera_length_mm=cam_l)
        except Exception:  # noqa: BLE001, S110 - optional simulator control
            pass
        pat = _ensure_shape(tem.acquire().arrays["pattern"], 256)
        if dose > 0:
            pat = rng.poisson(np.clip(pat, 0.0, None) * (dose / max(float(pat.mean()), 1e-3))).astype(np.float32)
        imgs[i] = np.log1p(np.clip(pat, 0.0, None)).astype(np.float16)
        labels[i] = (float(sp_idx), cam_l, dose, cam_cal)

    tem.close()
    out_path = Path(out_dir) / f"tem_diff_{shard_idx:04d}.npz"
    tmp = Path(out_dir) / f".tmp_tem_diff_{shard_idx:04d}.npz"
    np.savez_compressed(tmp, patterns=imgs, labels=labels)
    os.replace(tmp, out_path)
    return str(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--temview_root", required=True)
    ap.add_argument("--kind", choices=["ctf", "diff"], required=True)
    ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--per_shard", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # CRITICAL: Apply TEM-view git patches ONCE serially before spawning workers (zero race!)
    init_tem = _connect_tem(args.temview_root)
    init_tem.close()

    fn = {
        "ctf": generate_ctf_shard,
        "diff": generate_diff_shard,
    }[args.kind]
    tasks = [
        (i, args.per_shard, args.n_shards, args.seed, str(out), args.temview_root)
        for i in range(args.n_shards)
    ]

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fn, task) for task in tasks]
        for fut in as_completed(futs):
            p = fut.result()
            done += 1
            mb = Path(p).stat().st_size / 1e6
            print(f"[{done}/{len(tasks)}] wrote {Path(p).name} ({mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
