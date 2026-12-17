"""Pack locally obtained microscopy images into the original grouped fill splits."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from omnimic.contracts import encode_uint8_robust


def phash_64(img: np.ndarray) -> int:
    arr = np.nan_to_num(np.asarray(img, dtype=np.float32), nan=0.0)
    lo, hi = np.percentile(arr, [1, 99])
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    small = np.asarray(
        Image.fromarray((arr * 255).astype(np.uint8)).resize((8, 8), Image.BILINEAR),
        dtype=np.float32,
    )
    bits = (small > small.mean()).ravel()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def load_2d_image(raw_bytes: bytes, suffix: str, label: str = "") -> np.ndarray | None:
    try:
        if suffix in (".tif", ".tiff"):
            arr = tifffile.imread(io.BytesIO(raw_bytes))
        else:
            arr = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("L"))
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
        if arr.ndim != 2 or min(arr.shape) < 64:
            return None
        return arr
    except Exception as e:  # noqa: BLE001 - report failed images and continue
        print(f"[DECODE ERR] {label}: {e}", flush=True)
        return None


def resize_or_crop_256(arr: np.ndarray) -> np.ndarray:
    H, W = arr.shape
    if H == 256 and W == 256:
        return arr
    side = min(H, W)
    y0, x0 = (H - side) // 2, (W - side) // 2
    sq = arr[y0 : y0 + side, x0 : x0 + side]
    lo, hi = float(np.percentile(sq, 0.2)), float(np.percentile(sq, 99.8))
    sc = max(hi - lo, 1e-6)
    u8 = np.round(np.clip((sq - lo) / sc, 0.0, 1.0) * 255.0).astype(np.uint8)
    res = np.asarray(Image.fromarray(u8).resize((256, 256), Image.BICUBIC), dtype=np.float32)
    return res * (sc / 255.0) + lo


def collect_zip_images(
    zip_path: Path, modality_id: int, max_imgs: int = 1200
) -> list[tuple[np.ndarray, int, str, str]]:
    out = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if name.endswith("/") or "__MACOSX" in name:
                continue
            suf = Path(name).suffix.lower()
            if suf not in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
                continue
            arr = load_2d_image(zf.read(name), suf, label=name)
            if arr is not None:
                # Group by parent directory + stem prefix before trailing digits to avoid sibling crop leaks
                stem = Path(name).stem
                parent_group = f"{zip_path.stem}:{Path(name).parent}:{stem.split('_')[0]}"
                out.append(
                    (resize_or_crop_256(arr), modality_id, f"{zip_path.stem}:{name}", parent_group)
                )
                if len(out) >= max_imgs:
                    break
    return out


def collect_emseek(root: Path, max_imgs: int = 800):
    all_files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    by_group: dict[str, list[str]] = defaultdict(list)
    for f in sorted(all_files):
        low = f.lower()
        if not low.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            continue
        if any(bad in low for bad in ("/label", "/mask", "/bbox", "_mask", "_label")):
            continue
        # Group by top 2 path segments (e.g. atomic_defects/WSe2, atom_columns/DyScO3, nanoparticles/Au...)
        parts = f.split("/")
        grp = "/".join(parts[: min(2, len(parts) - 1)])
        by_group[grp].append(f)

    groups = sorted(by_group.keys())
    print(
        f"EMSeek image groups ({len(groups)}): "
        + ", ".join(f"{g}={len(by_group[g])}" for g in groups[:12]),
        flush=True,
    )

    # Round-robin stratified selection across all material groups
    selected: list[tuple[str, str]] = []
    idx_map = {g: 0 for g in groups}
    while len(selected) < max_imgs:
        added = False
        for g in groups:
            if idx_map[g] < len(by_group[g]):
                selected.append((by_group[g][idx_map[g]], g))
                idx_map[g] += 1
                added = True
                if len(selected) >= max_imgs:
                    break
        if not added:
            break

    out = []
    for repo_path, grp in selected:
        path = root / repo_path
        arr = load_2d_image(path.read_bytes(), path.suffix.lower(), label=repo_path)
        if arr is not None:
            prefix = path.stem.split("_")[0]
            out.append(
                (resize_or_crop_256(arr), 2, f"emseek:{repo_path}", f"emseek:{grp}:{prefix}")
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw", type=Path, help="directory with sicm_images.zip, holo_extracted.zip and EMSeek/"
    )
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for filename, code, minimum in (("sicm_images.zip", 3, 100), ("holo_extracted.zip", 5, 20)):
        images = collect_zip_images(args.raw / filename, code)
        if len(images) <= minimum:
            raise ValueError(f"Too few images in {filename}. Check the archive and TIFF codecs.")
        items.extend(images)
    em = collect_emseek(args.raw / "EMSeek")
    if len(em) <= 100:
        raise ValueError("Too few EMSeek images. Check the directory layout.")
    items.extend(em)
    # Deduplicate by perceptual hash
    seen_hashes: set[int] = set()
    unique = []
    for arr, mod, src, grp in items:
        h = phash_64(arr)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        unique.append((arr, mod, src, grp))
    print(f"Unique real images after pHash dedup: {len(unique)} / {len(items)}", flush=True)

    # Deterministic 85/15 split by PARENT GROUP
    train_items, dev_items = [], []
    for arr, mod, src, grp in unique:
        bucket = int(hashlib.sha256(grp.encode()).hexdigest()[:8], 16) % 100
        if bucket < 15:
            dev_items.append((arr, mod, src))
        else:
            train_items.append((arr, mod, src))

    for split_name, subset in [("train_real.npz", train_items), ("dev_cal.npz", dev_items)]:
        imgs = np.empty((len(subset), 256, 256), dtype=np.uint8)
        stats = np.empty((len(subset), 2), dtype=np.float32)
        mods = np.empty((len(subset),), dtype=np.int64)
        srcs = np.array([s for _, _, s in subset])
        for i, (arr, mod, _) in enumerate(subset):
            q, lo, sc = encode_uint8_robust(arr)
            imgs[i] = q
            stats[i] = (lo, sc)
            mods[i] = mod
        p = out / split_name
        np.savez_compressed(p, images=imgs, stats=stats, modalities=mods, sources=srcs)
        print(f"Wrote {p.name}: n={len(subset)}, size={p.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
