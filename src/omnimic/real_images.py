"""Build real_corpus/train_xl.npz: the 809 first real training pictures plus public SEM, AFM and STEM images, 256 x 256.

NFFA-EUROPE SEM (b2share t2v4p-2x965), afMLevel AFM (Hugging Face Heath-AFM-Lab/afMLevel-data), Warwick STEM (Hugging Face
Stemson-AI/Warwick-STEM), all CC BY 4.0, downloaded to prep/real. Pictures that look like a validation picture are left
out, and so are the SEM images held out for the sem_kind task. `weight` balances the sources: half of all draws come from
the first 809 pictures. Run: python -m omnimic.real_images <data root>
"""

from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

from omnimic.contracts import encode_uint8_robust

SIZE, BAR = 256, 170  # the bottom 170 of 768 rows of an NFFA image may hold the microscope's text bar
SHARE = {1: 0.3, 3: 0.15, 4: 0.05}  # SEM, SPM, STEM (mostly noise); codes as in data.py
CLASSES = ["Biological", "Fibres", "Films_Coated_Surface", "MEMS_devices_and_electrodes", "Nanowires", "Particles",
           "Patterned_surface", "Porous_Sponge", "Powder", "Tips"]


def dhash(img: np.ndarray) -> np.uint64:
    """64 bits that survive rescaling and recompression."""
    s = cv2.resize(img.astype(np.float32), (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits(s[:, 1:] > s[:, :-1]).view(np.uint64)[0]


def near(a: np.ndarray, b: np.ndarray, bits: int = 4) -> np.ndarray:
    """For every hash in a: the index of the first look-alike in b, or -1."""
    out = np.full(len(a), -1)
    for i in range(0, len(a), 1000):
        hit = np.bitwise_count(a[i : i + 1000, None] ^ b[None]) <= bits
        out[i : i + 1000] = np.where(hit.any(1), hit.argmax(1), -1)
    return out


def nffa(root: Path) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """(grey images without the text bar, class, held out?). One in ten groups of look-alikes is held out."""
    imgs, cls = [], []
    for c, name in enumerate(CLASSES):
        with tarfile.open(root / f"prep/real/nffa/{name}.tar") as t:
            for m in sorted((m for m in t if m.isfile() and m.name.endswith(".jpg")), key=lambda m: m.name):
                im = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), cv2.IMREAD_GRAYSCALE)
                if im is not None and min(im.shape) > 2 * BAR + SIZE:
                    imgs.append(im[:-BAR])
                    cls.append(c)
    h = np.array([dhash(i) for i in imgs])
    group = near(h, h)  # first look-alike, itself if there is none
    for _ in range(5):
        group = group[group]
    u, inv = np.unique(group, return_inverse=True)
    held = np.random.default_rng(0).random(len(u)) < 0.1
    print(len(imgs), "SEM images in", len(u), "groups", flush=True)
    return imgs, np.array(cls), held[inv]


def square(img: np.ndarray, rng: np.random.Generator | None, low: int = SIZE) -> np.ndarray:
    """A random square (the centre if rng is None), shrunk to SIZE."""
    m = min(img.shape)
    n = m if rng is None else int(rng.integers(min(low, m), m + 1))
    y, x = ((s - n) // 2 if rng is None else int(rng.integers(s - n + 1)) for s in img.shape)
    c = img[y : y + n, x : x + n].astype(np.float32)
    return encode_uint8_robust(cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_AREA if n >= SIZE else cv2.INTER_CUBIC))[0]


def main(root: Path) -> None:
    import tifffile

    rng = np.random.default_rng(1)
    new: list[tuple[np.ndarray, int, str]] = []
    imgs, _, held = nffa(root)
    new += [(square(im, rng), 1, f"nffa:{i}") for i, im in enumerate(imgs) if not held[i] for _ in range(2)]
    for f in sorted((root / "prep/real/afm/train/Image").glob("*.tiff")):
        new.append((square(np.nan_to_num(tifffile.imread(f)), None), 3, f"afmlevel:{f.name}"))
    for f in sorted((root / "prep/real/warwick_stem").glob("*.tar")):
        with tarfile.open(f) as t:
            for m in t:
                if m.name.endswith(".tif"):
                    a = tifffile.imread(io.BytesIO(t.extractfile(m).read()))
                    new += [(encode_uint8_robust(a[y : y + SIZE, x : x + SIZE])[0], 4, f"warwick:{f.stem}/{m.name}")
                            for y in range(0, a.shape[0] - SIZE + 1, SIZE) for x in range(0, a.shape[1] - SIZE + 1, SIZE)]
    with np.load(root / "real_corpus/train_real.npz") as z:
        old, old_kind, old_src = z["images"], z["modalities"], z["sources"]
    with np.load(root / "real_corpus/dev_cal.npz") as z:
        val = np.array([dhash(i) for i in z["images"]])
    flat = np.array([i.std() < 8 for i, _, _ in new])
    seen = near(np.array([dhash(i) for i, _, _ in new]), val, 3) >= 0
    print("dropped:", flat.sum(), "without contrast,", (seen & ~flat).sum(), "like a validation picture", flush=True)
    new = [n for n, bad in zip(new, flat | seen) if not bad]
    kind = np.array([k for _, k, _ in new])
    weight = np.zeros(len(new))
    for k, s in SHARE.items():
        weight[kind == k] = s / (kind == k).sum()
        print("code", k, (kind == k).sum(), "pictures")
    np.savez(root / "real_corpus/train_xl.npz", images=np.concatenate([old, np.stack([i for i, _, _ in new])]),
             modalities=np.concatenate([old_kind, kind]), sources=np.concatenate([old_src, [s for _, _, s in new]]),
             weight=np.concatenate([np.full(len(old), 0.5 / len(old)), weight]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
