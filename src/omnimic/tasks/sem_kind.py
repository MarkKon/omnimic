"""Extra training task (no challenge): what kind of structure does an SEM image show?

21,272 real SEM images in ten classes from NFFA-EUROPE (b2share t2v4p-2x965, CC BY 4.0). The text bar is cut off.
Look-alikes stay on one side of the split. Classes are very uneven (162 fibres, 4,755 patterned surfaces), so rare ones
are repeated in training (up to 4 different crops) and the score is the mean accuracy over classes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SPEC = {
    "meta": {"modality": "SEM", "pixel_nm": None, "kV": None},
    "view": "image",
    "known": [],
    "ask": [],
    "classes": {"sem_kind": 10},
    "maps": {},
    "dihedral": True,
    "main": "sem_kind_acc",
    "higher": True,
    "baseline": 0.1,  # chance
}


def prepare(out: Path) -> None:
    from omnimic.real_images import nffa, square

    out.mkdir(parents=True, exist_ok=True)
    imgs, cls, held = nffa(out.parents[1])
    rng = np.random.default_rng(2)
    times = np.clip(6000 // np.bincount(cls, minlength=10), 1, 4)
    rows = [i for i in np.flatnonzero(~held) for _ in range(times[cls[i]])]
    np.savez(out / "train.npz", x=np.stack([square(imgs[i], rng, 400) for i in rows])[:, None], label=cls[rows][:, None])
    rows = np.flatnonzero(held)
    np.savez(out / "val.npz", x=np.stack([square(imgs[i], None) for i in rows])[:, None], label=cls[rows][:, None])


def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]:
    t = d["label"][:, 0]
    right = pred["prob"]["sem_kind"].argmax(1) == t
    return {"sem_kind_acc": float(np.mean([right[t == c].mean() for c in np.unique(t)])),
            "sem_kind_acc_all": float(right.mean())}, 1.0 - right
