"""Plug-in tasks: one file per task, no changes to the model needed.

A task file `src/omnimic/tasks/<name>.py` has three things:

SPEC = {
    "view": "image",          # one of model.VIEWS; announces what kind of picture this is
    "meta": {"modality": "SEM", "pixel_nm": lambda d: d["px"], "kV": None},   # see below
    "known": ["lat_rot"],     # names of other given numbers, in the column order of `known`; a name that starts with
                              # "_" is a column that only feeds `meta` and is not shown to the model by itself
    "ask": ["lat_a"],         # names of numbers to predict, in the column order of `y`
    "classes": {"lat_type": 5},   # class questions -> number of classes (at most 16), column order of `label`
    "maps": {"atoms": (0.1, 0.3)},  # pictures to predict -> (mean, std) of the raw map, channel order of `map`
    "dihedral": False,        # True if rotating/flipping x and map together leaves every target correct
    "spectrum": True,         # optional: also show the model the frequency spectrum of every view
    "one_of": True,           # optional: several maps, but every training batch asks for one of them
    "derive": {"regions": ("spots", 0.5)},  # optional: a last map made while loading, here 1 where the stored map "spots" is above 0.5
    "main": "atoms_f1",       # headline metric returned by score()
    "higher": True,           # whether a higher headline metric is better
    "baseline": 0.71,         # headline metric of a simple or published baseline on val; None if unknown
}
def prepare(out: Path) -> None     # writes out/train.npz, out/val.npz and, if it exists, out/test.npz. CPU job.
def score(pred: dict, d: dict) -> tuple[dict[str, float], np.ndarray]   # metrics, and one error per item (lower = better)

Names are global, so prefix them with the task name.

meta describes every image with the same fields, so that tasks share their meaning: "modality" (one of MODALITIES),
"pixel_nm" (size of one pixel of x), "kV", "dose" (electrons per square angstrom) and "measured" (share of pixels
measured), in plain units. A value is a number, or a function of the npz that returns one per item. None = the quantity
exists but we do not know it. A field left out has no meaning for this image, e.g. kV for an AFM scan.

Arrays in each npz (np.savez, not compressed; N items, about 3 GB at most per task):
    x      uint8   (N, V, H, W)  V views of one item, V <= 8, all of the same kind; H = W, a multiple of 16, <= 256.
                                 The model standardises each view, so absolute brightness is lost: pass it in `known`
                                 if it matters. Use contracts.encode_uint8_robust unless the range carries meaning.
    known  float32 (N, K)        scaled to roughly [-2, 2] (columns with "_" may have any scale)
    y      float32 (N, A)        scaled to roughly unit variance; NaN = no label
    label  int64   (N, Q)        -1 = no label
    map    float16 or uint8 (N, C, H, W)   raw units; the loader applies SPEC's mean and std. C <= 2
    valid  uint8   (N, 1, H, W)  optional, 0 = ignore this map pixel
    any other array              passed to score() only (real units, ids, ...)
Arrays a task does not use are left out. val has at most 1,000 items and shares no source image, specimen or random seed
with train. test is the challenge's own labelled evaluation or real data, kept out of training.

score() gets pred["y"] (N, A) scaled, pred["prob"][question] (N, n), pred["map"] (N, C, H, W) in raw units, and `d`, the
npz as a dict.
"""

from __future__ import annotations

import importlib
import pkgutil

MODALITIES = ["unknown", "TEM", "STEM", "SEM", "EM", "SPM", "STM spectroscopy", "holography", "design"]
PLUGINS = {m.name: importlib.import_module(f"{__name__}.{m.name}") for m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name)}
