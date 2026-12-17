"""The four built-in tasks, the plug-in tasks, and their data. Everything is loaded once and kept on the GPU.

A batch is a dict: task, x (B,V,H,W) standardised views, obs (B,1,H,W) or None (pixels to fill in), known (B,K),
meta (kind (B,), value (B,F), state (B,F)) the shared description of the image,
y (B,A) scaled numbers, NaN = no label, label (B,Q) classes, -1 = no label, map (B,C,H,W) scaled pictures to predict,
valid (B,1,H,W) pixels of the map that count. Absent parts are None.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from omnimic.contracts import encode_uint8_robust, polar_to_cartesian, standardize
from omnimic.tasks import MODALITIES, PLUGINS

RONCH = ["r_df", "r_a1x", "r_a1y", "r_b2x", "r_b2y", "r_a2x", "r_a2y", "r_c3", "r_a3x", "r_a3y"]
RONCH_SCALE = np.array([40, 60, 60, 1200, 1200, 1200, 1200, 25, 2.5, 2.5], dtype=np.float32)
CTF = ["defocus", "a1x", "a1y"]
CTF_CENTER = np.array([-85.0, 0.0, 0.0], dtype=np.float32)
CTF_SCALE = np.array([37.5, 17.0, 17.0], dtype=np.float32)

# The keys are explained in omnimic/tasks/__init__.py.
TASKS: dict[str, dict] = {
    "fill": {"view": "image", "known": [], "ask": [], "classes": {}, "maps": {}},
    "ctf": {"view": "image", "known": [], "ask": CTF, "classes": {}, "maps": {}},
    "diff": {"view": "diffraction", "known": ["camera_mm"], "ask": ["cam_cal"], "classes": {"crystal": 3},
             "maps": {}},
    "ronch": {"view": "ronchigram", "known": [], "ask": RONCH, "classes": {}, "maps": {}},
    # self-supervised: an image from any dataset is blurred and made noisy on purpose; what was done, and what was it before?
    "self": {"view": "image", "known": [], "ask": ["self_blur", "self_blur_x", "self_blur_y", "self_dose", "self_pixel"],
             "classes": {"self_kind": len(MODALITIES)}, "maps": {"self_clean": (0.0, 1.0)},
             "spectrum": True,  # blur and its direction are plain to see there
             "flow": True},  # also trained from noise, so that it can draw one sharp picture instead of the average
    **{n: p.SPEC for n, p in PLUGINS.items()},
}
# Retired experiments still occupy question rows in the published checkpoint.
# Their positions also determine the random streams of the remaining tasks.
_RESERVED = {
    "cascade": ["cascade_theta", "cascade_eps", "cascade_w01"],
    "dose": ["dose"],
    "fast_tem": ["fast_tem_defocus", "fast_tem_thickness", "fast_tem_film", "fast_tem_mean", "fast_tem_contrast", "fast_tem_atomic"],
    "holo": ["holo_phase"],
    "sem_focus": ["focus_z", "focus_x", "focus_y"],
    "strain": ["strain_u", "strain_v"],
    "tip": ["tip_log_range", "tip_onset", "tip_degraded", "tip_kind", "tip_region"],
}


_CHECKPOINT_ORDER = [t for t in TASKS if t not in PLUGINS] + sorted(PLUGINS.keys() | _RESERVED.keys())


def task_order() -> list[str]:
    """Append dynamically registered tasks without moving existing random streams."""
    return _CHECKPOINT_ORDER + [t for t in TASKS if t not in _CHECKPOINT_ORDER]


NAMES = []
for task in task_order():
    spec = TASKS.get(task, {})
    fields = ("known", "ask", "classes", "maps")
    names = [n for field in fields for n in spec.get(field, ()) if not n.startswith("_")]
    NAMES.extend(_RESERVED.get(task, names))
NAMES = list(dict.fromkeys(NAMES)) + ["fill"]
# the shared description of every image: field -> scaling to roughly unit size
# What a name means, in words that other names share: "region + defect" here, "region + bacteria" there. Its embedding is the
# sum of its words. A name that is not listed is its own single word.
WORDS = {n: w.split() for n, w in {
    "fill": "picture missing_pixels", "self_clean": "picture clean", "self_blur": "blur", "self_blur_x": "blur astigmatism twofold x",
    "self_blur_y": "blur astigmatism twofold y", "self_dose": "dose", "self_pixel": "pixel_size", "self_kind": "kind microscope",
    "defocus": "defocus", "a1x": "astigmatism twofold x", "a1y": "astigmatism twofold y",
    "r_df": "defocus probe", "r_a1x": "astigmatism twofold x probe", "r_a1y": "astigmatism twofold y probe",
    "r_b2x": "coma x probe", "r_b2y": "coma y probe", "r_a2x": "astigmatism threefold x probe",
    "r_a2y": "astigmatism threefold y probe", "r_c3": "spherical_aberration probe",
    "r_a3x": "astigmatism fourfold x probe", "r_a3y": "astigmatism fourfold y probe",
    "camera_mm": "camera_length", "cam_cal": "camera_length correction", "crystal": "kind crystal",
    "bacteria_inner": "region membrane bacteria inner", "bacteria_outer": "region membrane bacteria outer",
    "steel_ferrite": "region ferrite", "steel_martensite": "region martensite", "steel_damage": "region damaged",
    "membrane_mask": "region membrane", "wafer_defect": "region defect", "defects_spots": "centre defect",
    "spacing_spots": "centre atom_column",
    "crystal_atom_regions": "region atom_column", "strain_u": "displacement x", "strain_v": "displacement y",
    "holo_phase": "picture phase", "fast_tem_atomic": "picture atomic", "fast_tem_defocus": "defocus given",
    "fast_tem_thickness": "thickness", "fast_tem_film": "film share", "fast_tem_mean": "mean", "fast_tem_contrast": "contrast",
    "dose": "picture dose", "kikuchi_rot_cos": "rotation x", "kikuchi_rot_sin": "rotation y",
    "kikuchi_alpha": "tilt x", "kikuchi_beta": "tilt y", "kikuchi_px_per_deg": "tilt scale",
    "lattice_short": "length lattice short", "lattice_long": "length lattice long", "lattice_gamma": "angle lattice",
    "lattice_system": "kind lattice", "lattice_a_side": "kind lattice side",
    "cascade_theta": "angle twist", "cascade_eps": "dielectric_constant", "cascade_w01": "kind coupling",
    "tip_onset": "onset tip", "tip_region": "region damaged tip", "tip_degraded": "kind damaged tip", "tip_kind": "kind tip", "tip_log_range": "contrast range",
    "focus_z": "defocus knob", "focus_x": "astigmatism twofold x knob", "focus_y": "astigmatism twofold y knob",
    "wafer_kind": "kind defect", "sem_kind": "kind structure",
    "instrument_CsUnc": "spherical_aberration", "instrument_Cc": "chromatic_aberration", "instrument_dE": "energy spread",
    "instrument_convTEM": "angle illumination", "instrument_magCal": "scale correction",
    "instrument_camLCal": "camera_length correction scale", "instrument_sourceSize": "length source",
    "instrument_scanAspect": "ellipticity scan", "instrument_scanShear": "angle scan",
    "instrument_ellip_cos": "ellipticity x", "instrument_ellip_sin": "ellipticity y",
}.items()}

FIELDS = {"pixel_nm": lambda v: np.log10(v) + 0.7, "kV": lambda v: (v - 200) / 100,
          "dose": lambda v: np.log10(v) - 2, "measured": lambda v: 2 * v - 1}
KNOWN, UNKNOWN, NOT_RELEVANT = 0, 1, 2
HIDE_FIELD, HIDE_MODALITY = 0.15, 0.3  # share of training items whose known description is switched to unknown
MASKED_CTF = 0.25  # share of ctf batches that also have holes
# single plain images that the self-supervised questions and the gap filling may use, next to the real corpus ("fill")
SELF_SOURCES = ("fill", "ctf", "bacteria", "crystal", "lattice", "membrane", "sem_kind", "spacing", "steel", "wafer")


def scale_known(name: str, v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return {"camera_mm": np.log(v / 1000)}[name]


def describe(meta: dict, n: int, d: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SPEC["meta"] -> (modality index, scaled values, states) for n items. In an array, NaN = unknown, inf = not relevant."""
    def column(v):
        return np.broadcast_to(np.asarray(v(d) if callable(v) else v), (n,))

    assert set(meta) <= {"modality", *FIELDS}, meta
    m = column(meta.get("modality", "unknown"))
    kind = np.array([MODALITIES.index(v) for v in m]) if m.dtype.kind in "UO" else m
    value, state = np.zeros((n, len(FIELDS)), np.float32), np.full((n, len(FIELDS)), NOT_RELEVANT)
    for i, (f, scale) in enumerate(FIELDS.items()):
        if f in meta:
            v = column(np.nan if meta[f] is None else meta[f]).astype(np.float64)
            ok = np.isfinite(v)
            value[ok, i], state[:, i] = scale(v[ok]), np.where(ok, KNOWN, np.where(np.isinf(v), NOT_RELEVANT, UNKNOWN))
    assert np.isfinite(value).all() and np.abs(value).max() < 10, meta
    return kind.astype(np.int64), value, state.astype(np.int64)


def ctf_targets(defocus, amp, deg) -> np.ndarray:
    x, y = polar_to_cartesian(np.asarray(amp), np.asarray(deg), fold=2)
    return ((np.stack([defocus, x, y], 1) - CTF_CENTER) / CTF_SCALE).astype(np.float32)


def has_contrast(u8: np.ndarray, stats: np.ndarray, dose: np.ndarray) -> np.ndarray:
    """False for frames that show no specimen: variance no larger than shot noise (or ~0 without noise)."""
    f = u8.reshape(len(u8), -1).astype(np.float32)
    mean = stats[:, 0] + f.mean(1) / 255 * stats[:, 1]
    std = f.std(1) / 255 * stats[:, 1]
    return np.where(dose > 0, std**2 > 1.15 * mean, std > 0.01 * np.abs(mean))


def make_holes(n: int, size: int, gen: torch.Generator) -> torch.Tensor:
    """Observed-masks (1 = measured): scan-line bands, blocks and scattered pixels, alone or combined."""
    device = gen.device
    use = torch.rand(n, 3, device=device, generator=gen) < torch.tensor([0.6, 0.6, 0.3], device=device)
    pick = F.one_hot(torch.randint(0, 3, (n,), device=device, generator=gen), 3).bool()
    use = use | (pick & ~use.any(1, keepdim=True))
    coords = torch.arange(size, device=device)

    kb = torch.randint(1, 9, (n, 1), device=device, generator=gen)
    ab = (torch.arange(8, device=device) < kb) & use[:, 0:1]
    by = torch.randint(0, size, (n, 8), device=device, generator=gen)
    bh = torch.randint(2, 25, (n, 8), device=device, generator=gen)
    bands = (ab[:, :, None] & (coords >= by[:, :, None]) & (coords < (by + bh)[:, :, None])).any(1)

    kr = torch.randint(1, 4, (n, 1), device=device, generator=gen)
    ar = (torch.arange(3, device=device) < kr) & use[:, 1:2]
    rh = torch.randint(12, size // 3, (n, 3), device=device, generator=gen)
    rw = torch.randint(12, size // 3, (n, 3), device=device, generator=gen)
    ry = (torch.rand(n, 3, device=device, generator=gen) * (size - rh)).long()
    rx = (torch.rand(n, 3, device=device, generator=gen) * (size - rw)).long()
    in_y = (coords >= ry[:, :, None]) & (coords < (ry + rh)[:, :, None])
    in_x = (coords >= rx[:, :, None]) & (coords < (rx + rw)[:, :, None])
    blocks = (ar[:, :, None, None] & in_y[:, :, :, None] & in_x[:, :, None, :]).any(1)

    p = (0.1 + 0.5 * torch.rand(n, 1, 1, device=device, generator=gen)) * use[:, 2:3, None]
    scattered = torch.rand(n, size, size, device=device, generator=gen) < p
    return (~(bands[:, :, None] | blocks | scattered)).float().unsqueeze(1)


def make_discs(n: int, size: int, gen: torch.Generator) -> torch.Tensor:
    """Observed-masks (1 = measured) with 1 to 24 small round holes, as left when found defects are cut out."""
    r = lambda *s: torch.rand(*s, device=gen.device, generator=gen)
    k, coords = 24, torch.arange(size, device=gen.device)
    use = torch.arange(k, device=gen.device) < 1 + (k * r(n, 1)).long()
    cy, cx, rad = size * r(n, k), size * r(n, k), 3 + (size / 16) * r(n, 1) * (0.7 + 0.6 * r(n, k))
    d2 = (coords[:, None] - cy[..., None, None]) ** 2 + (coords - cx[..., None, None]) ** 2
    return (~((d2 < rad[..., None, None] ** 2) & use[..., None, None]).any(1)).float().unsqueeze(1)


def blur(x: torch.Tensor, var: torch.Tensor, ax: torch.Tensor, ay: torch.Tensor) -> torch.Tensor:
    """Gaussian blur with variance `var` (px^2); (ax, ay), relative to var, stretch it along 0/90 and 45/135 degrees."""
    p = 16
    x = F.pad(x, (p, p, p, p), mode="reflect")
    fy = torch.fft.fftfreq(x.shape[-2], device=x.device)[:, None]
    fx = torch.fft.rfftfreq(x.shape[-1], device=x.device)[None]
    var, ax, ay = (v[:, None, None, None] for v in (var, ax, ay))
    q = var * ((1 + ax) * fx**2 + (1 - ax) * fy**2 + 2 * ay * fx * fy)
    return torch.fft.irfft2(torch.fft.rfft2(x) * torch.exp(-2 * torch.pi**2 * q), s=x.shape[-2:])[..., p:-p, p:-p]


def self_batch(x: torch.Tensor, meta: tuple, gen: torch.Generator) -> dict:
    """The questions of the "self" task for images x (B,1,H,W; 0-255). NaN or -1 = cannot be told from this image."""
    n, (kind, value, state) = len(x), meta
    r = torch.rand(n, 8, device=x.device, generator=gen)
    sigma = 4 * r[:, 0] * (r[:, 1] < 0.75)
    stretch, angle = 0.8 * r[:, 2], 2 * torch.pi * r[:, 3]
    ax, ay = stretch * angle.cos(), stretch * angle.sin()
    counts = 10 ** (2 * r[:, 4])
    noisy = r[:, 5] < 0.75
    y = blur(x.float(), sigma**2, ax, ay).clamp(0, 255)
    c = counts[:, None, None, None]
    y = torch.where(noisy[:, None, None, None], torch.poisson(y / 255 * c, generator=gen) / c * 255, y)
    nan, seen = torch.full((n,), torch.nan, device=x.device), sigma > 0.7
    hide_px, hide_kind = r[:, 6] < 0.5, r[:, 7] < 0.5
    px, dose = list(FIELDS).index("pixel_nm"), list(FIELDS).index("dose")
    answers = [(sigma - 1.5) / 1.3, torch.where(seen, ax / 0.35, nan), torch.where(seen, ay / 0.35, nan),
               torch.where(noisy, (counts.log10() - 1) / 0.6, nan),
               torch.where(hide_px & (state[:, px] == KNOWN), value[:, px], nan)]
    told = hide_kind & (kind > 0) & (kind != MODALITIES.index("EM"))  # "EM" = TEM or STEM, we do not know which
    label = torch.where(told, kind, -1)
    state, value = state.clone(), value.clone()
    state[:, px] = torch.where(hide_px & (state[:, px] == KNOWN), UNKNOWN, state[:, px])
    state[:, dose] = torch.where(state[:, dose] == KNOWN, UNKNOWN, state[:, dose])  # no longer true after adding noise
    value = value * (state == KNOWN)
    return {"task": "self", "x": standardize(y), "obs": None, "known": None, "meta": (kind.masked_fill(hide_kind, 0), value, state),
            "y": torch.stack(answers, 1), "label": label[:, None], "map": standardize(x), "valid": None}


def no_noise_is_nan(dose: np.ndarray) -> np.ndarray:
    """The simulator writes dose 0 for a noise-free image; call that unknown instead of log(0)."""
    return np.where(dose > 0, dose, np.nan)


def tem_meta(lab: np.ndarray) -> dict:
    return {"modality": "TEM", "pixel_nm": lab[:, 6] / 224, "kV": lab[:, 4], "dose": no_noise_is_nan(lab[:, 3])}


def _map(fn, items):
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(fn, items))


def _load_tem(root: Path, want_mixed: bool) -> dict[str, np.ndarray]:
    """Gold half (1.9-like, even rows) and, for fill, the mixed-specimen half without blank frames."""
    files = sorted((root / "shards").glob("tem_ctf_*.npz"))
    assert len(files) == 48, f"expected 48 TEM shards, found {len(files)}"

    def one(p: Path):
        with np.load(p) as z:
            im, st, lab = z["images"], z["stats"], z["labels"]
        gold, rest = np.arange(len(im)) % 2 == 0, np.zeros(0, dtype=int)
        assert (lab[gold, 5] == 0).all() and (lab[gold, 6] == 20).all()
        if want_mixed and p != files[-1]:
            rest = np.flatnonzero(~gold)
            rest = rest[has_contrast(im[rest], st[rest], lab[rest, 3])]
        return im[gold], lab[gold], im[rest], lab[rest]

    parts = _map(one, files)
    return {
        "x": np.concatenate([p[0] for p in parts[:-1]]),
        "lab": np.concatenate([p[1] for p in parts[:-1]]),
        "mixed": np.concatenate([p[2] for p in parts[:-1]]),
        "mixed_lab": np.concatenate([p[3] for p in parts[:-1]]),
        "val_x": parts[-1][0],
        "val_lab": parts[-1][1],
    }


def _load_diff(root: Path) -> dict[str, np.ndarray]:
    files = sorted((root / "shards").glob("tem_diff_*.npz"))
    assert len(files) == 10, f"expected 10 diffraction shards, found {len(files)}"

    def one(p: Path):
        with np.load(p) as z:
            return np.stack([encode_uint8_robust(a)[0] for a in z["patterns"]]), z["labels"]

    parts = _map(one, files)
    out = {"x": np.concatenate([p[0] for p in parts[:-1]]), "lab": np.concatenate([p[1] for p in parts[:-1]])}
    return {**out, "val_x": parts[-1][0], "val_lab": parts[-1][1]}


def _load_ronch(root: Path) -> dict[str, np.ndarray]:
    def one(p: Path):
        with np.load(p) as z:
            return z["probe_stacks"], z["targets"] / RONCH_SCALE

    (x, y), (xl, yl) = _map(one, [root / "shards/tem_ronch_0000.npz", root / "shards_ronch_xl/tem_ronch_xl.npz"])
    cut = len(x) - 192  # the last 96 seeds, two states each
    return {"x": np.concatenate([x[:cut], xl]), "y": np.concatenate([y[:cut], yl]), "val_x": x[cut:], "val_y": y[cut:]}


def one_picture(b: dict, name: str) -> dict:
    """The same batch, asking for a single picture."""
    c = list(TASKS[b["task"]]["maps"]).index(name)
    return b | {"map": b["map"][:, c : c + 1], "pictures": [name]}


def same_scale() -> None:
    """For the word test: in every outline and every position picture, 0 and 1 are the same two numbers."""
    for s in TASKS.values():
        s["maps"] = {n: (0.1, 0.3) if WORDS.get(n, [n])[0] in ("region", "centre") else v for n, v in s["maps"].items()}


class Data:
    """Loads what `tasks` need and serves random training batches and fixed validation sets."""

    def __init__(self, root: str | Path, tasks: list[str], device: torch.device, seed: int = 0, few: dict[str, int] | None = None):
        root, self.device, self.tasks, self.few, self.seed = Path(root), device, tasks, few or {}, seed
        # one random stream per task: a task sees the same batches in joint and single runs
        self.rngs = {t: np.random.default_rng([seed, i]) for i, t in enumerate(task_order())}
        self.gens = {t: torch.Generator(device).manual_seed(1000 * seed + i + 1) for i, t in enumerate(task_order())}
        self.cpu_gens = {t: torch.Generator().manual_seed(1000 * seed + i + 1) for i, t in enumerate(task_order())}
        self._pin: dict[tuple, list[tuple[torch.Tensor, torch.cuda.Event]]] = {}
        self._pin_i: dict[tuple, int] = {}
        self._copy_stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        self.picked: dict[str, list] = {}  # the source images of --few
        self.x: dict[str, torch.Tensor] = {}
        self.known: dict[str, torch.Tensor] = {}
        self.meta: dict[str, tuple[torch.Tensor, ...]] = {}
        self.y: dict[str, torch.Tensor] = {}
        self.label: dict[str, torch.Tensor] = {}
        self.map: dict[str, torch.Tensor] = {}
        self.valid: dict[str, torch.Tensor] = {}
        self.raw: dict[str, dict[str, np.ndarray]] = {}  # evaluation splits of the plug-ins, for their score()
        if "ctf" in tasks or "fill" in tasks:
            d = _load_tem(root, want_mixed="fill" in tasks)
            for split, pre in (("train", ""), ("val", "val_")):
                lab = d[pre + "lab"]
                self._put("ctf", split, d[pre + "x"], ctf_targets(lab[:, 0], lab[:, 1], lab[:, 2]),
                          meta=tem_meta(lab))
            if "fill" in tasks:
                self._put("sim", "train", d["mixed"], meta=tem_meta(d["mixed_lab"]))
                for split, f in (("train", "train_xl"), ("val", "dev_cal")):
                    with np.load(root / f"real_corpus/{f}.npz") as z:
                        # codes of the stored files; 2 is TEM or STEM
                        m = np.array(["", "SEM", "EM", "SPM", "STEM", "holography"])[z["modalities"]]
                        if "weight" in z:
                            # the WSe2 pictures are those of challenge 1.25: its training pictures count only if that task is trained
                            train = np.random.default_rng(125).permutation(np.arange(1, 108))[:85] if "defects" in tasks else []
                            ok = ["wse2" not in str(s).lower() or int(re.search(r"(\d+)\D*$", str(s))[1]) in train for s in z["sources"]]
                            self.fill_weight = torch.from_numpy(np.where(ok, z["weight"], 0))
                        self._put("fill", split, z["images"], meta={"modality": m, "pixel_nm": None,
                                                                        "kV": np.where(m == "SPM", np.inf, np.nan)})
        if "diff" in tasks:
            d = _load_diff(root)
            for split, pre in (("train", ""), ("val", "val_")):
                lab = d[pre + "lab"]
                self._put("diff", split, d[pre + "x"], (lab[:, 3:4] - 1) / 0.05, {"camera_mm": lab[:, 1]}, lab[:, 0],
                          {"modality": "TEM", "kV": None, "dose": no_noise_is_nan(lab[:, 2])})
        if "ronch" in tasks:
            d = _load_ronch(root)
            for split, pre in (("train", ""), ("val", "val_")):
                self._put("ronch", split, d[pre + "x"], d[pre + "y"], meta={"modality": "STEM", "kV": None})
        for t in [t for t in tasks if t in PLUGINS]:
            for split in ("train", "val", "test"):
                if (f := root / f"tasks/{t}/{split}.npz").exists():
                    self._load_plugin(t, split, f)

    def _load_plugin(self, task: str, split: str, file: Path) -> None:
        with np.load(file) as z:
            d = {k: z[k] for k in z.files}
        if split == "train" and task in self.few:  # only the crops of a few source images; the seed picks them, 5 contain the 1
            source = d.get("source", np.arange(len(d["x"])))
            self.picked[task] = np.random.default_rng([self.seed, 77]).permutation(np.unique(source))[: self.few[task]].tolist()
            keep = np.isin(source, self.picked[task])
            d = {k: v[keep] for k, v in d.items()}
        for source, level in TASKS[task].get("derive", {}).values():  # one more picture from a stored one
            i = [n for n in TASKS[task]["maps"] if n not in TASKS[task]["derive"]].index(source)
            d["map"] = np.concatenate([d["map"], (d["map"][:, i : i + 1] > level).astype(d["map"].dtype)], 1)
        k, s, x = f"{task}/{split}", TASKS[task], d["x"]
        n, hw = len(x), x.shape[2:]
        assert x.dtype == np.uint8 and x.ndim == 4 and x.shape[1] <= 8 and hw[0] == hw[1] and hw[0] % 16 == 0, k
        self.x[k] = self._dev(x)
        self.meta[k] = tuple(map(self._dev, describe(s["meta"], n, d)))
        for key, names, store, dtype in (("known", s["known"], self.known, np.float32), ("y", s["ask"], self.y, np.float32),
                                         ("label", s["classes"], self.label, np.int64), ("map", s["maps"], self.map, None)):
            assert bool(names) == (key in d), f"{k}: {key} does not match SPEC"
            if names:
                a = d[key]
                assert a.shape == (n, len(names), *(hw if key == "map" else ())), f"{k}: {key} has shape {a.shape}"
                assert key == "y" or np.isfinite(a).all(), f"{k}: {key} is not finite"
                if key == "known":
                    a = a[:, [not c.startswith("_") for c in names]]
                    if not a.shape[1]:
                        continue
                store[k] = self._dev(a if dtype is None else a.astype(dtype))
        if "valid" in d:
            self.valid[k] = self._dev(d["valid"])
        if split != "train":
            self.raw[k] = d

    def _dev(self, a: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(a))
        # Image/map arrays (3D+) stay in CPU memory to save GPU VRAM; small label/known arrays sit on device.
        return t if t.ndim >= 3 else t.to(self.device)

    def _pin_buf(self, shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, torch.cuda.Event]:
        key = (shape, dtype)
        ring = self._pin.get(key)
        if ring is None:
            ring = [(torch.empty(shape, dtype=dtype, pin_memory=True), torch.cuda.Event()) for _ in range(4)]
            self._pin[key] = ring
            self._pin_i[key] = 0
        i = self._pin_i[key]
        self._pin_i[key] = (i + 1) % len(ring)
        buf, ev = ring[i]
        ev.synchronize()
        return buf, ev

    def _gather(self, t: torch.Tensor, idx_cpu: torch.Tensor, idx_dev: torch.Tensor | None = None) -> torch.Tensor:
        if t.device.type == self.device.type:
            return t[idx_cpu if idx_dev is None else idx_dev]
        if self.device.type != "cuda":
            return t[idx_cpu]
        buf, ev = self._pin_buf((len(idx_cpu), *t.shape[1:]), t.dtype)
        torch.index_select(t, 0, idx_cpu, out=buf)
        with torch.cuda.stream(self._copy_stream):
            out = buf.to(self.device, non_blocking=True)
            ev.record(self._copy_stream)
        torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
        out.record_stream(torch.cuda.current_stream(self.device))
        return out

    def _put(self, task, split, x, y=None, known=None, label=None, meta=None) -> None:
        k = f"{task}/{split}"
        self.x[k] = self._dev(x if x.ndim == 4 else x[:, None])
        self.meta[k] = tuple(map(self._dev, describe(meta or {}, len(x))))
        if y is not None:
            self.y[k] = self._dev(y.astype(np.float32))
        if label is not None:
            self.label[k] = self._dev(label.astype(np.int64)[:, None])
        if known:
            self.known[k] = self._dev(np.stack([scale_known(n, v) for n, v in known.items()], 1))

    def n(self, key: str) -> int:
        return len(self.x[key])

    def get(self, task: str, split: str, idx, obs: torch.Tensor | None = None) -> dict:
        """A batch without augmentation; `obs` adds holes."""
        k = f"{task}/{split}"
        idx_cpu = torch.as_tensor(idx, dtype=torch.long, device="cpu")
        idx_dev = idx_cpu.to(self.device, non_blocking=True) if self.device.type == "cuda" else idx_cpu
        o = None if obs is None else obs.to(self.device)
        return {
            "task": task,
            "x": standardize(self._gather(self.x[k], idx_cpu, idx_dev), o),
            "obs": o,
            "known": self._gather(self.known[k], idx_cpu, idx_dev) if k in self.known else None,
            "meta": tuple(self._gather(m, idx_cpu, idx_dev) for m in self.meta[k]),
            "y": self._gather(self.y[k], idx_cpu, idx_dev) if k in self.y else None,
            "label": self._gather(self.label[k], idx_cpu, idx_dev) if k in self.label else None,
            "map": self._scaled_map(task, self._gather(self.map[k], idx_cpu, idx_dev)) if k in self.map else None,
            "valid": self._gather(self.valid[k], idx_cpu, idx_dev).float() if k in self.valid else None,
        }

    def _scaled_map(self, task: str, m: torch.Tensor) -> torch.Tensor:
        mean, std = torch.tensor(list(TASKS[task]["maps"].values()), device=m.device, dtype=torch.float32).T[:, :, None, None]
        return (m.float() - mean) / std

    def train_batch(self, task: str, size: int, step: int) -> dict:
        rng, gen, cgen = self.rngs[task], self.gens[task], self.cpu_gens[task]
        if task == "fill":
            if step % 2 and step % 8 != 1:  # holes in the images of the other tasks, half of the time crystals
                sources = [s for s in self.self_sources() if s not in ("fill", "ctf")] or ["fill"]
                crystals = [s for s in sources if s in ("crystal", "lattice", "spacing")]
                x, meta = self._any_image(size, rng, cgen, crystals if crystals and rng.random() < 0.5 else sources)
                obs = (make_discs if rng.random() < 0.5 else make_holes)(size, x.shape[-1], gen)
                return self._hide_meta({"task": "fill", "x": standardize(x, obs), "obs": obs, "known": None, "meta": meta,
                                        "y": None, "label": None, "map": None, "valid": None}, gen)
            return self._hide_meta(self._fill_batch(size, real=step % 2 == 0, rng=rng, gen=gen, cgen=cgen), gen)
        if task == "self":  # every third batch from the real corpus, the others from the datasets of the other tasks
            sources = self.self_sources()
            return self_batch(*self._any_image(size, rng, cgen, ["fill"] if step % 3 == 0 and "fill" in sources else sources), gen)
        holes = task == "ctf" and rng.random() < MASKED_CTF
        idx = torch.randint(self.n(f"{task}/train"), (size,), generator=cgen)
        obs = make_holes(size, 224, gen) if holes else None
        b = self.get(task, "train", idx, obs)
        if task == "diff" or TASKS[task].get("dihedral"):
            k, flip = int(rng.integers(4)), rng.random() < 0.5
            for n in ("x", "map", "valid"):
                if b[n] is not None:
                    b[n] = torch.rot90(b[n], k, (-2, -1))
                    b[n] = b[n].flip(-1) if flip else b[n]
        if s := TASKS[task].get("one_of") and [n for n in TASKS[task]["maps"] if n not in TASKS[task].get("never_ask", [])]:
            b = one_picture(b, s[int(rng.integers(len(s)))])
        if task == "ctf":  # a quarter turn reverses the astigmatism, a mirror image reverses its 45 degree part
            k, flip = int(rng.integers(4)), rng.random() < 0.5
            for n in ("x", "obs") if holes else ("x",):
                b[n] = torch.rot90(b[n], k, (-2, -1))
                b[n] = b[n].flip(-1) if flip else b[n]
            q = 1 - 2 * (k % 2)
            b["y"] = b["y"] * torch.tensor([1, q, -q if flip else q], device=self.device)
        return self._hide_meta(b, gen)

    def self_sources(self, split: str = "train") -> list[str]:
        return [s for s in SELF_SOURCES if f"{s}/{split}" in self.x]

    def _any_image(self, size: int, rng: np.random.Generator, cgen: torch.Generator, sources: list[str]) -> tuple:
        """Training images of one randomly chosen dataset, turned at random, with their description."""
        s = sources[int(rng.integers(len(sources)))]
        k = f"{s}/train"
        idx = torch.multinomial(self.fill_weight, size, replacement=True, generator=cgen) if s == "fill" else \
            torch.randint(self.n(k), (size,), generator=cgen)
        x = self._dihedral(self._gather(self.x[k], idx)[:, :1], rng)
        return x, tuple(self._gather(m, idx, idx.to(self.device)) for m in self.meta[k])

    def self_val(self, n: int = 64) -> list[dict]:
        """The same damaged validation images every time: up to n per dataset."""
        out, gen = [], torch.Generator(self.device).manual_seed(11)
        for s in self.self_sources("val"):
            k = f"{s}/val"
            idx = torch.from_numpy(np.linspace(0, self.n(k) - 1, min(n, self.n(k))).astype(int))
            meta = tuple(self._gather(m, idx, idx.to(self.device)) for m in self.meta[k])
            out.append(self_batch(self._gather(self.x[k], idx)[:, :1], meta, gen))
        return out

    @staticmethod
    def _hide_meta(b: dict, gen: torch.Generator) -> dict:
        """Switch some known fields to unknown, so the model also works without them."""
        kind, value, state = b["meta"]
        hide = (torch.rand(state.shape, device=state.device, generator=gen) < HIDE_FIELD) & (state == KNOWN)
        hide_kind = torch.rand(kind.shape, device=kind.device, generator=gen) < HIDE_MODALITY
        b["meta"] = (kind.masked_fill(hide_kind, 0), value.masked_fill(hide, 0), state.masked_fill(hide, UNKNOWN))
        return b

    @staticmethod
    def _dihedral(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        x = torch.rot90(x, int(rng.integers(4)), (-2, -1))
        return x.flip(-1) if rng.random() < 0.5 else x

    def _fill_batch(self, size: int, real: bool, rng: np.random.Generator, gen: torch.Generator,
                    cgen: torch.Generator) -> dict:
        if real:
            idx = torch.multinomial(self.fill_weight, size, replacement=True, generator=cgen)
            idx_dev = idx.to(self.device, non_blocking=True) if self.device.type == "cuda" else idx
            x = self._dihedral(self._gather(self.x["fill/train"], idx).float(), rng)
            meta = tuple(self._gather(m, idx, idx_dev) for m in self.meta["fill/train"])  # the zoom below only matters once pixel sizes are known
            s = torch.where(
                torch.rand(size, device=self.device, generator=gen) < 0.5,
                1.0,
                0.55 + 0.45 * torch.rand(size, device=self.device, generator=gen),
            )
            shift = (1 - s)[:, None] * (2 * torch.rand(size, 2, device=self.device, generator=gen) - 1)
            theta = torch.zeros(size, 2, 3, device=self.device)
            theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = s, s, shift
            x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), "bilinear",
                              "border", align_corners=False)
        else:  # gold and mixed-specimen frames in proportion to their number
            a, b = self.x["ctf/train"], self.x["sim/train"]
            idx = torch.randint(len(a) + len(b), (size,), generator=cgen)
            in_a = idx < len(a)
            if self.device.type == "cuda" and a.device.type == "cpu":
                buf, ev = self._pin_buf((size, 1, a.shape[2], a.shape[3]), a.dtype)
                if in_a.any():
                    buf[in_a] = a[idx[in_a]]
                if (~in_a).any():
                    sb = b[idx[~in_a] - len(a)]
                    buf[~in_a] = sb if sb.ndim == 4 else sb[:, None]
                with torch.cuda.stream(self._copy_stream):
                    x = buf.to(self.device, non_blocking=True)
                    ev.record(self._copy_stream)
                torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
                x.record_stream(torch.cuda.current_stream(self.device))
            else:
                b4 = b if b.ndim == 4 else b[:, None]
                x = torch.where(in_a[:, None, None, None].to(a.device), a[idx.clamp_max(len(a) - 1)],
                                b4[(idx - len(a)).clamp_min(0)]).to(self.device)
            x = self._dihedral(x, rng)
            idx_dev = idx.to(self.device, non_blocking=True) if self.device.type == "cuda" else idx
            meta = tuple(torch.cat([m, n])[idx_dev] for m, n in zip(self.meta["ctf/train"], self.meta["sim/train"]))
        obs = make_holes(size, x.shape[-1], gen)
        return {"task": "fill", "x": standardize(x, obs), "obs": obs, "known": None, "meta": meta,
                "y": None, "label": None, "map": None, "valid": None}
