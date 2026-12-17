"""The model behind the tools: loads weights, cuts large images into overlapping tiles, returns arrays in the image's own units.

Nothing here knows about MCP, files or pictures. All functions take a 2D float array.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label, map_coordinates, maximum_filter, minimum_filter, zoom

from omnimic import model as model_module, weights
from omnimic.contracts import encode_uint8_robust, standardize
from omnimic.data import RONCH, RONCH_SCALE, TASKS, describe
from omnimic.model import OmniMic
from omnimic.tasks import MODALITIES
from omnimic.tasks.defects import peaks
from omnimic.tasks.lattice import MEAN, STD

SETTINGS = Path(__file__).parents[1] / "weights.json"
LOCK = threading.RLock()  # one model call at a time
_models: dict[str, tuple[OmniMic, dict]] = {}


class OutOfScope(ValueError):
    """The question cannot be answered for this image; the message says why and what to do."""


# ---------------------------------------------------------------- weights


def own_weights() -> str | None:
    """$OMNIMIC_WEIGHTS, unless it is empty or a setting that the desktop app left unfilled."""
    v = os.environ.get("OMNIMIC_WEIGHTS")
    return v if v and not v.startswith("${") else None


def run_folder(tool: str) -> Path:
    """Explicit local weights override the shared release."""
    settings = json.loads(SETTINGS.read_text())
    value = own_weights() or settings.get(tool) or settings["default"]
    return weights.path() if value == "core-1" else Path(value).expanduser()


def notes(tool: str) -> str:
    """What was measured with the weights in use, from weights.json; they say nothing about other weights."""
    if own_weights():
        return "not measured yet with these weights"
    return json.loads(SETTINGS.read_text()).get("tested", {}).get(tool, "not measured yet with these weights")


def get_model(tool: str, *tasks: str) -> OmniMic:
    """The model set for `tool`. At least one of `tasks` must be among the tasks it was trained on."""
    run = run_folder(tool)
    if not (run / "model.pt").exists():
        raise OutOfScope(f"No model weights at {run}/model.pt. Run demo/fetch.sh, or name another run folder in plugin/weights.json or OMNIMIC_WEIGHTS.")
    key = str(run.resolve())
    if key not in _models:
        try:
            m, a = OmniMic.from_run(run)
        except Exception as e:  # other questions or layers than this version of the code
            raise OutOfScope(f"The weights in {run} do not fit this version of the code ({type(e).__name__}: {str(e)[:200]}). Use the code they were trained with.") from e
        dev = os.environ.get("OMNIMIC_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        _models[key] = (m.to(dev).eval(), a)
    m, a = _models[key]
    trained = a["tasks"].split(",")
    if tasks and not set(tasks) & set(trained):
        raise OutOfScope(f"The weights in {run.name} were not trained for this question (needs {' or '.join(tasks)}; has {', '.join(trained)}).")
    model_module.DIRECT = -1.0 if "fine" in a else 0.0  # runs before c179ce6 asked for the average picture at t=0
    TASKS["self"]["spectrum"] = "root_maps" in a or "rope" in a or a.get("self_spectrum", False)  # shown to every model since 9724328, before only on request
    return m


def trained_on(tool: str) -> list[str]:
    get_model(tool)
    return _models[str(run_folder(tool).resolve())][1]["tasks"].split(",")


# ---------------------------------------------------------------- tiles


def tile_size(shape: tuple[int, int], size: int) -> int:
    return size if min(shape) >= size else 128


def corners(n: int, size: int) -> list[int]:
    return sorted({*range(0, n - size + 1, size // 2), n - size})


class Tiles:
    """Overlapping square tiles of an image, and the weighted average that puts them together again."""

    def __init__(self, shape: tuple[int, int], size: int):
        self.shape, self.size = shape, size
        self.full = tuple(max(n, size) for n in shape)  # small images are mirrored outwards
        self.at = [(r, c) for r in corners(self.full[0], size) for c in corners(self.full[1], size)]
        ramp = np.minimum(np.arange(size) + 1, size - np.arange(size)).clip(max=size // 4) / (size // 4)
        self.w = np.outer(ramp, ramp)

    def cut(self, a: np.ndarray) -> np.ndarray:
        a = np.pad(a, [(0, f - n) for f, n in zip(self.full, self.shape)], mode="reflect")
        return np.stack([a[r : r + self.size, c : c + self.size] for r, c in self.at])

    def join(self, parts: np.ndarray) -> np.ndarray:
        total, weight = np.zeros(self.full), np.zeros(self.full)
        for p, (r, c) in zip(parts, self.at):
            total[r : r + self.size, c : c + self.size] += self.w * p
            weight[r : r + self.size, c : c + self.size] += self.w
        return (total / weight)[: self.shape[0], : self.shape[1]]


def batch(task: str, x: torch.Tensor, meta: dict, obs: torch.Tensor | None = None, picture: str | None = None) -> dict:
    """A model batch for the uint8 views x (B,V,H,W)."""
    names = [picture] if picture else list(TASKS[task]["maps"])
    shape = (len(x), max(len(names), 1), *x.shape[-2:])
    return {"task": task, "x": standardize(x, obs), "obs": obs, "known": None, "y": None, "label": None, "valid": None,
            "meta": tuple(torch.from_numpy(v).to(x.device) for v in describe(meta, len(x))),
            **({"pictures": names} if picture else {}), "map": torch.zeros(shape, device=x.device) if names else None}


def draw_tiles(tool: str, task: str, img: np.ndarray, size: int, meta: dict, picture: str | None = None,
               obs: np.ndarray | None = None, mask_view: bool = False, steps: int = 0, seed: int = 0) -> tuple[Tiles, np.ndarray, np.ndarray | None]:
    """(tiles, average picture of every tile, one drawn picture of every tile or None), in the model's scaled units.

    Overlapping tiles start from the same noise, so that their drawn pictures agree where they overlap.
    """
    m = get_model(tool, task)
    dev = next(m.parameters()).device
    tiles = Tiles(img.shape, size)
    cut = tiles.cut(np.where(obs > 0, img, np.nan) if obs is not None else img)
    cut = np.stack([encode_uint8_robust(t)[0] for t in cut])
    holes = None if obs is None else tiles.cut(obs.astype(np.float32))
    noise = tiles.cut(np.random.default_rng(seed).normal(size=img.shape).astype(np.float32)) if steps else None
    mean, drawn = [], []
    n = 32 if size <= 128 else 8
    with LOCK, torch.no_grad():
        for i in range(0, len(cut), n):
            x = torch.from_numpy(cut[i : i + n])[:, None].to(dev).float()
            o = None if holes is None else torch.from_numpy(holes[i : i + n])[:, None].to(dev)
            b = batch(task, torch.cat([x, torch.full_like(x, 255)], 1) if mask_view else x, meta, o, picture)
            feat, _, _ = m.encode(b, None)
            mean.append(m.mean_picture(b, feat).float().cpu().numpy())
            if steps:
                y = torch.from_numpy(noise[i : i + n])[:, None].to(dev)
                for k in range(steps):
                    v = m.draw(b, feat, y, torch.full((len(y),), k / steps, device=dev))
                    y = y + ((v - y) / (steps - k) if m.endpoint else v / steps)
                drawn.append((y if o is None else torch.where(o > 0, b["x"], y)).float().cpu().numpy())
    return tiles, np.concatenate(mean), np.concatenate(drawn) if steps else None


def region_map(tool: str, task: str, picture: str, img: np.ndarray, size: int, meta: dict, mask_view: bool = False) -> np.ndarray:
    """One picture asked by name (a share between 0 and 1 for regions), joined over the image."""
    spec = TASKS[task]
    one = bool(spec.get("one_of"))
    tiles, mean, _ = draw_tiles(tool, task, img, size, meta, picture if one else None, mask_view=mask_view)
    c = 0 if one else list(spec["maps"]).index(picture)
    m, s = spec["maps"][picture]
    return tiles.join(mean[:, c] * s + m)


# ---------------------------------------------------------------- the questions


def repeats(img: np.ndarray) -> tuple[float, np.ndarray]:
    """(distance in px between lattice planes, autocorrelation for shifts up to half the image, 1 at its centre).

    The distance is the strongest peak of the power spectrum.
    """
    n = min(img.shape)
    a = img[:n, :n] - gaussian_filter(img[:n, :n], n / 12)
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
    win = np.hanning(n)
    p = gaussian_filter(np.abs(np.fft.rfft2(a * np.outer(win, win))) ** 2, 0.7) * ((f > 2.5 / n) & (f < 0.45))
    best = float(1 / f[np.unravel_index(np.argmax(p), p.shape)])
    g = gaussian_filter(a, max(0.12 * best, 0.8))  # shot noise would hide the repeat
    size = (2 * n, 2 * n)
    auto = np.fft.irfft2(np.abs(np.fft.rfft2(g - g.mean(), size)) ** 2, size)
    count = np.fft.irfft2(np.abs(np.fft.rfft2(np.ones((n, n)), size)) ** 2, size).clip(1)
    auto = np.fft.fftshift(auto / count)
    return best, auto[n // 2 : 3 * n // 2, n // 2 : 3 * n // 2] / auto[n, n]


def period(img: np.ndarray) -> tuple[float, float]:
    """(distance in px between lattice planes, how well the image repeats: 0 = not at all, 1 = exactly)."""
    best, auto = repeats(img)
    peak = (auto == maximum_filter(auto, 5)) & (np.hypot(*(np.indices(auto.shape) - len(auto) // 2)) > 0.7 * best)
    peak[[0, 1, -2, -1]] = peak[:, [0, 1, -2, -1]] = False
    top = np.sort(auto[peak])[-6:]  # +-3 directions
    return best, float(top.mean()) if len(top) else 0.0


def fit_cell(img: np.ndarray, short: float, long: float, angle: float) -> tuple[np.ndarray, float, float]:
    """Compares a cell (px, px, degrees) with the image, and refines it.

    Shifting the image by a true lattice vector gives the same image. Returns the refined cell, the agreement of the shifts at the cell's
    own vectors and at the refined ones (1 = as good as the best shift in the image). The direction of the cell is searched.
    """
    _, auto = repeats(img)
    best, c = period(img)[1], len(auto) // 2
    mult = np.array([(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2), (2, 1), (1, 2)])

    def agreement(cell, turn):
        a, b, g = cell[..., 0], cell[..., 1], np.radians(cell[..., 2])
        t = np.radians(turn)
        v = np.stack([np.stack([a * np.cos(t), a * np.sin(t)], -1), np.stack([b * np.cos(t + g), b * np.sin(t + g)], -1)], -2)
        at = np.einsum("mk,...kd->...md", mult, v)
        inside = np.abs(at).max(-1) < 0.85 * c
        val = map_coordinates(auto, np.moveaxis(at, -1, 0)[::-1] + c, order=1, mode="nearest")
        return np.where(inside[..., :2].all(-1), (val * inside).sum(-1) / inside.sum(-1).clip(1), -1)

    turns = np.arange(0, 180, 0.5)
    both = [np.array([short, long, g]) for g in (angle, 180 - angle)]  # a mirrored cell turns the other way round
    start = [agreement(np.broadcast_to(x, (len(turns), 3)), turns) for x in both]
    k = int(np.argmax([s.max() for s in start]))
    x, asked = np.append(both[k], turns[np.argmax(start[k])]), float(start[k].max())
    rng, top = np.random.default_rng(0), asked
    for width in np.geomspace(0.06, 0.002, 12):  # random search in a shrinking box around the best cell
        y = x + rng.normal(size=(600, 4)) * width * np.array([x[0], x[1], 40, 60])
        y = y[(np.abs(y[:, :2] / [short, long] - 1) < 0.15).all(1)]
        s = agreement(y[:, :3], y[:, 3])
        if len(s) and s.max() > top:
            x, top = y[np.argmax(s)], float(s.max())
    cell = np.array([x[0], x[1], max(x[2], 180 - x[2])])
    return cell, asked / max(best, 1e-6), top / max(best, 1e-6)


NO_LATTICE = 0.3  # repeat below which we say that there is no crystal lattice
EDGE_STEP = 1.0  # marks with a larger change of brightness around them sit on an edge and are not counted


def atomic_zoom(img: np.ndarray) -> tuple[float, float]:
    """Zoom that brings the atoms to the size seen in training, and the lattice distance in px. Raises when there is no lattice."""
    p, repeat = period(img)
    if repeat < NO_LATTICE:
        raise OutOfScope(f"No repeating atomic lattice found in this image (repeat {repeat:.2f} of 1, needs {NO_LATTICE}). "
                         "This tool is for atomic-resolution images of crystals.")
    return (1.0 if 8 <= p <= 33 else 14 / p), p


def defects(img: np.ndarray) -> dict:
    z, p = atomic_zoom(img)
    work = zoom(img, z, order=1) if z != 1 else img
    real = "defects" in trained_on("find_defects")
    get_model("find_defects", "crystal", "defects")
    # as in omnimic.full_defects: weights that saw real defects are asked "centre", the others "region"
    m = region_map("find_defects", "defects" if real else "crystal", "defects_spots" if real else "wafer_defect", work, 128,
                   {"modality": "STEM", "pixel_nm": None, "kV": None, "dose": None, **({"measured": 1.0} if real else {})}, mask_view=real)
    pts = peaks(m)
    inside = ((pts >= 4) & (pts <= np.array(work.shape) - 5)).all(1)
    pts = pts[inside]
    score = m[tuple(np.round(pts).astype(int).T)] if len(pts) else np.zeros(0)
    return {"points": pts / z, "score": score.clip(0, 1), "edge": brightness_step(img, pts / z, p) > EDGE_STEP, "map": m if z == 1 else zoom(m, np.array(img.shape) / m.shape, order=1),
            "period_px": p, "zoom": z}


def brightness_step(img: np.ndarray, pts: np.ndarray, period: float) -> np.ndarray:
    """How much the local mean brightness changes around each point, in units of the atoms' own contrast.

    At the rim of a hole or of a second layer it is above 1.4 (simulated graphene), at single defects below 0.6; on 12 real WSe2 images no mark reaches 0.7.
    """
    if not len(pts):
        return np.zeros(0)
    g, n = gaussian_filter(img, period), 2 * round(1.5 * period) + 1
    step = (maximum_filter(g, n) - minimum_filter(g, n)) / max(np.std(img - gaussian_filter(img, 2 * period)), 1e-9)
    return step[tuple(pts.astype(int).T)]


def discs(shape: tuple[int, int], pts: np.ndarray, radius: float) -> np.ndarray:
    """True inside a disc around each (row, col) point."""
    out, r = np.zeros(shape, bool), int(np.ceil(radius))
    for y, x in pts:
        a, b = max(int(y) - r, 0), max(int(x) - r, 0)
        yy, xx = np.ogrid[a : min(int(y) + r + 2, shape[0]), b : min(int(x) + r + 2, shape[1])]
        out[a : a + yy.shape[0], b : b + xx.shape[1]] |= (yy - y) ** 2 + (xx - x) ** 2 <= radius**2
    return out


def to_units(tiles: Tiles, parts: np.ndarray, like: np.ndarray, reference: np.ndarray, obs: np.ndarray | None = None) -> np.ndarray:
    """Standardised tile pictures -> one picture in the units of `like`; gain and offset of a tile come from its average picture."""
    cut = tiles.cut(like)
    seen = np.ones_like(cut, bool) if obs is None else tiles.cut(obs) > 0
    out = np.empty_like(parts, dtype=np.float64)
    for i, (p, r, c, s) in enumerate(zip(parts, reference, cut, seen)):
        r_, c_ = r[s], c[s]
        gain = max(((r_ - r_.mean()) * (c_ - c_.mean())).mean() / max(r_.var(), 1e-9), 0)
        out[i] = (p - r_.mean()) * gain + c_.mean()
    return tiles.join(out)


def restore(img: np.ndarray, sample: bool, seed: int = 0, microscope: str = "unknown", steps: int = 20) -> tuple[np.ndarray, np.ndarray | None]:
    """(average picture, one drawn picture or None), in the units of the image."""
    meta = {"modality": microscope, "pixel_nm": None, "kV": None, "dose": None}
    tiles, mean, drawn = draw_tiles("restore", "self", img, tile_size(img.shape, 256), meta, steps=steps if sample else 0, seed=seed)
    mean = mean[:, 0]
    return to_units(tiles, mean, img, mean), None if drawn is None else to_units(tiles, drawn[:, 0], img, mean)


def fill(img: np.ndarray, missing: np.ndarray, sample: bool, seed: int = 0, microscope: str = "unknown", size: int = 256) -> np.ndarray:
    """The image with new pixels where `missing`; every other pixel is returned unchanged."""
    obs = (~missing).astype(np.float32)
    tiles, mean, drawn = draw_tiles("repair", "fill", img, tile_size(img.shape, size), {"modality": microscope, "pixel_nm": None, "kV": None, "dose": None},
                                    obs=obs, steps=20 if sample else 0, seed=seed)
    cut, holes = tiles.cut(np.where(missing, 0, img)), tiles.cut(obs) > 0
    parts = (drawn if sample else mean)[:, 0].astype(np.float64)
    for p, c, h in zip(parts, cut, holes):  # undo the standardisation of the tile: the model saw clipped, scaled measured pixels
        if h.any():
            q, lo, scale = encode_uint8_robust(np.where(h, c, np.nan))
            q = q.astype(np.float64)
            p[:] = (p * max(q[h].std(), 1e-6) + q[h].mean()) / 255 * scale + lo
    return np.where(missing, tiles.join(parts), img)


def look(img: np.ndarray) -> dict:
    """Kind of microscope, blur, noise and pixel size, from up to nine crops; the spread over the crops comes with each number."""
    m = get_model("describe", "self")
    size = tile_size(img.shape, 256)
    tiles = Tiles(img.shape, size)
    keep = np.unique(np.linspace(0, len(tiles.at) - 1, 9).round().astype(int))
    cut = np.stack([encode_uint8_robust(t)[0] for t in tiles.cut(img)[keep]])
    with LOCK, torch.no_grad():
        x = torch.from_numpy(cut)[:, None].to(next(m.parameters()).device).float()
        _, y, logits = m.encode(batch("self", x, {"pixel_nm": None, "kV": None, "dose": None}), None)
    y, prob = y.cpu().numpy(), logits[:, 0].softmax(-1).mean(0).cpu().numpy()
    names = TASKS["self"]["ask"]
    col = lambda n: y[:, names.index(n)]  # noqa: E731
    mid = lambda v: (float(np.median(v)), float(np.percentile(v, 84) - np.percentile(v, 16)) / 2)  # noqa: E731
    sigma = mid((col("self_blur") * 1.3 + 1.5).clip(0))
    ax, ay = float(np.median(col("self_blur_x"))) * 0.35, float(np.median(col("self_blur_y"))) * 0.35
    kinds = {MODALITIES[i]: round(float(prob[i]), 3) for i in np.argsort(-prob)[:3] if prob[i] > 0.01}
    return {"kinds": kinds, "blur_px": sigma, "blur_stretch": (float(np.hypot(ax, ay)), float(np.degrees(np.arctan2(ay, ax)) / 2 % 180)),
            "counts": tuple(10 ** (np.array(mid(col("self_dose"))) * 0.6 + np.array([1, 0]))),
            "pixel_nm": tuple(10 ** (np.array(mid(col("self_pixel"))) - np.array([0.7, 0]))), "crops": len(keep)}


REGIONS = {  # what -> (task, picture, kind of crop, colour name)
    "atoms": ("crystal", "crystal_atom_regions", "atomic"),
    "atom_columns": ("crystal", "spacing_spots", "atomic"),
    "bacteria": ("bacteria", "bacteria_outer", "wide"),
    "bacteria_inner": ("bacteria", "bacteria_inner", "wide"),
    "basal_lamina": ("membrane", "membrane_mask", "wide"),
    "chip_defect": ("wafer", "wafer_defect", "wide"),
    "steel_ferrite": ("steel", "steel_ferrite", "wide"),
    "steel_martensite": ("steel", "steel_martensite", "wide"),
    "steel_damage": ("steel", "steel_damage", "wide"),
}


def outline(img: np.ndarray, what: str, pixel_nm: float | None, window_px: int | None) -> dict:
    """Map of the asked region, its outline and its parts. `window_px` of the image are seen at once (wide questions)."""
    task, picture, how = REGIONS[what]
    if what == "atom_columns" and pixel_nm and 0.007 <= pixel_nm <= 0.014 and "spacing" in trained_on("outline"):
        task, p, z, work, size = "spacing", atomic_zoom(img)[1], 1.0, img, 128  # trained for exact positions at this pixel size
    elif how == "atomic":
        z, p = atomic_zoom(img)
        work, size = (zoom(img, z, order=1) if z != 1 else img), 128
    else:
        window = window_px or min(*img.shape, 1024 if task != "steel" else 256)
        z, p, size = 256 / window, None, 256
        work = zoom(gaussian_filter(img, 0.35 / z) if z < 1 else img, z, order=1) if abs(z - 1) > 0.01 else img
    modality = TASKS[task]["meta"]["modality"]
    px = pixel_nm / z if pixel_nm and "pixel_nm" in TASKS[task]["meta"] else None
    meta = {k: v for k, v in (("modality", modality), ("pixel_nm", px), ("kV", None), ("dose", None)) if k in TASKS[task]["meta"]}
    m = region_map("outline", task, picture, work, size, meta)
    pts = peaks(m) / z if what == "atom_columns" else None
    m = m if m.shape == img.shape else zoom(m, np.array(img.shape) / m.shape, order=1)
    mask = m > 0.5
    parts, n = label(mask)
    area = np.bincount(parts.ravel(), minlength=n + 1)[1:]
    small = area < max(4, 12 / z**2)
    mask &= ~np.isin(parts, np.flatnonzero(small) + 1)
    return {"map": m, "mask": mask, "areas_px": np.sort(area[~small])[::-1], "points": pts, "zoom": z, "period_px": p}


def standard_cell(img: np.ndarray) -> tuple[np.ndarray, float, str] | None:
    """The smallest hexagonal or square cell that fits the image, from the Fourier transform alone: (cell, agreement, name)."""
    d = period(img)[0]
    for name, side, angle in (("hexagonal", d / np.sin(np.pi / 3), 120.0), ("square", d, 90.0), ("hexagonal", 2 * d, 120.0), ("square", 2**0.5 * d, 90.0)):
        cell, _, fit = fit_cell(img, side, side, angle)
        if fit > CELL_FITS and abs(cell[0] / cell[1] - 1) < 0.03 and abs(cell[2] - angle) < 1.5:
            return cell, fit, name
    return None


CELL_FITS = 0.95  # agreement above which a cell is right: on 40 validation images all such cells were within 0.08 A


def lattice(img: np.ndarray, pixel_nm: float | None) -> dict:
    """In-plane unit cell from windows of 1.28 nm, the field of view seen in training, over the image."""
    m = get_model("lattice", "lattice")
    _, p = atomic_zoom(img)
    angstrom = 10 * pixel_nm if pixel_nm else 3.0 / p  # without a scale: call the strongest repeat 3 A, then report pixels
    window = 12.8 / angstrom
    view = min(window, *img.shape)
    use = 12.8 / 256 if view == window else view * angstrom / 256  # A per pixel of what the model sees
    if not 0.033 <= use <= 0.067:
        raise OutOfScope(f"The image shows only {view * angstrom / 10:.2f} nm. The lattice question needs a field of view of 0.9 nm or more at this pixel size.")
    side = int(round(view))
    at = [(r, c) for r in np.linspace(0, img.shape[0] - side, 3).astype(int) for c in np.linspace(0, img.shape[1] - side, 3).astype(int)]
    cut = [zoom(img[r : r + side, c : c + side], 256 / side, order=3) for r, c in sorted(set(at))]
    x = np.stack([encode_uint8_robust(np.pad(t[:256, :256], [(0, 256 - min(256, n)) for n in t.shape], mode="edge"))[0] for t in cut])
    with LOCK, torch.no_grad():
        t = torch.from_numpy(x)[:, None].to(next(m.parameters()).device).float()
        _, y, logits = m.encode(batch("lattice", t, {"modality": "STEM", "pixel_nm": use / 10, "kV": None}), None)
    y = y.cpu().numpy() * STD + MEAN
    prob = logits[:, 0, :4].softmax(-1).mean(0).cpu().numpy()
    mid, spread = np.median(y, 0), y.std(0)
    return {"short": mid[0], "long": mid[1], "angle": mid[2], "spread": spread, "angstrom_per_px": angstrom, "windows": len(x), "window_px": side,
            "system": dict(zip(("square", "rectangular", "hexagonal", "oblique or centred"), np.round(prob, 3).tolist())), "example": x[len(x) // 2]}


LENS = ["defocus_nm", "A1_x_nm", "A1_y_nm", "B2_x_nm", "B2_y_nm", "A2_x_nm", "A2_y_nm", "C3_um", "A3_x_um", "A3_y_um"]
assert len(LENS) == len(RONCH)


def lens_errors(three: list[np.ndarray]) -> np.ndarray:
    """Ronchigrams at the present focus, +30 nm and -30 nm -> the ten remaining lens errors, in the units of LENS."""
    m = get_model("lens", "ronch")
    dev = next(m.parameters()).device
    views = []
    for a in three:
        t = torch.nn.functional.interpolate(torch.from_numpy(np.asarray(a, np.float32))[None, None], size=(224, 224), mode="bilinear", align_corners=False)
        views.append(encode_uint8_robust(t[0, 0].numpy())[0])
    with LOCK, torch.no_grad():
        x = torch.from_numpy(np.stack(views))[None].to(dev).float()
        _, y, _ = m.encode(batch("ronch", x, {"modality": "STEM", "kV": None}), None)
    return y[0].cpu().numpy() * RONCH_SCALE
