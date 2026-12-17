"""A 3D atom model of a single layer: positions from the image, heights from the known crystal structure of a named material.

All positions in the image are (row, col) in pixels; the model is in angstrom with x to the right, y up and z towards the viewer.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from engine import OutOfScope, period, repeats, standard_cell

# in-plane lattice constant and distance between the upper and lower atoms of one layer (angstrom), rounded textbook values
MATERIALS = {"WSe2": ("W", "Se", 3.28, 3.34), "WS2": ("W", "S", 3.15, 3.14), "MoS2": ("Mo", "S", 3.16, 3.17), "MoSe2": ("Mo", "Se", 3.29, 3.34),
             "graphene": ("C", "C", 2.46, 0.0), "hBN": ("B", "N", 2.50, 0.0)}
CHARGE = {"W": 74, "Mo": 42, "Se": 34, "S": 16, "C": 6, "N": 7, "B": 5}
LOOK = {"W": ((92, 148, 214), 0.95), "Mo": ((74, 178, 178), 0.92), "Se": ((244, 162, 60), 0.78), "S": ((246, 208, 70), 0.70), "C": ((120, 128, 140), 0.46),
        "B": ((240, 158, 148), 0.46), "N": ((92, 128, 232), 0.44), "X": ((150, 170, 200), 0.6)}  # colour, radius in angstrom
MOST_ATOMS = 1500
GOOD_MATCH = 0.75  # agreement of the average unit cell with the named material; 0.97 on real WSe2
GHOST = (255, 70, 84)


# ---------------------------------------------------------------- fit


def hexagonal(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Two lattice vectors (row, col) 60 degrees apart, and the agreement with the image."""
    found = standard_cell(img)
    if not found or found[2] != "hexagonal":
        raise OutOfScope("No hexagonal lattice fits this image, so no structure is built. All materials in the table are hexagonal. Try a sharper or larger crop without holes.")
    (a, b, _), fit, _ = found
    _, auto = repeats(img)
    c, side = len(auto) // 2, (a + b) / 2

    def ring(t):
        t = np.radians(np.asarray(t)[:, None] + np.arange(0, 360, 60))
        return side * np.stack([np.sin(t), np.cos(t)], -1)

    turns = np.arange(0, 60, 0.25)
    best = turns[np.argmax(map_coordinates(auto, np.moveaxis(ring(turns), -1, 0) + c, order=1).mean(1))]
    v = ring([best])[0][[0, 1]]
    for _ in range(3):  # climb to the peak of the autocorrelation next to each vector
        for i in (0, 1):
            g = np.stack(np.meshgrid(*[np.linspace(-0.12, 0.12, 13) * side] * 2, indexing="ij"), -1) + v[i]
            val = map_coordinates(auto, np.moveaxis(g, -1, 0) + c, order=1)
            v[i] = g[np.unravel_index(np.argmax(val), val.shape)]
    return v, fit


def clear_part(img: np.ndarray) -> tuple[tuple[slice, slice], np.ndarray, float]:
    """(window, vectors, agreement): the whole image if a hexagonal lattice fits it, else the half-size part where it fits best."""
    h, w = img.shape
    parts = [np.s_[y : y + h // 2, x : x + w // 2] for y in (0, h // 4, h - h // 2) for x in (0, w // 4, w - w // 2)] if min(h, w) >= 128 else []
    found = []
    for part in [np.s_[0:h, 0:w], *parts]:
        try:
            found.append((*hexagonal(img[part]), part))
        except OutOfScope as e:
            why = e
            continue
        if part == np.s_[0:h, 0:w]:
            break
    if not found:
        raise why
    v, fit, part = max(found, key=lambda f: f[1])
    return part, v, fit


def sites(v: np.ndarray, origin: np.ndarray, shape: tuple[int, int], frac: float) -> tuple[np.ndarray, np.ndarray]:
    """(cell indices, positions) of the atoms at frac * (v1 + v2) inside the image."""
    corners = np.array([(0, 0), (0, shape[1]), (shape[0], 0), shape], float)
    uv = (corners - origin) @ np.linalg.inv(v)
    i, j = (np.arange(np.floor(uv[:, k].min()) - 2, np.ceil(uv[:, k].max()) + 3) for k in (0, 1))
    n = np.stack(np.meshgrid(i, j, indexing="ij"), -1).reshape(-1, 2)
    p = (n + frac) @ v + origin
    ok = ((p >= 0) & (p <= np.array(shape) - 1)).all(1)
    return n[ok], p[ok]


def centres(smooth: np.ndarray, p: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """The brightest spot within `reach` px of each point, to a fraction of a pixel, and whether there is a clear one."""
    k = int(np.ceil(reach))
    off = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 2, indexing="ij"), -1).reshape(-1, 2)
    off = off[np.hypot(*off.T) <= reach]
    q = np.round(p).astype(int)[:, None] + off
    h, w = smooth.shape
    inside = ((q >= 1) & (q < [h - 1, w - 1])).all(-1)
    val = np.where(inside, smooth[q[..., 0].clip(0, h - 1), q[..., 1].clip(0, w - 1)], -np.inf)
    at = q[np.arange(len(q)), np.argmax(val, 1)]
    y, x = at.T
    y, x = y.clip(1, h - 2), x.clip(1, w - 2)
    peak = smooth[y, x] >= np.max([smooth[y + i, x + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)
    sub = []
    for lo, hi in ((smooth[y - 1, x], smooth[y + 1, x]), (smooth[y, x - 1], smooth[y, x + 1])):
        d = 2 * smooth[y, x] - lo - hi
        sub.append(np.where(d > 1e-9, 0.5 * (hi - lo) / np.where(d > 1e-9, d, 1), 0).clip(-0.5, 0.5))
    return np.stack([y, x], 1) + np.stack(sub, 1), peak


def fit_layer(img: np.ndarray, material: str) -> dict:
    """Places the lattice of `material` on the image. Raises OutOfScope if it does not fit."""
    one, two, _, _ = MATERIALS[material]
    part, v, cell_fit = clear_part(img)
    side = np.linalg.norm(v, axis=1).mean()
    smooth = gaussian_filter(img, max(0.09 * side, 0.8))
    flat = smooth - gaussian_filter(img, 1.5 * side)
    # the average unit cell, then both ways round: which of the two sites is which atom
    n = 24
    yx, clear = np.stack(np.mgrid[part], -1).reshape(-1, 2).astype(float), flat[part].ravel()

    def average(origin):
        uv = np.floor(((yx - origin) @ np.linalg.inv(v) % 1) * n).astype(int) % n
        k = uv[:, 0] * n + uv[:, 1]
        return (np.bincount(k, clear, n * n) / np.bincount(k, minlength=n * n).clip(1)).reshape(n, n)

    grid = np.stack(np.mgrid[:n, :n], -1) / n + 0.5 / n

    def drawn(w1, w2):
        out = 0
        for w, f in ((w1, 0.0), (w2, 1 / 3)):
            d = (grid - f + 0.5) % 1 - 0.5
            near = np.min([np.linalg.norm((d + [i, j]) @ v, axis=-1) for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)
            out = out + w * np.exp(-(near**2) / (2 * (0.16 * side) ** 2))
        return out - out.mean()

    z = [CHARGE[one] ** 1.7, CHARGE[two] ** 1.7 * (2 if MATERIALS[material][3] else 1)]
    z = np.array(z) / max(z)
    origin = np.zeros(2)
    cell = average(origin)
    best = (-1.0, False, origin)
    for flip in (False, True):
        t = drawn(*(z[::-1] if flip else z))
        c = np.fft.irfft2(np.fft.rfft2(cell - cell.mean()) * np.conj(np.fft.rfft2(t)), (n, n)) / (np.linalg.norm(cell - cell.mean()) * np.linalg.norm(t) + 1e-12)
        if c.max() > best[0]:
            best = float(c.max()), flip, np.array(np.unravel_index(np.argmax(c), c.shape)) / n
    origin = best[2] @ v
    for k in range(5):  # least squares over the bright spots near the sites, first in the clear part, then everywhere
        ns, ps = zip(*(sites(v, origin, img.shape, f) for f in (0.0, 1 / 3)))
        p = np.concatenate(ps)
        at, ok = centres(smooth, p, 0.22 * side)
        ok &= np.linalg.norm(at - p, axis=1) < (0.2 if k < 2 else 0.12) * side
        if k < 2:
            ok &= ((p >= [part[0].start, part[1].start]) & (p < [part[0].stop, part[1].stop])).all(1)
        if ok.sum() < 12:
            break
        m = np.concatenate([np.c_[a + f, np.ones(len(a))] for a, f in zip(ns, (0.0, 1 / 3))])
        x = np.linalg.lstsq(m[ok], at[ok], rcond=None)[0]
        v, origin = x[:2], x[2]
    cell = average(origin)
    match = [float(np.corrcoef(cell.ravel(), drawn(*w).ravel())[0, 1]) for w in (z, z[::-1])]
    flip = match[1] > match[0]
    sides = np.linalg.norm(v, axis=1)
    angle = float(np.degrees(np.arccos(v[0] @ v[1] / sides.prod())))
    if max(match) < GOOD_MATCH or abs(sides[0] / sides[1] - 1) > 0.06 or abs(angle - 60) > 3:
        raise OutOfScope(f"The lattice of {material} does not fit this image (agreement {max(match):.2f} of 1, needs {GOOD_MATCH}), so no structure is built. Check the material, or crop to a part with a clear lattice.")
    # flip: the atoms at 0 are the second element of the table
    return {"v": v, "origin": origin, "flip": flip, "match": max(match), "other_way": min(match), "cell_fit": cell_fit, "smooth": smooth, "side": float(sides.mean()), "angle": angle}


# ---------------------------------------------------------------- model


def build(img: np.ndarray, material: str, marks: np.ndarray, pixel_nm: float | None) -> dict:
    """The atoms of one layer of `material` in the image, with the marked defects. `marks` are the points of find_defects."""
    fit = fit_layer(img, material)
    one, two, a, thick = MATERIALS[material]
    side, smooth = fit["side"], fit["smooth"]
    measured = side * pixel_nm * 10 if pixel_nm else None
    if measured and abs(measured / a - 1) > 0.1:
        raise OutOfScope(f"The lattice in the image is {measured:.2f} angstrom wide, that of {material} is {a:.2f}. Either the material or the pixel size is wrong.")
    scale = pixel_nm * 10 if pixel_nm else a / side
    names = (two, one) if fit["flip"] else (one, two)
    el, p = [], []
    for name, f in zip(names, (0.0, 1 / 3)):
        q = sites(fit["v"], fit["origin"], img.shape, f)[1]
        p.append(q)
        el += [name] * len(q)
    if one == two:
        el = [one] * len(el)
    p, el, first = np.concatenate(p), np.array(el), np.repeat([0, 1], [len(q) for q in p])
    # no atoms where the image is dark over more than an atom's size: a hole
    mean, dark = gaussian_filter(img, 0.7 * side), np.percentile(smooth, 0.5)
    bright = mean[tuple(np.round(p).astype(int).T)] > dark + 0.3 * (np.median(mean) - dark)
    hole = float(1 - bright.mean())
    p, el, first = p[bright], el[bright], first[bright]
    at, ok = centres(smooth, p, 0.22 * side)
    ok &= np.linalg.norm(at - p, axis=1) < 0.15 * side
    over = mean[tuple(np.round(p).astype(int).T)] > dark + 1.5 * (np.median(mean) - dark)  # perhaps a second layer: its atoms shift the spots
    ok &= ~over
    status = np.zeros(len(p), int)  # 0 atom, 1 missing, 2 brighter than it should be
    level = map_coordinates(smooth, p.T, order=1)
    base = np.median(map_coordinates(smooth, sites(fit["v"], fit["origin"], img.shape, 2 / 3)[1].T, order=1))  # between the atoms
    lit = [float(np.median(level[first == k])) - base for k in (0, 1)]
    even = min(lit) / max(max(lit), 1e-9)  # 1: both kinds of column equally bright
    doubt = None
    if one == two and even < 0.85:
        doubt = f"The two atom positions differ in brightness ({even:.2f} of 1), which does not look like {material}."
    elif one != two and material != "hBN" and even > 0.93:
        doubt = f"Both atom positions are equally bright, which does not look like {material}."
    off = 0
    for m in marks:
        d = np.linalg.norm(p - m, axis=1)
        if not len(d) or d.min() > 0.4 * side:
            off += 1
            continue
        k = int(np.argmin(d))
        status[k] = 1 if level[k] < np.median(level[first == first[k]]) else 2
    ok &= status != 1
    place = np.where(ok[:, None], at, p)
    mid = np.array(img.shape) / 2
    xy = np.stack([place[:, 1] - mid[1], mid[0] - place[:, 0]], 1) * scale
    double = (el == two) & (thick > 0)  # an upper and a lower atom in one column
    xyz = np.concatenate([np.c_[xy, np.where(double, thick / 2, 0)], np.c_[xy[double], np.full(double.sum(), -thick / 2)]])
    take = np.concatenate([np.arange(len(p)), np.flatnonzero(double)])
    axis = fit["v"][0]
    return {"material": material, "xyz": xyz, "el": el[take], "status": status[take], "measured": ok[take], "elements": list(dict.fromkeys((one, two))), "unit": "angstrom",
            "bond": float(np.hypot(a / 3**0.5, thick / 2)), "turn": float(np.degrees(np.arctan2(-axis[0], axis[1]))), "size": float(max(img.shape) * scale), "fit": fit, "hole": hole, "second_layer": float(over.mean()), "doubt": doubt,
            "measured_constant": measured, "constant": a, "thickness": thick, "marks_off_site": off, "columns": len(p), "columns_measured": int(ok.sum()),
            "missing": [(str(e), *q) for e, q in zip(el[status == 1], place[status == 1])], "brighter": int((status == 2).sum()), "double": two if thick else None,
            "sides_known": one == two or fit["match"] - fit["other_way"] > 0.08, "px": place[take], "label": f"Positions from the image, heights from known {material}"}


def region(img: np.ndarray, material: str | None, marks: np.ndarray) -> tuple[slice, slice]:
    """The whole image if it has at most MOST_ATOMS atoms, else a square of about half as many around the most marks."""
    h, w = img.shape
    part = np.s_[(h - min(h, 400)) // 2 : (h + min(h, 400)) // 2, (w - min(w, 400)) // 2 : (w + min(w, 400)) // 2]
    if material:
        side = np.linalg.norm(clear_part(img[part])[1], axis=1).mean()
    else:
        side = period(img)[0] / np.sin(np.pi / 3)
    per_px = (3 if material and MATERIALS[material][3] else 2) / (side**2 * np.sin(np.pi / 3))
    if h * w * per_px <= MOST_ATOMS:
        return np.s_[0:h, 0:w]
    n = int(min(np.sqrt(MOST_ATOMS / 2 / per_px), h, w))
    c = np.array([h, w]) / 2
    if len(marks):
        near = np.abs(marks[:, None] - marks[None]).max(-1) < n / 2
        c = marks[near[np.argmax(near.sum(1))]].mean(0)
    y, x = (int(np.clip(round(v - n / 2), 0, m - n)) for v, m in zip(c, (h, w)))
    return np.s_[y : y + n, x : x + n]


def build_flat(img: np.ndarray, marks: np.ndarray, pixel_nm: float | None) -> dict:
    """Only what the image shows: one dot per bright spot, all at height 0, no element."""
    d, repeat = period(img)
    if repeat < 0.3:
        raise OutOfScope("No repeating atomic lattice found in this image, so no structure is built.")
    smooth = gaussian_filter(img, 0.1 * d)
    top = (smooth == maximum_filter(smooth, 2 * round(0.3 * d) + 1)) & (smooth > np.median(smooth))
    top[:2], top[-2:], top[:, :2], top[:, -2:] = False, False, False, False
    p = np.argwhere(top).astype(float)
    if len(p) < 12:
        raise OutOfScope("Too few atoms can be told apart in this image.")
    p = centres(smooth, p, 1.5)[0]
    near = float(np.median(np.sort(np.linalg.norm(p[:, None] - p[None], axis=-1), 1)[:, 1]))
    marks = np.array([m for m in marks if np.linalg.norm(p - m, axis=1).min() > 0.35 * near]).reshape(-1, 2)
    scale = pixel_nm * 10 if pixel_nm else 1.8 / near  # without a pixel size only the picture is scaled
    q, mid = np.concatenate([p, marks]), np.array(img.shape) / 2
    xyz = np.c_[(q[:, 1] - mid[1]) * scale, (mid[0] - q[:, 0]) * scale, np.zeros(len(q))]
    status = np.repeat([0, 1], [len(p), len(marks)])
    return {"material": "unknown", "xyz": xyz, "el": np.array(["X"] * len(q)), "status": status, "measured": status == 0, "elements": ["X"], "unit": "angstrom" if pixel_nm else "px", "bond": near * scale * 1.1,
            "turn": 0.0, "size": max(img.shape) * scale, "fit": None, "hole": 0.0, "second_layer": 0.0, "doubt": None, "missing": [("X", *m) for m in marks], "brighter": 0, "marks_off_site": 0, "columns": len(p), "columns_measured": len(p),
            "thickness": 0.0, "double": None, "px": q, "scale": scale, "label": "Positions from the image, heights not known (drawn flat)"}


def bonds(m: dict) -> np.ndarray:
    """Pairs of neighbouring atoms. Missing ones have no bonds."""
    from scipy.spatial import cKDTree

    pairs = cKDTree(m["xyz"]).query_pairs(m["bond"] * 1.18, output_type="ndarray")
    i, j = pairs.T if len(pairs) else (np.zeros(0, int),) * 2
    ok = (m["status"][i] != 1) & (m["status"][j] != 1)
    if len(m["elements"]) == 2:
        ok &= m["el"][i] != m["el"][j]
    return pairs[ok]


def to_xyz(m: dict, source: str) -> str:
    """Extended xyz: the atoms that are there. Any program that reads xyz takes the first four columns."""
    there = m["status"] != 1
    note = f'{m["label"]}. {len(m["missing"])} columns with missing atoms are left out. Image: {source}'.replace('"', "'")
    lines = [str(int(there.sum())), f'Properties=species:S:1:pos:R:3:from_image:I:1 pbc="F F F" comment="{note}"']
    return "\n".join(lines + [f"{e} {x:.3f} {y:.3f} {z:.3f} {int(k)}" for e, (x, y, z), k in zip(m["el"][there], m["xyz"][there], m["measured"][there])]) + "\n"


def scene(m: dict) -> dict:
    """What the live page draws."""
    return {"label": m["label"], "unit": m["unit"], "scale": m.get("scale", 1), "turn": m["turn"], "legend": legend(m), "elements": {e: {"colour": LOOK[e][0], "radius": LOOK[e][1]} for e in m["elements"]},
            "tilt": 55, "atoms": [[r(x), r(y), r(z), str(e), int(s)] for (x, y, z), e, s in zip(m["xyz"], m["el"], m["status"])], "bonds": bonds(m).tolist(), "size": r(m["size"])}


def r(v: float) -> float:
    return round(float(v), 2)


def legend(m: dict) -> list[list]:
    """(colour, words) for each kind of ball."""
    out = [[LOOK[e][0], "atom, element not known" if e == "X" else e] for e in m["elements"]]
    if m["missing"]:
        out.append([GHOST, "missing" + (f" ({m['double']} column: upper, lower or both)" if any(e == m["double"] for e, *_ in m["missing"]) else "")])
    if m["brighter"]:
        out.append([(255, 255, 255), "ring: brighter than it should be"])
    return out


# ---------------------------------------------------------------- pictures


@lru_cache(maxsize=512)
def ball(colour: tuple[int, int, int], d: int, shade: int, ghost: bool) -> Image.Image:
    """A lit sphere of d pixels. shade 0 (far) to 7 (near)."""
    n = max(d, 3)
    y, x = (np.mgrid[:n, :n] + 0.5 - n / 2) / (n / 2)
    rr = np.hypot(x, y)
    z = np.sqrt((1 - rr**2).clip(0))
    light = (-0.45 * x - 0.55 * y + 0.7 * z).clip(0)
    c = np.array(colour)[None, None] * (0.28 + 0.78 * light)[..., None] + 255 * 0.55 * (light.clip(0, 1) ** 22)[..., None]
    c = c * (0.5 + 0.5 * shade / 7)
    edge = ((1 - rr) * n / 2 + 0.5).clip(0, 1)
    if ghost:  # a glowing shell
        c = np.array(colour)[None, None] * np.ones((n, n, 1))
    alpha = edge * (0.30 + 0.70 * (rr.clip(0, 1) ** 4) if ghost else 1)
    return Image.fromarray(np.dstack([c.clip(0, 255), alpha * 255]).astype(np.uint8), "RGBA")


def turned(xyz: np.ndarray, turn: float, tilt: float) -> np.ndarray:
    """Screen right, screen up, towards the viewer. tilt 0 looks from above, 90 from the side."""
    t, p = np.radians([turn, tilt])
    x, y, z = xyz.T
    x, y = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    return np.stack([x, y * np.cos(p) + z * np.sin(p), -y * np.sin(p) + z * np.cos(p)], 1)


def render(m: dict, turn: float = 0.0, tilt: float = 0.0, px: int = 560) -> Image.Image:
    xyz, keep, span = m["xyz"], np.ones(len(m["xyz"]), bool), m["size"] * (1.04 if tilt < 1 else 1.38)
    if tilt > 85:  # a thin slice through the first missing atom, else through the middle, much enlarged
        gone = xyz[m["status"] == 1]
        mid = gone[np.argmin(np.hypot(*gone[:, :2].T))] if len(gone) else np.zeros(3)
        q = turned(xyz - [mid[0], mid[1], 0], turn, tilt)
        span = min(span, 9 * m["bond"])
        keep = (np.abs(q[:, 2]) < 1.3 * m["bond"]) & (np.abs(q[:, 0]) < span / 2)
    else:
        q = turned(xyz, turn, tilt)
    w = 2 * px  # drawn twice as large, then reduced
    far = 3.2 * span
    zoom = w / span * (far / (far - q[:, 2].clip(-span, span)))
    sx, sy = w / 2 + q[:, 0] * zoom, w / 2 - q[:, 1] * zoom
    depth = q[:, 2]
    lo, hi = depth[keep].min() if keep.any() else 0, depth[keep].max() if keep.any() else 1
    shade = np.clip((depth - lo) / max(hi - lo, 1e-6) * 7.99, 0, 7).astype(int) if hi - lo > 2 * m["thickness"] + 0.1 else np.full(len(depth), 7)
    im = Image.new("RGBA", (w, w), (16, 19, 24, 255))
    d = ImageDraw.Draw(im)
    b = bonds(m)
    b = b[keep[b].all(1)] if len(b) else b.reshape(0, 2)
    items = sorted([(depth[i], 1, i, 0) for i in np.flatnonzero(keep)] + [(min(depth[i], depth[j]), 0, i, j) for i, j in b], key=lambda t: t[:2])
    for _, is_atom, i, j in items:
        if not is_atom:
            g = 60 + 9 * int(min(shade[i], shade[j]))
            d.line((sx[i], sy[i], sx[j], sy[j]), fill=(g, g + 6, g + 14, 255), width=max(2, int(0.2 * zoom[i])))
            continue
        colour, radius = LOOK[m["el"][i]]
        gone = m["status"][i] == 1
        n = max(3, int(round(2 * radius * (1.25 if gone else 0.82) * zoom[i])))
        s = ball(GHOST if gone else colour, n, int(shade[i]), bool(gone))
        x, y = int(sx[i] - n / 2), int(sy[i] - n / 2)
        if -n < x < w and -n < y < w:
            im.alpha_composite(s.crop((max(-x, 0), max(-y, 0), n, n)), (max(x, 0), max(y, 0)))
            if m["status"][i] == 2:
                d.ellipse((x - 4, y - 4, x + n + 4, y + n + 4), outline=(255, 255, 255, 255), width=4)
    im = im.convert("RGB").resize((px, px), Image.LANCZOS)
    dress(im, m, span)
    return im


def dress(im: Image.Image, m: dict, span: float) -> None:
    """Legend, label and scale bar."""
    d, font, px = ImageDraw.Draw(im, "RGBA"), ImageFont.load_default(13), im.width
    rows = legend(m)
    wide = max(d.textlength(t, font=font) for _, t in rows) + 34
    d.rounded_rectangle((8, 8, 8 + wide, 14 + 19 * len(rows)), 6, fill=(16, 19, 24, 205))
    for k, (colour, words) in enumerate(rows):
        y = 12 + 19 * k
        d.ellipse((15, y + 3, 26, y + 14), **({"outline": tuple(colour), "width": 2} if colour == GHOST or words.startswith("ring") else {"fill": tuple(colour)}))
        d.text((33, y), words, (235, 238, 242), font=font)
    steps = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500])
    unit = span / m.get("scale", 1) if m["unit"] == "px" else span  # in angstrom, or in px of the image
    bar = int(steps[np.searchsorted(steps, unit * 0.28) - 1]) if unit * 0.28 > 1 else 1
    words = f"{bar} px" if m["unit"] == "px" else f"{bar / 10:g} nm"
    long = bar / unit * px
    d.rounded_rectangle((8, px - 36, px - 8, px - 8), 6, fill=(16, 19, 24, 205))
    d.rectangle((px - 18 - long, px - 16, px - 18, px - 13), fill=(235, 238, 242))
    d.text((px - 18 - long, px - 33), words, (235, 238, 242), font=font)
    d.text((16, px - 29), m["label"], (170, 180, 192), font=font)
