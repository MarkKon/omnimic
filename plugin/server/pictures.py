"""Reading image files, and drawing the labelled pictures that people and Claude look at."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine import OutOfScope

Image.MAX_IMAGE_PIXELS = 10**8
INK, PAPER, ACCENT, DIM = (235, 238, 242), (16, 19, 24), (255, 170, 60), (140, 150, 162)
LARGEST = 4096


def _load(p: Path) -> np.ndarray:
    kind = p.suffix.lower()
    if kind == ".npy":
        a = np.load(p, allow_pickle=False)
    elif kind in (".tif", ".tiff"):
        import tifffile

        a = tifffile.imread(p)
    elif kind in (".png", ".jpg", ".jpeg", ".bmp"):
        a = np.asarray(Image.open(p))
        if a.ndim == 2 and Image.open(p).mode == "P":
            a = np.asarray(Image.open(p).convert("L"))
    else:
        raise OutOfScope(f"{p.name}: can read png, jpg, tif and npy files. Export instrument formats such as dm4 or emd to tif first.")
    return a


def read(path: str, allow_missing: bool = False) -> np.ndarray:
    """A png, jpg, tif or npy file as a 2D float array."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise OutOfScope(f"{p.absolute()} is a folder; give one image file." if p.is_dir() else f"No file at {p.absolute()}.")
    try:
        a = _load(p)
    except OutOfScope:
        raise
    except Exception as e:
        raise OutOfScope(f"{p.name} cannot be read; it may be damaged or not really a {p.suffix[1:]} file ({type(e).__name__}).") from e
    a = np.squeeze(np.asarray(a))
    if a.ndim == 3 and a.shape[-1] in (2, 3, 4):  # colour; the alpha channel is dropped
        a = a[..., :3].mean(-1) if a.shape[-1] > 2 else a[..., 0]
    if a.ndim != 2 or a.dtype.kind not in "uifb":
        raise OutOfScope(f"{p.name} has shape {a.shape} and type {a.dtype}; these tools take one 2D image. Save a single frame first.")
    a = a.astype(np.float64)
    bad = ~np.isfinite(a)
    if bad.any() and not allow_missing:
        raise OutOfScope(f"{p.name} has {bad.sum()} pixels without a value. Fill them first with repair_regions.")
    if min(a.shape) < 64:
        raise OutOfScope(f"{p.name} is {a.shape[1]} x {a.shape[0]} px; at least 64 x 64 is needed.")
    if max(a.shape) > LARGEST:
        raise OutOfScope(f"{p.name} is {a.shape[1]} x {a.shape[0]} px; the limit is {LARGEST} px a side. Crop it or bin it first.")
    if np.ptp(a[~bad]) == 0 if (~bad).any() else True:
        raise OutOfScope(f"{p.name} has the same value everywhere, so there is nothing to analyse.")
    return a


def about(path: str) -> dict:
    """What this plugin wrote into a tif next to the pixels: pixel_nm and, for a crop, where it comes from. Empty for other files."""
    p = Path(path).expanduser()
    if p.suffix.lower() not in (".tif", ".tiff") or not p.is_file():
        return {}
    import tifffile

    try:
        with tifffile.TiffFile(p) as f:
            return dict(json.loads(f.pages[0].description)["omnimic"])
    except (ValueError, KeyError, TypeError):
        return {}


def framed(rgb: np.ndarray, box: tuple[int, int, int, int], px: int = 560) -> Image.Image:
    """The whole picture with a frame around box (x, y, width, height)."""
    im = plain(rgb, np.zeros((0, 2)), px=px)
    s, (x, y, w, h) = px / max(rgb.shape[:2]), box
    ImageDraw.Draw(im).rectangle((x * s, y * s, (x + w) * s - 1, (y + h) * s - 1), outline=ACCENT, width=6)
    return im


def levels(a: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(a, [0.5, 99.5])
    return float(lo), float(hi if hi > lo else lo + 1)


def grey(a: np.ndarray, lo_hi: tuple[float, float] | None = None) -> np.ndarray:
    lo, hi = lo_hi or levels(a)
    g = np.nan_to_num(np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, 2)


def tint(rgb: np.ndarray, mask: np.ndarray, colour=ACCENT, share: float = 0.35) -> np.ndarray:
    """Colours a region and draws its edge."""
    from scipy.ndimage import binary_erosion

    out = rgb.astype(np.float32)
    out[mask] = (1 - share) * out[mask] + share * np.array(colour)
    edge = mask & ~binary_erosion(mask, iterations=max(1, min(mask.shape) // 400))
    out[edge] = colour
    return out.astype(np.uint8)


def detail(shape: tuple[int, int], pts: np.ndarray | None, side: int = 224) -> tuple[slice, slice]:
    """A window to zoom into: where most of the points are, else the middle."""
    side = min(side, *shape)
    centre = np.array(shape) / 2
    if pts is not None and len(pts):
        near = (np.abs(pts[:, None] - pts[None]).max(-1) < side / 2).sum(1)
        centre = pts[np.argmax(near)]
    r, c = (int(np.clip(round(v - side / 2), 0, n - side)) for v, n in zip(centre, shape))
    return np.s_[r : r + side, c : c + side]


def panel(rgb: np.ndarray, title: str, px: int = 420, circles: np.ndarray | None = None, radius: float = 0, note: str = "", faint: np.ndarray | None = None) -> Image.Image:
    """One square picture with its title above. `circles` are (row, col) in the pixels of rgb, `faint` the ones that are not counted."""
    h, w = rgb.shape[:2]
    s = px / max(h, w)
    im = Image.fromarray(rgb).resize((round(w * s), round(h * s)), Image.LANCZOS if s < 1 else Image.BICUBIC)
    bar = 30
    out = Image.new("RGB", (px, px + bar), PAPER)
    out.paste(im, ((px - im.width) // 2, bar + (px - im.height) // 2))
    d = ImageDraw.Draw(out)
    d.text((6, 6), title, INK, font=ImageFont.load_default(16))
    if note:
        box = d.textbbox((8, px + bar - 22), note, font=ImageFont.load_default(13))
        d.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=PAPER)
        d.text((8, px + bar - 22), note, DIM, font=ImageFont.load_default(13))
    if circles is not None:
        r = max(radius * s, 4)
        x0, y0 = (px - im.width) // 2, bar + (px - im.height) // 2
        for pts, colour in ((faint, DIM), (circles, ACCENT)):
            for y, x in pts if pts is not None else ():
                cx, cy = x0 + (x + 0.5) * s, y0 + (y + 0.5) * s
                d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=colour, width=2 if r > 6 else 1)
    return out


def plain(rgb: np.ndarray, circles: np.ndarray | None = None, radius: float = 0, faint: np.ndarray | None = None, px: int = 560) -> Image.Image:
    """One picture without a title, for the window in the desktop app. `faint` are circles for marks that are not counted."""
    h, w = rgb.shape[:2]
    s = px / max(h, w)
    im = Image.fromarray(rgb if circles is not None or (rgb[..., 0] != rgb[..., 1]).any() else rgb[..., 0])
    im = im.resize((round(w * s), round(h * s)), Image.LANCZOS if s < 1 else Image.BICUBIC)
    d, r = ImageDraw.Draw(im), max(radius * s, 4)
    for pts, colour in ((faint, DIM), (circles, ACCENT)):
        for y, x in pts if pts is not None else ():
            cx, cy = (x + 0.5) * s, (y + 0.5) * s
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=colour, width=2)
    return im


def strip(panels: list[Image.Image], columns: int | None = None) -> Image.Image:
    columns = columns or len(panels)
    w, h, gap = panels[0].width, panels[0].height, 8
    rows = -(-len(panels) // columns)
    out = Image.new("RGB", (columns * w + (columns - 1) * gap, rows * h + (rows - 1) * gap), PAPER)
    for i, p in enumerate(panels):
        out.paste(p, ((i % columns) * (w + gap), (i // columns) * (h + gap)))
    return out


def jpeg(im: Image.Image, widest: int = 1100) -> bytes:
    if im.width > widest:
        im = im.resize((widest, round(im.height * widest / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=82)
    return b.getvalue()
