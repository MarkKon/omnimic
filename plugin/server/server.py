"""OmniMic as MCP tools: one small microscopy model, running on this computer. Start: python plugin/server/server.py (stdio)."""

from __future__ import annotations

import csv
import functools
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Annotated, Literal

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from mcp.server import MCPServer
from mcp.server.mcpserver import Image as Picture
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import ToolAnnotations
from pydantic import Field, ValidationError

import engine as E
import pictures as P
import structure as S
from live import Live
from scope import PROBE_NM, SPECIMENS, Scope


class Server(MCPServer):
    """Errors in plain words, the same through MCP, HTTP and the command line. A misspelled argument is refused, not ignored."""

    async def call_tool(self, name, arguments, context=None):
        known = next((t.input_schema["properties"] for t in await self.list_tools() if t.name == name), None)
        if known is not None and (extra := sorted(arguments.keys() - known.keys())):
            raise ToolError(f"{name} has no argument {', '.join(extra)}. It takes {', '.join(known) or 'none'}.")
        try:
            return await super().call_tool(name, arguments, context)
        except UnexpectedToolError as e:
            raise UnexpectedToolError(f"{name} failed inside OmniMic. The details are in the server's log.") from e
        except ToolError as e:
            if isinstance(e.__cause__, ValidationError):
                wrong = {str(x["loc"][0]): x["msg"] for x in e.__cause__.errors()}
                raise ToolError("; ".join(f"{k}: {v}" for k, v in wrong.items()) + ".") from e
            raise ToolError(str(e).removeprefix(f"Error executing tool {name}: ")) from e


mcp = Server("omnimic", title="OmniMic", instructions=(
    "One small microscopy model on this computer. Image tools take a file path (png, jpg, tif, npy), never change the input, write results to "
    "new files and return their paths, numbers and a preview: look at the preview before you report. The microscope_* tools drive a SIMULATED "
    "microscope; say so when you report its images or numbers."))
live: Live | None = None
scope: Scope | None = None
TURN = threading.RLock()  # one tool at a time: they share the model, the microscope and the live view

ImagePath = Annotated[str, Field(description="Path of the image: png, jpg, tif or npy, one 2D frame, 64 to 4096 px a side")]
OutputDir = Annotated[str | None, Field(description="Folder for the result files. Default: 'omnimic_results' next to the input")]
AVERAGE = "Average picture: the model's best estimate of each pixel. Fine detail that it is unsure about comes out smooth."
SAMPLE = "Drawn sample: one plausible reconstruction out of many, not a measurement. Detail in it may be invented."


def tool(title: str, doing: str, changes: bool = False):
    """Registers a tool: one at a time, shown as busy in the live view, timed, with clear errors."""
    def wrap(f):
        @functools.wraps(f)
        def run(*a, **k):
            global live
            with TURN:
                live = live or Live()
                live.busy(doing)
                t = time.perf_counter()
                try:
                    info, preview = f(*a, **k)
                except E.OutOfScope as e:
                    live.show(f"{title}: not possible", note=str(e))
                    raise ToolError(str(e)) from e
                except OSError as e:  # a folder that cannot be written, a full disk
                    live.busy(None)
                    raise ToolError(f"{e.strerror or e}" + (f": {e.filename}" if e.filename else "")) from e
                except Exception:
                    live.busy(None)
                    raise
                info |= {"seconds": round(time.perf_counter() - t, 2), "live_view": {"page": live.url, "state": str(live.folder / "live.json")}}
                text = json.dumps(info, default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist() if isinstance(v, np.ndarray) else str(v))
                return [text] if preview is None else [text, Picture(data=P.jpeg(preview), format="jpeg")]
        return mcp.tool(title=title, structured_output=False, annotations=ToolAnnotations(
            title=title, read_only_hint=not changes, destructive_hint=False, open_world_hint=False))(run)
    return wrap


class Out:
    """Names for result files that do not exist yet: <folder>/<input>_<what>.<kind>, with a number if taken."""

    def __init__(self, image: str, folder: str | None):
        p = Path(image).expanduser()
        here = p.parent if p.parent.name == "omnimic_results" else p.parent / "omnimic_results"
        self.stem, self.folder = p.stem, Path(folder).expanduser() if folder else here
        self.about = {k: v for k, v in P.about(image).items() if k == "pixel_nm"}  # results have the pixels of their input

    def path(self, what: str, kind: str) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)  # only now: a refused image leaves no empty folder
        for i in range(1, 10**6):
            p = self.folder / f"{self.stem}_{what}{'' if i == 1 else f'_{i}'}.{kind}"
            try:
                p.touch(exist_ok=False)  # claims the name
                return p
            except FileExistsError:
                continue
        raise OSError("no free file name")

    def image(self, what: str, a: np.ndarray, **about) -> str:
        """The numbers as they are, 32 bit, in the units of the input. `about` is kept in the file (see pictures.about)."""
        import tifffile

        p = self.path(what, "tif")
        tifffile.imwrite(p, a.astype(np.float32), description=json.dumps({"omnimic": self.about | about}), metadata=None)
        return str(p.resolve())

    def picture(self, what: str, im) -> str:
        p = self.path(what, "png")
        im.save(p)
        return str(p.resolve())

    def mask(self, what: str, m: np.ndarray) -> str:
        from PIL import Image

        return self.picture(what, Image.fromarray(m.astype(np.uint8) * 255))

    def table(self, what: str, head: list[str], rows) -> str:
        p = self.path(what, "csv")
        with p.open("w", newline="") as f:
            csv.writer(f).writerows([head, *rows])
        return str(p.resolve())


def measured(tool_name: str, *keys: str) -> dict:
    """Validation numbers of the weights in use, from the metrics.json next to them."""
    f = E.run_folder(tool_name) / "metrics.json"
    m = json.loads(f.read_text()) if f.exists() else {}
    return {k: round(m[k], 3) for k in keys if k in m}


def r(v, n: int = 2):
    return None if v is None else round(float(v), n)


# ---------------------------------------------------------------- images

ORDER = ("whole", "original", "defects", "filled", "restored", "clean", "outline", "removed", "sample", "truth")
SMALLEST = 64  # px a side; the tools need this much
views: dict[str, tuple[tuple, dict]] = {}  # image: (window, steps), so that all steps of one image show the same spot
shown: dict[str, dict] = {}  # image: what the window last showed of it


def full(image: str) -> str:
    return str(Path(image).expanduser().resolve())


def cut_tiles(a: np.ndarray) -> list[dict]:
    """The image in 3 x 3 pictures with their boxes; the person presses one to crop. Empty if a ninth is too small for the tools."""
    h, w = a.shape
    if min(h, w) // 3 < SMALLEST:
        return []
    ys, xs, rgb = [round(h * i / 3) for i in range(4)], [round(w * i / 3) for i in range(4)], P.grey(a)
    return [{"x": x, "y": y, "width": x2 - x, "height": y2 - y, "picture": P.plain(rgb[y:y2, x:x2], px=200)} for y, y2 in zip(ys, ys[1:]) for x, x2 in zip(xs, xs[1:])]


def show_image(image: str, a: np.ndarray, steps: dict[str, tuple[str, str, object]], show: str, numbers: dict, around: np.ndarray | None = None, estimates: bool = False) -> None:
    """Adds steps (label, text, draw(window) -> picture) of one image to the window in the desktop app."""
    key, from_ = full(image), P.about(image)
    origin = from_.get("source") if Path(from_.get("source", "")).is_file() else None
    w, have = views.get(key, (None, {}))
    if origin:
        w = np.s_[: a.shape[0], : a.shape[1]]  # a crop is shown whole: the person chose it
    elif w is None or (around is not None and len(around) and not len(within(around, w))):
        w, have = P.detail(a.shape, around if around is not None and len(around) and len(around) < 20 else None), {}
    side, simulated = w[1].stop - (w[1].start or 0), Path(image).name.startswith("simulated_")
    scale = f"{side} of {a.shape[1]} px wide" if side < a.shape[1] else f"{side} px wide"
    if from_.get("pixel_nm"):
        scale = f"{side * from_['pixel_nm']:.3g} nm wide"
    new = {"original": ("Crop" if origin else "Original", "Simulated image" if simulated else "As recorded", lambda v: P.plain(P.grey(a[v], P.levels(a))))} | steps
    have |= {k: {"label": label, "text": f"{text}, {scale}", "picture": draw(w)} for k, (label, text, draw) in new.items()}
    if "whole" not in have and origin:
        big = P.read(origin, allow_missing=True)
        have["whole"] = {"label": "Overview", "text": f"The frame marks the crop in {Path(origin).name}", "picture": P.framed(P.grey(big), from_["box"])}
    elif "whole" not in have and side < min(a.shape):
        have["whole"] = {"label": "Whole", "text": f"The frame marks what the other steps show, {a.shape[1]} px wide", "picture": P.framed(P.grey(a), (w[1].start, w[0].start, side, side))}
    have = {k: have[k] for k in ORDER if k in have}
    views[key] = w, have
    view = {"name": Path(image).name, "path": key, "simulated": simulated, "estimates": estimates, "numbers": [[k, str(v)] for k, v in numbers.items()],
            "tiles": shown[key]["tiles"] if key in shown else cut_tiles(a),
            "crystal": shown[key]["crystal"] if key in shown else not np.isnan(a).any() and bool(E.period(a)[1] >= E.NO_LATTICE)}
    if origin:
        if origin not in shown:
            show_image(origin, big if "big" in locals() else P.read(origin, allow_missing=True), {}, "original", {})
        view["whole"] = shown[origin]
    live.view("image", have, show, **view)
    shown[key] = {k: v for k, v in live.state["image"].items() if k != "whole"}


def within(pts: np.ndarray, w: tuple[slice, slice]) -> np.ndarray:
    """The points inside a window, in its own coordinates."""
    start = np.array([w[0].start or 0, w[1].start or 0])
    here = pts - start
    return here[((here >= 0) & (here < np.array([w[0].stop, w[1].stop]) - start)).all(1)]


@tool("Describe image", "Looking at the image")
def describe_image(image: ImagePath):
    """Estimate what an image is and how good it is: kind of microscope, blur, noise, pixel size, and whether an atomic lattice is visible.

    Use it first on an unknown image. These are estimates by the model, not metadata: instrument metadata always wins.
    """
    a = P.read(image)
    d, (p, repeat) = E.look(a), E.period(a)
    atomic = repeat >= E.NO_LATTICE
    kind, share = next(iter(d["kinds"].items()))
    px, factor = d["pixel_nm"]
    plausible = not atomic or 0.08 < p * px < 1.2  # planes of atoms are 0.1 to 1 nm apart
    trust_px = plausible and factor < 1.5
    info = {
        "size_px": [a.shape[1], a.shape[0]],
        "kind_of_microscope": {"guess": kind, "model_shares": d["kinds"],
                               "caveat": "Weak on images unlike the training data: it has called real STEM and SEM images TEM with a share near 1. Check against what you know."},
        "blur": {"sigma_px": r(d["blur_px"][0]), "spread_over_crops_px": r(d["blur_px"][1]),
                 "stretch": r(d["blur_stretch"][0]) if d["blur_px"][0] > 0.7 else None,
                 "stretch_direction_deg": r(d["blur_stretch"][1], 0) if d["blur_px"][0] > 0.7 else None,
                 "caveat": "Extra smoothing compared with a sharp image of the same kind; below 0.7 px it counts as sharp. Often read too low when the objects themselves are round and smooth."},
        "noise": {"counts_per_bright_pixel": r(d["counts"][0], 0), "caveat": "Equivalent electron counts if all the noise were shot noise; 1 = very noisy, 100 = clean."},
        "pixel_size": {"estimate_nm": float(f"{px:.2g}"), "usable": bool(trust_px),
                       "caveat": ("Order of magnitude only." if trust_px else "Do not use it: " + ("it contradicts the visible atomic lattice." if not plausible else "the crops disagree.")) + " Take the real value from the instrument."},
        "atomic_lattice": {"visible": bool(atomic), "repeat_0_to_1": r(repeat), "plane_distance_px": r(p) if atomic else None, "how": "Fourier transform and autocorrelation, not the model"},
        "next_steps": (["find_defects", "restore_image", "measure_lattice (needs the pixel size)", "outline_regions with 'atoms'"] if atomic else ["restore_image", "outline_regions"]),
    }
    w = P.detail(a.shape, None)
    im = P.strip([P.panel(P.grey(a), "Image"), P.panel(P.grey(a[w]), f"Detail, {w[0].stop - w[0].start} px wide")])
    show_image(image, a, {}, "original", {"Blur": f"{info['blur']['sigma_px']} px", "Noise": f"about {info['noise']['counts_per_bright_pixel']:.0f} counts per bright pixel",
                                          "Lattice planes": f"{p:.1f} px apart (measured)" if atomic else "none seen"}, estimates=True)
    live.show(f"Describe {Path(image).name}", [P.panel(P.grey(a), "Image", 512)], {
        "Looks like": kind, "Blur": f"{info['blur']['sigma_px']} px", "Noise": f"about {info['noise']['counts_per_bright_pixel']:.0f} counts",
        "Atomic lattice": f"planes {p:.1f} px apart" if atomic else "none"}, "Estimates by the model, not metadata.")
    return info, im


def _find(image: str, a: np.ndarray, out: Out):
    d = E.defects(a)
    radius = 0.45 * d["period_px"]
    order = np.argsort(-d["score"])
    order = order[~d["edge"][order]]
    rim, pts, score = d["points"][d["edge"]], d["points"][order], d["score"][order]
    mask = E.discs(a.shape, pts, radius)
    info = {"count": len(pts), "edge_marks_not_counted": len(rim), "per_million_px": r(len(pts) / a.size * 1e6, 1), "strongest": [{"x": r(x, 1), "y": r(y, 1), "score": r(s)} for (y, x), s in list(zip(pts, score))[:10]],
            "files": {"positions_csv": out.table("defects", ["x_px", "y_px", "score"], [(r(x), r(y), r(s, 3)) for (y, x), s in zip(pts, score)]), "mask_png": out.mask("defect_mask", mask)},
            "zoom_used": r(d["zoom"]), "lattice_plane_distance_px": r(d["period_px"])}
    if len(rim):
        info["files"]["edge_marks_csv"] = out.table("edge_marks", ["x_px", "y_px"], [(r(x), r(y)) for y, x in rim])
        info["edge_rule"] = "Marks where the mean brightness jumps (rim of a hole, edge of a second layer) are listed apart, not counted, not masked and not filled."
    return d | {"points": pts, "score": score, "rim": rim}, mask, info


def found_step(a: np.ndarray, d: dict) -> tuple:
    n = len(d["rim"])
    return ("Defects", "Marked by the model" + (f"; grey = {n} on edges, not counted" if n else ""),
            lambda w: P.plain(P.grey(a[w], P.levels(a)), within(d["points"], w), 0.6 * d["period_px"], within(d["rim"], w)))


@tool("Find defects", "Searching for defects")
def find_defects(image: ImagePath, output_dir: OutputDir = None):
    """Find missing or wrong atoms in an atomic-resolution STEM image of a crystal: count, positions (csv), mask (png) and an overlay picture.

    The zoom is chosen so that the atoms have the size the model knows. Refuses images without a visible lattice.
    """
    a, out = P.read(image), Out(image, output_dir)
    d, _, info = _find(image, a, out)
    pts, w = d["points"], P.detail(a.shape, d["points"])
    rim, ring = d["rim"], 0.6 * d["period_px"]
    full = P.panel(P.grey(a), f"{len(pts)} defects found" + (f", {len(rim)} marks on edges not counted" if len(rim) else ""), 512, pts, ring, faint=rim)
    close = P.panel(P.grey(a[w], P.levels(a)), "Detail", 512, within(pts, w), ring, f"{w[0].stop - w[0].start} px wide", within(rim, w))
    panels = [full, close] if w[0].stop - w[0].start < 0.7 * min(a.shape) else [full]
    info["files"]["overlay_png"] = out.picture("defects", P.strip(panels))
    if len(pts):
        near = (np.abs(pts[:, None] - pts[None]).max(-1) < 64).sum(1)
        y, x = pts[np.argmax(near)]
        info["largest_cluster"] = {"centre_x": r(x, 0), "centre_y": r(y, 0), "marks_within_128_px_box": int(near.max())}
    info["tested"] = E.notes("find_defects")
    info["caveat"] = "Other materials are not checked. Grain boundaries can get many marks. The score is the model's own, not a probability."
    show_image(image, a, {"defects": found_step(a, d)}, "defects", {"Defects": len(pts), **({"On edges, not counted": len(rim)} if len(rim) else {})}, pts)
    live.show(f"Find defects in {Path(image).name}", panels, {"Defects": len(pts), **({"On edges, not counted": len(rim)} if len(rim) else {}), "Lattice planes": f"{d['period_px']:.1f} px apart"}, "Circles mark what the model calls a defect.")
    return info, P.strip(panels)


@tool("Repair regions", "Filling in the marked regions")
def repair_regions(image: ImagePath,
                   mask: Annotated[str | None, Field(description="Image of the same size, non-zero where pixels are to be replaced. Default: the defects that find_defects finds, plus pixels without a value")] = None,
                   picture: Annotated[Literal["average", "sample"], Field(description="average: best estimate, smooth. sample: one plausible version with noise and detail")] = "average",
                   output_dir: OutputDir = None):
    """Replace marked pixels (a mask, or the defects found by the model) by what the surroundings suggest. All other pixels stay exactly as they are.

    For artifacts, dead pixels, scratches and for showing a lattice without its defects. The new pixels are not measured.
    """
    a, out = P.read(image, allow_missing=True), Out(image, output_dir)
    missing = ~np.isfinite(a)
    files, n = {}, None
    if mask:
        m = P.read(mask) != 0
        if m.shape != a.shape:
            raise E.OutOfScope(f"The mask is {m.shape[1]} x {m.shape[0]} px but the image is {a.shape[1]} x {a.shape[0]} px.")
        missing |= m
    elif not missing.any():
        d, missing, found = _find(image, a, out)
        n, files = len(d["points"]), found["files"]
        if not n:
            raise E.OutOfScope("No defects found, so there is nothing to repair. Give a mask to replace other regions.")
    if missing.mean() > 0.6:
        raise E.OutOfScope(f"{missing.mean():.0%} of the image is to be replaced; above 60% the result would be mostly invented.")
    a = np.where(missing, np.nan, a) if not np.isfinite(a).all() else a
    b = E.fill(np.where(np.isfinite(a), a, 0), missing, picture == "sample")
    files |= {"repaired_tif": out.image("repaired", b)}
    where = np.argwhere(missing)
    w, lv = P.detail(a.shape, where[:: max(1, len(where) // 2000)]), P.levels(np.where(missing, np.nan, a))
    marked = P.grey(a, lv)
    marked[missing] = P.ACCENT
    panels = [P.panel(x[w], t, 420) for x, t in ((P.grey(a, lv), "Before"), (marked, "To be replaced"), (P.grey(b, lv), "After"))]
    files["before_after_png"] = out.picture("repair_before_after", P.strip(panels))
    info = {"replaced_pixels": int(missing.sum()), "replaced_share": r(missing.mean(), 4), **({"defects_repaired": n} if n is not None else {}), "picture": picture, "files": files,
            "caveat": (AVERAGE if picture == "average" else SAMPLE) + " Replaced pixels show what the model expects there, not the specimen: do not measure in them."}
    live.show(f"Repair {Path(image).name}", panels, {"Replaced": f"{missing.mean():.2%} of the pixels", **({"Defects": n} if n is not None else {})}, "New pixels are the model's expectation, not a measurement.")
    return info, P.strip(panels)


def _restored(a: np.ndarray, sample: bool, seed: int, kind: str):
    mean, drawn = E.restore(a, sample, seed, kind)
    return mean, drawn, (mean if drawn is None else drawn)


Kind = Annotated[Literal["unknown", "TEM", "STEM", "SEM", "SPM"], Field(description="Kind of microscope, if you know it")]


@tool("Restore image", "Removing noise and blur")
def restore_image(image: ImagePath, kind: Kind = "unknown",
                  picture: Annotated[Literal["average", "sample"], Field(description="average: best estimate. sample: additionally draw one plausible sharp version")] = "average",
                  seed: Annotated[int, Field(description="Another seed draws another sample")] = 0,
                  truth: Annotated[str | None, Field(description="Path of the undamaged image of the same area, if one exists: the result is then also scored against it")] = None,
                  output_dir: OutputDir = None):
    """Remove noise and blur from a whole image. Writes the restored image (32-bit tif, units of the input) and a before/after picture.

    The removed part is also saved: if it shows structure and not only noise, the model removed something real.
    """
    a, out = P.read(image), Out(image, output_dir)
    true = None if truth is None else P.read(truth)
    if true is not None and true.shape != a.shape:
        raise ToolError(f"The true image is {true.shape[1]}x{true.shape[0]} pixels, the image {a.shape[1]}x{a.shape[0]}; they must show the same area at the same size.")
    mean, drawn, best = _restored(a, picture == "sample", seed, kind)
    files = {"restored_tif": out.image("restored", mean), "removed_tif": out.image("removed", a - mean)}
    if drawn is not None:
        files["sample_tif"] = out.image("sample", drawn)
    w = P.detail(a.shape, None)
    panels = [P.panel(P.grey(a[w], P.levels(a)), "Before", 420), P.panel(P.grey(mean[w], P.levels(mean)), "Restored (average)", 420),
              P.panel(P.grey((a - mean)[w]), "Removed", 420) if drawn is None else P.panel(P.grey(drawn[w], P.levels(drawn)), "One drawn sample", 420)]
    if true is not None:
        panels.append(P.panel(P.grey(true[w], P.levels(true)), "Truth", 420))
    files["before_after_png"] = out.picture("restore_before_after", P.strip(panels))
    left = a - mean
    blur = 0.12 * E.period(a)[0]  # compare what is left when the noise is smoothed away
    lost = E.gaussian_filter(left - left.mean(), blur).std() / E.gaussian_filter(a - a.mean(), blur).std()
    info = {"picture": picture, "files": files, "removed_share_of_contrast": r(left.std() / a.std()),
            "structure_removed_share": r(lost), "validation": measured("restore", "self/damaged_nrmse", "self/clean_nrmse"),
            "caveat": AVERAGE + (" " + SAMPLE if drawn is not None else "") + " Do not read intensities or new small features off a restored image without checking the original."
                      " If structure_removed_share is above 0.3, look at the removed part: real structure may be in it."}
    numbers = {"Removed": f"{left.std() / a.std():.0%} of the contrast", "Structure removed": f"{lost:.0%}"}
    if true is not None:
        before, after = (float(np.corrcoef(v.ravel(), true.ravel())[0, 1]) for v in (a, mean))
        info["correlation_with_truth"] = {"before": r(before), "after": r(after)}
        numbers["Correlation with the truth"] = f"{before:.2f} before, {after:.2f} after"
    steps = {"restored": ("Restored", "The model's best estimate, not a measurement", lambda v: P.plain(P.grey(mean[v], P.levels(mean)))),
             "removed": ("Removed", "Original minus restored; should look like noise", lambda v: P.plain(P.grey((a - mean)[v])))}
    if drawn is not None:
        steps["sample"] = ("Sample", "One plausible reconstruction, not a measurement", lambda v: P.plain(P.grey(drawn[v], P.levels(drawn))))
    if true is not None:
        steps["truth"] = ("Truth", "The undamaged image, for comparison", lambda v: P.plain(P.grey(true[v], P.levels(true))))
    show_image(image, a, steps, "restored", numbers)
    live.show(f"Restore {Path(image).name}", panels, numbers, "Removed = before minus restored; it should look like pure noise.")
    return info, P.strip(panels)


@tool("Clean image", "Finding, masking, filling and restoring")
def clean_image(image: ImagePath, kind: Kind = "STEM", output_dir: OutputDir = None):
    """The whole chain with the same model on an atomic-resolution image: find defects, mask them, fill them in, then remove noise and blur.

    Shows how the perfect crystal would look. It hides real defects on purpose, so use restore_image when the specimen itself matters.
    """
    a, out = P.read(image), Out(image, output_dir)
    d, mask, info = _find(image, a, out)
    n = len(d["points"])
    live.busy("Filling in the defects")
    b = E.fill(a, mask, False) if n else a
    live.busy("Removing noise and blur")
    c = E.restore(b, False, microscope=kind)[0]
    w, lv = P.detail(a.shape, d["points"]), P.levels(a)
    here = within(d["points"], w)
    masked = P.grey(a, lv)
    masked[mask] = P.ACCENT
    panels = [P.panel(P.grey(a[w], lv), f"1  Defects found: {n}", 420, here, 0.6 * d["period_px"]), P.panel(masked[w], "2  Masked", 420),
              P.panel(P.grey(b[w], lv), "3  Filled in", 420), P.panel(P.grey(c[w], P.levels(c)), "4  Noise and blur removed", 420)]
    info["files"] |= {"filled_tif": out.image("filled", b), "clean_tif": out.image("clean", c), "steps_png": out.picture("clean_steps", P.strip(panels, 2))}
    info |= {"replaced_share": r(mask.mean(), 4), "caveat": "An idealised picture: the defects were real and are now hidden. Keep the original and the list of positions with it."}
    show_image(image, a, {"defects": found_step(a, d), "filled": ("Filled", "Defects replaced by the model, not measured", lambda v: P.plain(P.grey(b[v], lv))),
                          "clean": ("Clean", "Idealised by the model, not a measurement", lambda v: P.plain(P.grey(c[v], P.levels(c))))},
               "clean", {"Defects hidden": n, "Replaced": f"{mask.mean():.1%} of the pixels"}, d["points"])
    live.show(f"Clean {Path(image).name}", panels, {"Defects hidden": n, "Replaced": f"{mask.mean():.2%} of the pixels"}, "One model did all four steps. The result is an idealised crystal.")
    return info, P.strip(panels, 2)


PLACES = {f"{v} {h}".strip(): (i, j) for i, v in enumerate(("upper", "", "lower")) for j, h in enumerate(("left", "", "right")) if v or h} | {"centre": (1, 1)}


@tool("Crop image", "Cropping")
def crop_image(image: ImagePath,
               x: Annotated[float | None, Field(description="Left edge of the box. x runs to the right, y DOWN, both from the upper left corner")] = None,
               y: Annotated[float | None, Field(description="Upper edge of the box")] = None,
               centre_x: Annotated[float | None, Field(description="Instead of x and y: the centre of the crop")] = None,
               centre_y: Annotated[float | None, Field(description="Instead of x and y: the centre of the crop")] = None,
               place: Annotated[Literal[tuple(PLACES)] | None, Field(description="Instead of coordinates: a corner, an edge or the centre. Without a size this takes half the width and height")] = None,
               width: Annotated[float | None, Field(gt=0, description="Width of the crop")] = None,
               height: Annotated[float | None, Field(gt=0, description="Height of the crop. Default: as the width")] = None,
               unit: Annotated[Literal["px", "nm"], Field(description="Unit of all numbers given")] = "px",
               pixel_nm: Annotated[float | None, Field(gt=0, description="Pixel size in nm from the instrument; it is kept in the crop. Default: the one this plugin wrote into the file")] = None,
               output_dir: OutputDir = None):
    """Cut a region out of an image into a new file that every other tool accepts. The pixel values stay exactly as they are, and so does the original.

    Give the region in one of three ways: x, y, width, height; or centre_x, centre_y, width; or place ("upper left"). The size of an image is in
    the result of describe_image, the centre of the largest group of defects in that of find_defects. The crop must be at least 64 px a side.
    """
    a = P.read(image, allow_missing=True)
    out, old = Out(image, output_dir), P.about(image)
    (rows, cols), px = a.shape, pixel_nm or old.get("pixel_nm")
    if unit == "nm" and not px:
        raise E.OutOfScope("The pixel size of this image is not known, so nm cannot be used. Give pixel_nm, or the region in px.")
    ways = [x is not None or y is not None, centre_x is not None or centre_y is not None, place is not None]
    if sum(ways) != 1 or (ways[0] and (x is None or y is None)) or (ways[1] and (centre_x is None or centre_y is None)) or (not place and not width):
        raise E.OutOfScope("Give the region in one way: x, y, width and height; or centre_x, centre_y and width; or place.")
    k = 1 / px if unit == "nm" else 1
    w = width * k if width else cols / 2
    h = height * k if height else w if width else rows / 2
    if place:
        i, j = PLACES[place]
        left, top = (cols - w) * j / 2, (rows - h) * i / 2
    else:
        left, top = (x * k, y * k) if ways[0] else (centre_x * k - w / 2, centre_y * k - h / 2)
    asked = [round(left), round(top), round(left + w), round(top + h)]
    x0, y0, x1, y1 = max(asked[0], 0), max(asked[1], 0), min(asked[2], cols), min(asked[3], rows)
    if x1 <= x0 or y1 <= y0:
        raise E.OutOfScope(f"That region lies outside the image, which is {cols} x {rows} px.")
    if min(x1 - x0, y1 - y0) < SMALLEST:
        raise E.OutOfScope(f"That region is {x1 - x0} x {y1 - y0} px inside the image; the tools need at least {SMALLEST} px a side. Choose a larger one.")
    cut = [x0, y0, x1, y1] != asked
    c = a[y0:y1, x0:x1]
    box = [x0, y0, x1 - x0, y1 - y0]
    # a crop of a crop points to the first image
    source, base = old.get("source", full(image)), old.get("box", [0, 0])
    first = [box[0] + base[0], box[1] + base[1], *box[2:]]
    about = {"source": source, "box": first, **({"pixel_nm": px} if px else {})}
    lv = P.levels(c)
    files = {"crop_tif": out.image("crop", c, **about), "crop_png": out.picture("crop", P.Image.fromarray(P.grey(c, lv)[..., 0]))}
    info = {"size_px": box[2:], "box_in_the_image_given": dict(zip(("x", "y", "width", "height"), box)), "cut_at_the_image_border": cut,
            **({"asked_for_px": {"x": asked[0], "y": asked[1], "width": asked[2] - asked[0], "height": asked[3] - asked[1]}} if cut else {}),
            "original": {"image": source, "offset_x_px": first[0], "offset_y_px": first[1], "how": "position in the original = position in the crop + offset"},
            **({"pixel_nm": r(px, 5), "size_nm": [r(v * px, 3) for v in box[2:]]} if px else {"pixel_nm": None}), "files": files,
            "next_steps": ["use crop_tif as the image of any other tool", "crop the original again for another region"]}
    whole = P.read(source, allow_missing=True) if Path(source).is_file() else a
    panels = [P.panel(np.asarray(P.framed(P.grey(whole), first if whole is not a else box).convert("RGB")), "Where it is", 420), P.panel(P.grey(c, lv), f"Crop, {box[2]} x {box[3]} px", 420)]
    size = f"{box[2]} x {box[3]} px" + (f", {box[2] * px:.3g} x {box[3] * px:.3g} nm" if px else "")
    show_image(files["crop_tif"], c, {}, "original", {"Size": size, **({"Cut at the image border": "yes"} if cut else {})})
    live.show(f"Crop of {Path(image).name}", panels, {"Size": size}, simulated=Path(image).name.startswith("simulated_"))
    return info, P.strip(panels)


@tool("Outline regions", "Outlining regions")
def outline_regions(image: ImagePath,
                    what: Annotated[Literal[tuple(E.REGIONS)], Field(description="What to outline. atoms, atom_columns: atomic-resolution STEM; bacteria: cryo-EM; basal_lamina: TEM of tissue; chip_defect: SEM of chips; steel_*: SEM of dual-phase steel")],
                    pixel_nm: Annotated[float | None, Field(gt=0, description="Pixel size in nm; adds areas and distances in nm")] = None,
                    window_px: Annotated[int | None, Field(ge=64, le=4096, description="How many pixels of the image the model sees at once, for everything but atoms. Larger = more overview, less detail. Default: up to 1024")] = None,
                    output_dir: OutputDir = None):
    """Outline one kind of region: mask (png), areas, overlay. 'atom_columns' gives sub-pixel positions (csv) instead of areas.

    Only for the listed kinds of image: the model marks something in any picture, so check the overlay.
    """
    a, out = P.read(image), Out(image, output_dir)
    pixel_nm = pixel_nm or P.about(image).get("pixel_nm")
    d = E.outline(a, what, pixel_nm, window_px)
    name = what.replace("_", " ")
    lv, w = P.levels(a), P.detail(a.shape, d["points"])
    if d["points"] is not None:
        pts = d["points"]
        s = pixel_nm or 1
        files = {"positions_csv": out.table(what, ["x_px", "y_px"] + (["x_nm", "y_nm"] if pixel_nm else []), [(r(x, 3), r(y, 3), *((r(x * s, 5), r(y * s, 5)) if pixel_nm else ())) for y, x in pts])}
        near = np.sort(np.linalg.norm(pts[:2000, None] - pts[None, :2000], axis=-1), 1)[:, 1] if len(pts) > 1 else np.zeros(1)
        info = {"count": len(pts), "median_nearest_distance_px": r(np.median(near), 3), **({"median_nearest_distance_nm": r(np.median(near) * pixel_nm, 4)} if pixel_nm else {}), "zoom_used": r(d["zoom"])}
        here = pts - [w[0].start, w[1].start]
        panels = [P.panel(P.grey(a[w], lv), "Image", 512), P.panel(P.grey(a[w], lv), f"{len(pts)} columns", 512, here[((here >= 0) & (here < w[0].stop - w[0].start)).all(1)], 2)]
        numbers = {"Columns": len(pts), "Nearest distance": f"{np.median(near):.2f} px"}
    else:
        area, mask = d["areas_px"], d["mask"]
        files = {"mask_png": out.mask(what, mask)}
        info = {"share_of_image": r(mask.mean(), 4), "parts": len(area), "largest_areas_px": area[:10].tolist(), **({"largest_areas_nm2": [r(v * pixel_nm**2, 3) for v in area[:10]]} if pixel_nm else {}), "zoom_used": r(d["zoom"])}
        v = w if what == "atoms" else np.s_[:, :]
        panels = [P.panel(P.grey(a[v], lv), "Image", 512), P.panel(P.tint(P.grey(a[v], lv), mask[v]), f"{name.capitalize()} outlined", 512)]
        numbers = {"Share of the image": f"{mask.mean():.1%}", "Parts": len(area)}
    files["overlay_png"] = out.picture(f"{what}_overlay", P.strip(panels))
    best = {"bacteria": "bacteria/bacteria_iou", "basal_lamina": "membrane/membrane_f1_tol", "atoms": "crystal/crystal_atom_region_iou", "atom_columns": "spacing/spacing_err_pm",
            "chip_defect": "wafer/wafer_iou"}.get(what, "steel/steel_iou" if what.startswith("steel") else "bacteria/bacteria_inner_iou")
    info |= {"files": files, "validation": measured("outline", best),
             "caveat": f"Reliable only for images like the training data ({name}). On other images it still marks something."}
    show_image(image, a, {"outline": ("Outline", f"{name.capitalize()} outlined by the model", lambda v: P.plain(P.grey(a[v], lv), within(d["points"], v), 2) if d["points"] is not None
                                      else P.plain(P.tint(P.grey(a[v], lv), d["mask"][v])))}, "outline", numbers, d["points"])
    live.show(f"Outline {name} in {Path(image).name}", panels, numbers)
    return info, P.strip(panels)


@tool("Measure lattice", "Measuring the lattice")
def measure_lattice(image: ImagePath,
                    pixel_nm: Annotated[float | None, Field(gt=0, description="Pixel size in nm from the instrument. Default: the one this plugin wrote into the file, else the result is in pixels")] = None,
                    output_dir: OutputDir = None):
    """Read the in-plane unit cell (two side lengths and the angle) from an atomic-resolution STEM image.

    The model proposes the cell; it is then refined and checked against the image itself (shifting the image by a true lattice vector must give
    the same image). If the model's cell fails the check, a hexagonal or square cell from the Fourier transform is tried, and `source` says so.
    Report the cell only when `reliable` is true.
    """
    a, out = P.read(image), Out(image, output_dir)
    pixel_nm = pixel_nm or P.about(image).get("pixel_nm")
    d, p = E.lattice(a, pixel_nm), E.period(a)[0]
    scale = d["angstrom_per_px"]
    model_cell = np.array([d["short"] / scale, d["long"] / scale, d["angle"]])
    cell, asked, fit = E.fit_cell(a, *model_cell)
    system, source = max(d["system"], key=d["system"].get), "model, refined on the image"
    if fit <= E.CELL_FITS and (other := E.standard_cell(a)):
        cell, fit, system = other
        source = "Fourier transform (the model's own cell did not fit this image)"
    reliable = bool(fit > E.CELL_FITS)
    short, long, angle = min(cell[:2]), max(cell[:2]), cell[2]
    s, unit = (scale, "angstrom") if pixel_nm else (1, "px")
    info = {"reliable": reliable, "source": source, f"short_side_{unit}": r(short * s, 3), f"long_side_{unit}": r(long * s, 3), "angle_deg": r(angle, 1), "cell": system,
            "agreement_with_image_0_to_1": r(fit, 3), "model_before_refinement": {f"short_{unit}": r(model_cell[0] * s, 3), f"long_{unit}": r(model_cell[1] * s, 3), "angle_deg": r(model_cell[2], 1), "agreement": r(asked, 3)},
            "fourier_plane_distance_px": r(p), **({"fourier_plane_distance_angstrom": r(p * 10 * pixel_nm, 3)} if pixel_nm else {}),
            "caveat": "The scale is only as good as the pixel size given." if pixel_nm else "No pixel size was given, so lengths are in pixels.",
            "check": f"agreement above {E.CELL_FITS} counts as reliable; on 40 simulated validation images those cells were within 0.08 angstrom"}
    w = P.detail(a.shape, None, int(np.clip(4 * long, 64, min(a.shape))))
    n = min(a.shape)
    f = np.log(np.abs(np.fft.fftshift(np.fft.fft2((a[:n, :n] - a.mean()) * np.outer(np.hanning(n), np.hanning(n))))) + 1)
    half = int(np.clip(3.5 * n / p, 16, n // 2))
    mid = slice(n // 2 - half, n // 2 + half)
    panels = [P.panel(P.grey(a[w], P.levels(a)), "One window", 420), P.panel(P.grey(f[mid, mid], tuple(np.percentile(f[mid, mid], [50, 99.95]))), "Fourier transform", 420)]
    info["files"] = {"picture_png": out.picture("lattice", P.strip(panels))}
    u = "Å" if pixel_nm else "px"
    show_image(image, a, {}, "original", {"Sides": f"{short * s:.2f} and {long * s:.2f} {u}", "Angle": f"{angle:.1f} deg", "Check": "fits the image" if reliable else "not reliable"})
    live.show(f"Measure the lattice of {Path(image).name}", panels, {"Sides": f"{short * s:.2f} and {long * s:.2f} {u}", "Angle": f"{angle:.1f} deg", "Agreement": f"{fit:.2f} of 1"},
              f"From the {source}." if reliable else "Not reliable: no cell fits the image.")
    return info, P.strip(panels)


@tool("Show structure in 3D", "Building the 3D structure")
def show_structure_3d(image: ImagePath,
                      material: Annotated[Literal[(*S.MATERIALS, "unknown")] | None, Field(description="What the layer is made of. Must come from the user or from the file, not from the picture. unknown: a flat layer without elements")] = None,
                      pixel_nm: Annotated[float | None, Field(gt=0, description="Pixel size in nm. Default: the one this plugin wrote into the file, else the scale follows from the known lattice constant")] = None,
                      output_dir: OutputDir = None):
    """Build a 3D atom model of a single layer seen from above, with the defects from find_defects as glowing empty places. Saves an xyz file and pictures.

    From the image: lattice direction, positions of the atom columns, missing atoms. NOT from the image: the heights; they come from the known crystal
    structure of `material`. The image cannot confirm the material (WSe2 and MoSe2 look nearly alike), so ask the user if you do not know it.
    Of a large image only the part with the most defects is built; crop first to choose the part yourself.
    """
    if material is None:
        raise E.OutOfScope(f"Which material is it? Known single layers: {', '.join(S.MATERIALS)}. Ask the user; with material='unknown' you get a flat layer without heights.")
    a, out = P.read(image), Out(image, output_dir)
    pixel_nm = pixel_nm or P.about(image).get("pixel_nm")
    known = None if material == "unknown" else material
    d = E.defects(a)
    marks = d["points"][~d["edge"]]
    w = S.region(a, known, marks)
    part, here = a[w], within(marks, w)
    m = S.build(part, known, here, pixel_nm) if known else S.build_flat(part, here, pixel_nm)
    ims = {"top": S.render(m, 0, 0), "side": S.render(m, m["turn"], 90)} | {f"tilt{i}": S.render(m, 20 + 30 * i, 55) for i in range(12)}
    x0, y0 = w[1].start, w[0].start
    files = {"picture_png": out.picture("3d", P.strip([ims["top"], ims["tilt0"], ims["side"]]))}
    if m["unit"] == "angstrom":
        p = out.path("3d", "xyz")
        p.write_text(S.to_xyz(m, Path(image).name))
        files["structure_xyz"] = str(p.resolve())
    if m["missing"]:
        files["missing_csv"] = out.table("3d_missing", ["element", "x_px", "y_px"], [(e, r(x + x0), r(y + y0)) for e, y, x in m["missing"]])
    gone = {e: sum(q[0] == e for q in m["missing"]) for e in m["elements"]}
    info = {"material": material, "atoms": int((m["status"] != 1).sum()), "columns": m["columns"], "missing_columns": gone, "brighter_columns": m["brighter"],
            "region_px": {"x": x0, "y": y0, "width": w[1].stop - x0, "height": w[0].stop - y0}, "only_a_part": part.shape != a.shape,
            "from_the_image": {"columns_at_their_measured_position": m["columns_measured"], "columns_at_the_fitted_lattice_position": m["columns"] - m["columns_measured"]},
            "not_from_the_image": f"The heights: textbook value for {material} ({m['thickness']} angstrom between the upper and lower atoms)." if known else "The heights and the elements are not known; all atoms are drawn at height 0.",
            "files": files}
    if known:
        f = m["fit"]
        info["fit"] = {"agreement_of_the_average_cell_0_to_1": r(f["match"], 3), "angle_deg": r(f["angle"], 1), "direction_of_the_lattice_deg": r(m["turn"], 1), "lattice_constant_px": r(f["side"], 2),
                       **({"lattice_constant_measured_angstrom": r(m["measured_constant"], 3)} if m["measured_constant"] else {}), "lattice_constant_known_angstrom": m["constant"],
                       "scale": "from the pixel size" if m["measured_constant"] else "from the known lattice constant; nothing about strain or the true size can be read from this"}
        notes = ["The image cannot confirm the material; it was taken as given."] + ([m["doubt"]] if m["doubt"] else [])
        if not m["sides_known"]:
            notes.append(f"Which columns are {m['elements'][0]} and which are {m['elements'][1]} cannot be told from the brightness here.")
        if m["double"] and gone.get(m["double"]):
            notes.append(f"Seen from above, a missing {m['double']} atom may be the upper, the lower or both: both are drawn as empty places and left out of the xyz file.")
        if m["hole"] > 0.005:
            notes.append(f"{m['hole']:.0%} of the lattice places lie in dark areas (a hole) and have no atoms.")
        if m["second_layer"] > 0.01:
            notes.append(f"{m['second_layer']:.0%} of the places are much brighter, perhaps a second layer. Only one layer is drawn there, on the fitted lattice.")
        if m["marks_off_site"]:
            notes.append(f"{m['marks_off_site']} defect marks lie on no atom place and are not drawn.")
        info["notes"] = notes
    numbers = {"Atoms": info["atoms"], "Places with missing atoms": len(m["missing"]), **({"Material": f"{material} (given)"} if known else {})}
    name, simulated = Path(image).name, Path(image).name.startswith("simulated_")
    show_image(image, a, {}, "original", {})
    spot = f"{info['region_px']['width']} px wide part of {name}" if info["only_a_part"] else name
    live.view("model", {k: {"label": k, "text": m["label"], "picture": im} for k, im in ims.items()}, "tilt0", name=name, path=full(image), simulated=simulated, estimates=False,
              numbers=[[k, str(v)] for k, v in numbers.items()], scene=live.data(S.scene(m)), spot=spot, doubt=m["doubt"] or "")
    ring = 0.25 * (m["fit"]["side"] if known else d["period_px"])
    seen = P.panel(P.grey(part, P.levels(a)), "Image" + (", marked: missing" if len(here) else ""), 560, here, 1.6 * ring)
    tilted = P.Image.new("RGB", seen.size, P.PAPER)
    tilted.paste(ims["tilt0"], (0, seen.height - ims["tilt0"].height))
    live.show(f"3D structure of {name}", [seen, tilted], numbers, m["label"] + ".", simulated=simulated)
    return info, P.strip([seen, tilted])


# ---------------------------------------------------------------- lens errors and the simulated microscope


def lens_table(v: np.ndarray) -> dict:
    from scope import polar

    out = {"defocus_nm": r(v[0], 1)}
    for n, i, fold, unit in (("astigmatism_2fold_A1", 1, 2, "nm"), ("coma_B2", 3, 1, "nm"), ("astigmatism_3fold_A2", 5, 3, "nm"), ("astigmatism_4fold_A3", 8, 4, "um")):
        amp, deg = polar(v[i], v[i + 1], fold)
        out[n] = {unit: r(amp, 1 if unit == "nm" else 2), "deg": r(deg, 0)}
    return out | {"spherical_aberration_C3_um": r(v[7], 1)}


def remaining(v: np.ndarray) -> float:
    return float(np.abs(v / E.RONCH_SCALE).mean())


def lens_result(v: np.ndarray) -> dict:
    m = measured("lens", *[f"ronch/err_{n}" for n in E.RONCH])
    return {"lens_errors": lens_table(v), "components": {n: r(x, 2) for n, x in zip(E.LENS, v)}, "correction_to_add_to_the_knobs": {n: r(-x, 2) for n, x in zip(E.LENS, v)},
            "remaining_error_index": r(remaining(v), 3), "typical_error_of_the_reading": {n: r(m[f"ronch/err_{k}"] * s, 2) for n, k, s in zip(E.LENS, E.RONCH, E.RONCH_SCALE) if f"ronch/err_{k}" in m}}


@tool("Read lens errors", "Reading the lens errors")
def read_lens_errors(ronchigram: ImagePath, ronchigram_plus_30nm: ImagePath, ronchigram_minus_30nm: ImagePath, output_dir: OutputDir = None):
    """Read ten lens errors (focus, stigmators, coma, C3 and more) from three Ronchigram files of amorphous carbon: at the present focus, 30 nm above and 30 nm below.

    Trained only on simulated Ronchigrams at 200 kV with a 45 mrad field; a real microscope needs its own check. For the simulated microscope use microscope_read_lens.
    """
    three = [P.read(x) for x in (ronchigram, ronchigram_plus_30nm, ronchigram_minus_30nm)]
    if any(abs(a.shape[0] - a.shape[1]) > 2 for a in three):
        raise E.OutOfScope("Ronchigrams must be square, with the whole aperture in view and centred.")
    v = E.lens_errors(three)
    panels = [P.panel(P.grey(a), t, 380) for a, t in zip(three, ("Present focus", "+30 nm", "-30 nm"))]
    info = lens_result(v) | {"files": {"picture_png": Out(ronchigram, output_dir).picture("lens", P.strip(panels))},
                             "caveat": "Trained on simulated Ronchigrams only. Apply a correction in steps and take new Ronchigrams after each."}
    live.show("Read lens errors", panels, {"Defocus": f"{v[0]:+.1f} nm", "Remaining error": f"{remaining(v):.2f}"})
    return info, P.strip(panels)


def need_scope() -> Scope:
    if scope is None:
        raise E.OutOfScope("No microscope is running. Call microscope_start first.")
    return scope


def scope_out(output_dir: str | None) -> Out:
    base = Path(output_dir or os.environ.get("OMNIMIC_OUTPUT") or Path(os.environ.get("CLAUDE_PROJECT_DIR") or ".") / "omnimic_results")
    return Out(str(base / f"simulated_seed{need_scope().seed}.png"), str(base))


def scope_view(title: str, panels, numbers: dict, note: str = "") -> None:
    live.show(title, panels, numbers, note, simulated=True, knobs=[[k, str(v)] for k, v in scope.settings().items()], history=scope.history)


SCOPE_ORDER = ("before", "after", "focus", "over", "under")
shots: dict[str, dict] = {}


def show_scope(show: str, aligned: bool = False, **steps: tuple[str, str, np.ndarray]) -> None:
    """Adds pictures (label, text, array) to the microscope's window in the desktop app."""
    shots.update({k: {"label": label, "text": text, "picture": P.plain(P.grey(a))} for k, (label, text, a) in steps.items()})
    s = need_scope()
    live.view("scope", {k: shots[k] for k in SCOPE_ORDER if k in shots}, show, name=f"{s.specimen.replace('_', ' ').capitalize()}, seed {s.seed}", path="", simulated=True, estimates=False,
              numbers=[], aligned=aligned)


def labelled(note: str = "") -> str:
    return "Simulated" + (f", {note}" if note else "")


@tool("Start simulated microscope", "Starting the simulated microscope", changes=True)
def microscope_start(seed: Annotated[int, Field(ge=1, le=10, description="Which hidden misalignment the corrector has")] = 3,
                     output_dir: OutputDir = None):
    """Start (or reset) a SIMULATED scanning transmission electron microscope whose probe corrector has drifted by a hidden amount.

    Then: microscope_take_image to see the damage, microscope_read_lens, microscope_adjust, repeat until aligned, and take the image again.
    """
    global scope
    if scope is None:
        scope = Scope(seed)
    else:
        scope.start(seed)
    a = scope.ronchigram()
    im = P.panel(P.grey(a), "Ronchigram", 420, note=labelled())
    shots.clear()
    show_scope("focus", focus=("Focus", "Ronchigram, present focus", a))
    scope_view("Microscope started, not aligned", [im], {"Seed": seed}, "The lens errors are hidden from the model and from Claude.")
    return {"simulated": True, "seed": seed, "settings": scope.settings(), "specimens": list(SPECIMENS),
            "files": {"ronchigram_png": scope_out(output_dir).picture("ronchigram", im)}, "next_steps": ["microscope_take_image", "microscope_read_lens"]}, im


@tool("Take image", "Taking an image", changes=True)
def microscope_take_image(kind: Annotated[Literal["specimen", "ronchigram"], Field(description="specimen: an atomic-resolution STEM image. ronchigram: the alignment pattern")] = "specimen", output_dir: OutputDir = None):
    """Take one image with the present settings of the SIMULATED microscope. Writes a 32-bit tif that all image tools accept, and returns a preview."""
    s = need_scope()
    if kind == "ronchigram":
        a, px = s.ronchigram(), None
    else:
        a, px = s.image()
    out = scope_out(output_dir)
    im = P.panel(P.grey(a), "Ronchigram" if px is None else s.specimen.replace("_", " ").capitalize(), 512, note=labelled("" if px is None else f"{s.fov_nm:g} nm wide"))
    info = {"simulated": True, "kind": kind, "settings": s.settings(), **({"pixel_nm": r(px, 5)} if px else {}), "files": {"image_tif": out.image(kind, a, **({"pixel_nm": px} if px else {})), "picture_png": out.picture(kind, im)}}
    if px is None:
        show_scope("focus", aligned=s.aligned, focus=("Focus", "Ronchigram, present focus", a))
    else:
        same = (s.specimen, s.fov_nm, s.dose)
        first = getattr(s, "first", None) != same or "before" not in shots
        if first:
            s.first = same
            shots.pop("after", None)
        text = f"{s.specimen.replace('_', ' ').capitalize()}, {s.fov_nm:g} nm wide, {'lens aligned' if s.aligned else 'lens not aligned'}"
        show_image(info["files"]["image_tif"], a, {}, "original", {"Field of view": f"{s.fov_nm:g} nm"})
        show_scope("before" if first else "after", aligned=s.aligned, **{"before" if first else "after": ("Before" if first else "After", text, a)})
    scope_view(f"Image of {s.specimen.replace('_', ' ')}" if px else "Ronchigram", [im], {"Field of view": f"{s.fov_nm:g} nm"} if px else {})
    return info, im


@tool("Read lens of simulated microscope", "Taking three Ronchigrams and reading the lens errors", changes=True)
def microscope_read_lens(output_dir: OutputDir = None):
    """Take three Ronchigrams on the SIMULATED microscope (present focus, +30 and -30 nm) and let the model read the ten remaining lens errors.

    Nothing is corrected yet: call microscope_adjust with apply_model_correction=true. The first reading of a large misalignment is rough, so repeat
    read and adjust; two or three rounds are usual. `simulator_check` is the simulator's own measure; the model does not see it.
    """
    s = need_scope()
    three = []
    for off in (0.0, PROBE_NM, -PROBE_NM):
        three.append(s.ronchigram(off))
        live.show(f"Ronchigram {len(three)} of 3", [P.panel(P.grey(three[-1]), f"Focus {off:+.0f} nm" if off else "Present focus", 420, note=labelled())], simulated=True)
    v = E.lens_errors(three)
    s.reading, truth = v, s.truth()
    s.history.append({"remaining": remaining(v), "flat_mrad": truth["flat_area_mrad"]})
    panels = [P.panel(P.grey(a), t, 380, note=labelled()) for a, t in zip(three, ("Present focus", "+30 nm", "-30 nm"))]
    ok = truth["flat_area_mrad"] >= 20 and remaining(v) < 0.05
    s.aligned = bool(ok)
    show_scope("focus", aligned=s.aligned, **{k: (t, f"Ronchigram, {t.lower() if k == 'focus' else t + ' from focus'}", a) for k, t, a in zip(("focus", "over", "under"), ("Focus", "+30 nm", "-30 nm"), three)})
    scope_view(f"Lens check {len(s.history)}", panels, {"Remaining error": f"{remaining(v):.2f}", "Flat area": f"{truth['flat_area_mrad']:.1f} mrad of 30", "Defocus": f"{v[0]:+.1f} nm"},
               "Aligned." if ok else "Not aligned yet.")
    return {"simulated": True, **lens_result(v), "aligned": bool(ok), "history": [{"check": i + 1, **{k: r(x, 3) for k, x in h.items()}} for i, h in enumerate(s.history)], "simulator_check": truth,
            "files": {"picture_png": scope_out(output_dir).picture("lens_check", P.strip(panels))}, "next_steps": ["microscope_take_image"] if ok else ["microscope_adjust with apply_model_correction=true"]}, P.strip(panels)


@tool("Adjust simulated microscope", "Adjusting the microscope", changes=True)
def microscope_adjust(apply_model_correction: Annotated[bool, Field(description="Add the correction from the last microscope_read_lens to the knobs")] = False,
                      knobs: Annotated[dict[str, float] | None, Field(description=f"Set single lens knobs to a value. Names: {', '.join(E.LENS)}")] = None,
                      field_of_view_nm: Annotated[float | None, Field(ge=1, le=40, description="Magnification: width of the specimen image in nm. 4 shows single atoms")] = None,
                      specimen: Annotated[Literal[tuple(SPECIMENS)] | None, Field(description="Another specimen")] = None,
                      dose: Annotated[float | None, Field(ge=0, le=1e6, description="Electrons per square angstrom for specimen images; low = noisy. 0 = noise-free")] = None):
    """Change settings of the SIMULATED microscope: focus, stigmators and other lens knobs, magnification, specimen, dose. Without arguments it only reads the present settings."""
    s = need_scope()
    k, did = s.knobs.copy(), []
    if apply_model_correction:
        if s.reading is None:
            raise E.OutOfScope("There is no unused lens reading. Call microscope_read_lens first.")
        k, s.reading = k - s.reading, None
        did.append("applied the model's correction")
    if knobs:
        if bad := set(knobs) - set(E.LENS):
            raise E.OutOfScope(f"Unknown knobs {sorted(bad)}. Known: {', '.join(E.LENS)}.")
        for n, v in knobs.items():
            k[E.LENS.index(n)] = v
        s.reading = None  # it belonged to the settings before
        did.append("set " + ", ".join(knobs))
    s.turn(k)
    if field_of_view_nm:
        s.fov_nm = field_of_view_nm
        did.append(f"field of view {field_of_view_nm:g} nm")
    if specimen:
        s.specimen = specimen
        did.append(f"specimen {specimen}")
    if dose is not None:
        s.dose = dose or None
        did.append(f"dose {dose:g}" if dose else "noise-free")
    im = None
    if apply_model_correction or knobs:
        now = s.ronchigram()
        im = P.panel(P.grey(now), "Ronchigram after the change", 420, note=labelled())
        s.aligned = False  # until it is read again
        shots.pop("over", None), shots.pop("under", None)
        show_scope("focus", focus=("Focus", "Ronchigram after the change", now))
    scope_view("Adjusted" if did else "Present settings", [im] if im else None, {"Changed": "; ".join(did) or "nothing"})
    return {"simulated": True, "changed": did, "settings": s.settings(), "knobs": {n: r(v) for n, v in zip(E.LENS, s.knobs)}, "next_steps": ["microscope_read_lens"] if apply_model_correction or knobs else ["microscope_take_image"]}, im


def warm_up() -> None:
    """Loads the configured weights while Claude reads the question."""
    for t in ("default", "lens"):
        try:
            with TURN:
                E.get_model(t)
        except Exception as e:
            print(f"omnimic: {t} weights: {e}", file=sys.stderr)


if __name__ == "__main__":
    threading.Thread(target=warm_up, daemon=True).start()
    mcp.run("stdio")
