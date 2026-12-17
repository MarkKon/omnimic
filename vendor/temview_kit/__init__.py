"""TEM-view hackathon kit: the TEM-view digital twin, headless, from Python.

    import temview_kit as tk
    tem = tk.connect()                 # a simulated microscope (Node.js runs the simulator)
    tem.set(mode="tem", specimen="au", kV=200, defocus_nm=-60)
    acq = tem.acquire()                # NumPy arrays + metadata
    tem.profile()                      # the instrument: Cs, Cc, energy spread, calibrations, ...
    tem.set_profile({**tem.profile(), "Cc": 1.6})

Everything TEM-view's own Python client offers (temview.Microscope: set, command, aberrations, acquire, analyze,
step, challenge, score, reveal) is here, plus the instrument profile.

Copyright © 2026 Roberto dos Reis. All Rights Reserved.
"""
from __future__ import annotations

import itertools
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

__all__ = ["connect", "temview_root", "Sealed"]


def temview_root() -> Path:
    """The TEM-view checkout: $TEMVIEW_ROOT, ./TEM-view, or ../TEM-view."""
    cands = [os.environ.get("TEMVIEW_ROOT"), "TEM-view", "../TEM-view", Path(__file__).resolve().parents[3] / "TEM-view"]
    for c in cands:
        if c and (Path(c) / "js" / "sim.js").exists():
            root = Path(c).resolve()
            _apply_patches(root)
            return root
    raise RuntimeError("TEM-view not found: clone it next to this kit or set TEMVIEW_ROOT (see the starter notebook)")


PATCHES = sorted(Path(__file__).with_name("patches").glob("*.patch"))


def _apply_patches(root: Path) -> None:
    """Apply the kit's TEM-view fixes (temview_kit/patches) to the checkout, once."""
    for p in PATCHES:
        git = lambda *a: subprocess.run(["git", "-C", str(root), "apply", *a, str(p)], capture_output=True, text=True)
        if git("--reverse", "--check").returncode == 0:
            continue  # already applied
        r = git()
        if r.returncode != 0:
            raise RuntimeError(f"could not apply {p.name} to TEM-view at {root}: check out the pinned commit "
                               f"(TEMVIEW_COMMIT) and try again\n{r.stderr}")
        print(f"temview_kit: applied {p.name} to TEM-view")


def _client():
    root = temview_root()
    sys.path.insert(0, str(root / "tools" / "temview-py"))
    from temview import transports  # noqa: E402
    from temview.microscope import Microscope  # noqa: E402

    return root, transports, Microscope


def connect():
    """A headless TEM-view microscope with the instrument profile."""
    root, transports, Microscope = _client()

    class Driver(transports.Headless):
        name = "hackathon-kit"

        def __init__(self):
            node = shutil.which("node")
            if not node:
                raise transports.TemviewError("Node.js 20 or later is needed (the starter notebook installs it on Colab)")
            env = dict(os.environ, TEMVIEW_ROOT=str(root))
            self._p = subprocess.Popen([node, str(Path(__file__).with_name("driver.mjs"))], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, bufsize=1)
            self._ids = itertools.count(1)
            self._lock = threading.Lock()
            hello = self._read()
            if hello.get("error"):
                raise transports.TemviewError(hello["error"])

    class KitMicroscope(Microscope):
        def profile(self) -> dict:
            """The instrument profile now in use (tem-view-profile/1)."""
            return self._t.call("profile_get")

        def set_profile(self, profile: dict) -> dict:
            """Use another instrument: a full profile dict (unknown keys are ignored, ranges as in TEM-view)."""
            return self._t.call("profile_set", {"profile": profile})

        def use_preset(self, key: str) -> dict:
            """generic200, cryo300 or coldfeg300."""
            return self._t.call("profile_preset", {"key": key})

        def fit_ctf_image(self, image, pixel_A: float, kV: float = 200, Cs_mm: float = 1.2) -> dict:
            """TEM-view's CTF fitter (emskills ctf-fitter) on any 2D image: defocus (nm, negative = underfocus),
            astigmatism (nm) and its angle (deg), fit resolution (Å) and a fit score (0-1)."""
            import base64
            import numpy as np

            a = np.ascontiguousarray(image, dtype=np.float32)
            return self._t.call("fit_ctf_image", {"b64img": base64.b64encode(a.tobytes()).decode(), "w": a.shape[1],
                                                  "h": a.shape[0], "pixA": float(pixel_A), "kV": kV, "Cs_mm": Cs_mm})

        def fresh_specimen(self) -> dict:
            """A pristine area: no knock-on holes and no accumulated dose."""
            return self._t.call("fresh_specimen")

        def profile_fields(self) -> dict:
            """The profile's editable fields with units and allowed ranges."""
            return self._t.call("profile_fields")

    return KitMicroscope(Driver())


class SafeAcquisition:
    """An acquisition as a submission sees it: the arrays and the calibration, without the simulator's state."""

    MAIN = ("image", "pattern", "spectrum", "virtual_image", "hologram", "phase", "datacube")

    def __init__(self, acq):
        self.arrays = dict(acq.arrays)
        self.arrays.pop("probe", None)  # the simulator's probe intensity is not something a microscope shows
        m = acq.meta or {}
        self.meta = {k: m[k] for k in ("mode", "specimen", "calibration", "specimen_temperature_K", "holder", "arrays") if k in m}
        opt = dict(m.get("optics") or {})
        opt.pop("Cs_A", None)
        self.meta["optics"] = opt

    @property
    def image(self):
        for k in self.MAIN:
            if k in self.arrays:
                return self.arrays[k]
        return next(iter(self.arrays.values()))

    @property
    def calibration(self) -> dict:
        return self.meta.get("calibration") or {}

    def __getitem__(self, name):
        return self.arrays[name]

    def __repr__(self):
        return "<Acquisition " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in self.arrays.items()) + ">"


class OverBudget(RuntimeError):
    pass


class Sealed:
    """What a submission may use during scoring: the microscope without its answers.

    Blocked: score, reveal, challenge, end_challenge, profile changes, the raw transport.
    Filtered (these carry the hidden misalignment or the true Cs during a challenge):
      acquire()     arrays and calibration only (no simulator state, no true Cs, no raw .npz)
      analyze()     without its 'truth' and 'summary' fields
      state()       without Cs_um and scherzer_defocus_nm
      aberrations() without Cs_um
    Each acquire() or analyze() counts against the budget.
    """

    _BLOCK = {"score", "reveal", "challenge", "end_challenge", "set_profile", "use_preset", "fresh_specimen", "close", "_t", "xcall"}

    def __init__(self, m, budget: int | None = None, knob_cs_um: float | None = None):
        object.__setattr__(self, "_m", m)
        object.__setattr__(self, "_budget", budget)
        object.__setattr__(self, "_cs", knob_cs_um)
        object.__setattr__(self, "used", 0)

    def __getattr__(self, name):
        if name in self._BLOCK or name.startswith("_"):
            raise PermissionError(f"{name} is not available to a submission")
        return getattr(self._m, name)

    def __setattr__(self, name, value):
        raise PermissionError("the microscope cannot be modified")

    def _spend(self):
        if self._budget is not None and self.used >= self._budget:
            raise OverBudget(f"acquisition budget of {self._budget} used up")
        object.__setattr__(self, "used", self.used + 1)

    def state(self) -> dict:
        s = dict(self._m.state())
        s.pop("Cs_um", None)
        s.pop("scherzer_defocus_nm", None)
        return s

    def aberrations(self, **values) -> dict:
        r = dict(self._m.aberrations(**values))
        if "Cs_um" in values:
            object.__setattr__(self, "_cs", float(values["Cs_um"]))
        r.pop("Cs_um", None)
        if self._cs is not None:
            r["Cs_knob_um"] = self._cs
        return r

    def acquire(self, steps=None) -> SafeAcquisition:
        self._spend()
        return SafeAcquisition(self._m.acquire(steps))

    def analyze(self, name=None) -> dict:
        self._spend()
        r = dict(self._m.analyze(name))
        r.pop("truth", None)
        r.pop("summary", None)
        return r
