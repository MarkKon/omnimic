"""The simulated microscope: TEM-view (Node.js) with a probe corrector that has drifted by a hidden amount.

Knobs are added to the hidden misalignment, as on a real corrector: they can be read, the misalignment cannot.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
from pathlib import Path

import numpy as np

from engine import LENS, OutOfScope

CODE = Path(__file__).resolve().parents[1] / "python"  # links to the repository, real files in an installed copy
SPECIMENS = {"graphene": "gr", "gold": "au", "strontium_titanate": "sto", "silicon": "si"}
PROBE_NM = 30.0  # the two extra Ronchigrams are taken this far above and below focus


def polar(x: float, y: float, fold: int) -> tuple[float, float]:
    return math.hypot(x, y), (math.degrees(math.atan2(y, x)) / fold) % (360.0 / fold)


class Scope:
    def __init__(self, seed: int):
        from omnimic.weights import temview

        os.environ["TEMVIEW_ROOT"] = str(temview())
        sys.path.append(str(CODE / "vendor"))
        with contextlib.redirect_stdout(sys.stderr):  # stdout belongs to MCP
            import temview_kit

            try:
                self.m = temview_kit.connect()
            except Exception as e:
                raise OutOfScope(f"The simulated microscope cannot start: {e}") from e
        self.start(seed)

    def start(self, seed: int) -> None:
        self.m.set(kV=200)
        self.m.challenge("corrector-ronch", seed=seed)
        self.seed, self.knobs, self.history = seed, np.zeros(len(LENS)), []
        self.aligned, self.reading = False, None  # a reading belongs to the misalignment it was taken on
        self.specimen, self.fov_nm, self.dose = "graphene", 4.0, None
        self._knobs(self.knobs)

    def _knobs(self, k: np.ndarray) -> None:
        self.m.set(defocus_nm=float(k[0]))
        self.m.aberrations(A1=polar(k[1], k[2], 2), B2=polar(k[3], k[4], 1), A2=polar(k[5], k[6], 3), Cs_um=float(k[7]), A3=polar(k[8], k[9], 4))

    def turn(self, knobs: np.ndarray) -> None:
        self._knobs(knobs)
        self.knobs = np.asarray(knobs, float)

    def ronchigram(self, offset_nm: float = 0.0) -> np.ndarray:
        self.m.set(mode="ronch")
        self._knobs(self.knobs + np.eye(len(LENS))[0] * offset_nm)
        a = np.asarray(self.m.acquire().arrays["pattern"], np.float32)
        self._knobs(self.knobs)
        return a

    def image(self) -> tuple[np.ndarray, float]:
        """(STEM image, pixel size in nm). With a dose the image has shot noise, without one it is noise-free."""
        self.m.set(mode="stem", specimen=SPECIMENS[self.specimen], fov_nm=self.fov_nm, realistic=self.dose is not None, **({"dose": self.dose} if self.dose else {}))
        self._knobs(self.knobs)
        a = self.m.acquire()
        self.m.set(mode="ronch", realistic=False)
        self._knobs(self.knobs)
        return np.asarray(a.image, np.float32), float(a.calibration["pixel_A"]) / 10

    def truth(self) -> dict:
        """The simulator's own check of the alignment. The model never sees it."""
        self.m.set(mode="ronch")
        s = self.m.score()
        return {"flat_area_mrad": s["flat_mrad"], "target_mrad": 30, "score_of_100": s["score"]}

    def settings(self) -> dict:
        k = self.knobs
        out = {"defocus (nm)": f"{k[0]:+.1f}"}
        for name, i, fold, unit in (("2-fold astigmatism A1", 1, 2, "nm"), ("coma B2", 3, 1, "nm"), ("3-fold astigmatism A2", 5, 3, "nm"), ("4-fold astigmatism A3", 8, 4, "um")):
            amp, deg = polar(k[i], k[i + 1], fold)
            out[f"{name} ({unit})"] = f"{amp:.{2 if unit == 'um' else 0}f} at {deg:.0f} deg"
        return out | {"spherical aberration C3 (um)": f"{k[7]:+.1f}", "field of view (nm)": f"{self.fov_nm:g}", "specimen": self.specimen,
                      "dose (e/A2)": f"{self.dose:g}" if self.dose else "noise-free"}
