"""Load by filename like the official scorer. No downloads, Node.js or checkpoint."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ENTRY = Path(__file__).resolve().parents[1] / "challenges/3.8/submission.py"


@pytest.fixture
def entry(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location("submission", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_calibration_and_phase(entry):
    table = entry.Table()
    np.testing.assert_allclose(entry.phase(np.diag(entry.UNIT)), 1)
    for i, level in enumerate(table.level):
        offset, spread = table(np.eye(10)[0] * entry.UNIT[0] * level)
        np.testing.assert_allclose(offset, table.offset[i])
        np.testing.assert_allclose(spread, table.spread[i])
        assert (spread > 0).all()


def test_filter_and_surprise(entry, monkeypatch):
    # First reading equals the bias, so the first move is zero and variance halves.
    # An extreme next reading must increase uncertainty before computing the gain.
    table = Mock(return_value=(np.ones(10), entry.PRIOR))
    table.read.side_effect = [np.ones(10), 1 + 10 * entry.PRIOR]
    moves = []
    monkeypatch.setattr(entry, "view", lambda x: x)
    entry.tune(lambda off: off, moves.append, table, None, rounds=2, stop=0)
    np.testing.assert_allclose(moves[0], 0)
    np.testing.assert_allclose(moves[1], -(100 / 101) * 10 * entry.PRIOR)


class Microscope:
    def __init__(self):
        self.knobs = {"defocus_nm": -80, "aberrations": {"A1": 0, "A1a": 0}}
        self.focus = []

    def state(self):
        return self.knobs

    def set(self, **kw):
        self.knobs.update(kw)

    def aberrations(self, A1, **kw):
        self.knobs["aberrations"].update(A1=A1[0], A1a=A1[1], **kw)

    def analyze(self, name):
        assert name == "fit_ctf"
        return {
            "result": {
                "score": 1,
                "defocus_nm": abs(self.knobs["defocus_nm"]),
                "astigmatism_nm": 0,
                "astigmatism_deg": 0,
            }
        }

    def acquire(self):
        self.focus.append(self.knobs["defocus_nm"])
        a = np.arange(64).reshape(8, 8)
        return SimpleNamespace(arrays={"image": a, "pattern": a})


@pytest.mark.parametrize("task", ["tem-focus-stig", "corrector-ronch"])
def test_sealed_interface(entry, monkeypatch, task):
    tem = Microscope()
    monkeypatch.setattr(entry.weights, "path", lambda: "unused")
    monkeypatch.setattr(entry.OmniMic, "from_run", lambda path: (Mock(), {}))
    monkeypatch.setattr(entry.torch, "set_num_threads", lambda _: None)
    if task == "tem-focus-stig":
        answer = ([-80, 1, 0] - entry.CTF_CENTER) / entry.CTF_SCALE
        monkeypatch.setattr(entry, "predict", lambda *a, **kw: {"numbers": answer[None]})
        entry.align(tem, {"id": task, "target": {"df_true_nm": -42}})
        assert tem.focus == pytest.approx([-80, -80])
        assert tem.knobs["defocus_nm"] == pytest.approx(-42)
        assert tem.knobs["aberrations"]["A1"] == pytest.approx(2)
    else:
        monkeypatch.setattr(entry, "predict", lambda *a: {"numbers": np.zeros((1, 10))})
        monkeypatch.setattr(entry, "expected_phase", lambda var: 0.79)
        entry.align(tem, {"id": task})
        assert tem.focus == [0, 30, -30]
        assert tem.knobs["mode"] == "ronch"
        assert {"A1", "B2", "A2", "Cs_um", "A3"} <= tem.knobs["aberrations"].keys()
