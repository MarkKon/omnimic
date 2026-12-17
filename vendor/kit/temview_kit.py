"""Adapt the official scorer's kit import to this checkout and the download cache."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vendor.temview_kit import Sealed  # noqa: F401
from vendor.temview_kit import connect as _connect


def connect():
    from omnimic.weights import temview

    os.environ["TEMVIEW_ROOT"] = str(temview())
    return _connect()
