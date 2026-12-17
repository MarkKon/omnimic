"""Fetch the inference checkpoint and the TEM-view runtime independently."""
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import urllib.request
from http.client import HTTPException
from pathlib import Path, PurePosixPath

RELEASE = "https://github.com/MarkKon/omnimic/releases/download/v1.0"
SHA256 = {
    "model.pt": "6f3322f3bc54c8153f2fb193524f4541aa243647f60c31dfac52f71443a12c9f",
    "metrics.json": "a92f076143d64dabb1c7d40d11c2c80c7959d2aa169a940aa0e90656c9d8784a",
}
TEMVIEW = "https://codeload.github.com/Advanced-EM/TEM-view/tar.gz/54f8bba11a448ea0872020695580ede2923d27b8"
TREE = "7b7323c7357913c558ef57e5b336027153b96c2429b95db04e09e3df76b2086a"
_lock = threading.Lock()


def _digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def _download(url, file):
    print(f"Downloading {url}", file=sys.stderr)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, file.open("wb") as out:
            shutil.copyfileobj(response, out)
    except (OSError, HTTPException, ValueError) as e:
        raise OSError(f"Cannot download {url} ({e})") from e


def _override(name, files):
    value = os.getenv(name)
    if value and not value.startswith("${"):
        folder = Path(value).expanduser().resolve()
        for file in files:
            if not (folder / file).is_file():
                raise OSError(f"{name} points to {folder}, missing {file}. Fix or unset {name}.")
        return folder


def path() -> Path:
    """Folder containing model.pt and metrics.json. Explicit local overrides are trusted."""
    if local := _override("OMNIMIC_WEIGHTS", SHA256):
        return local
    folder = Path.home() / ".cache/omnimic/weights/core-1"
    base = os.getenv("OMNIMIC_BASE_URL", RELEASE).rstrip("/")
    with _lock:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            for name, digest in SHA256.items():
                target = folder / name
                if target.is_file() and _digest(target).hex() == digest:
                    continue
                new = Path(tmp) / name
                _download(f"{base}/{name}", new)
                if _digest(new).hex() != digest:
                    raise OSError(f"SHA-256 mismatch for {name} from {base}. Check the source and retry.")
            for new in Path(tmp).iterdir():
                new.replace(folder / new.name)
    return folder


def _extract(archive, folder):
    """Copy only regular runtime files from a single GitHub source archive."""
    remaining = 8 * 1024 * 1024  # the selected runtime is under 2 MiB
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if len(parts) < 2 or member.isdir():
                continue
            if ".." in parts or "\\" in member.name or ":" in member.name or member.name.startswith("/"):
                raise OSError(f"Unsafe TEM-view path {member.name!r}")
            name = "/".join(parts[1:])
            if name not in ("package.json", "LICENSE") and not name.startswith(("js/", "tools/temview-py/")):
                continue
            remaining -= member.size
            if not member.isfile() or remaining < 0:
                raise OSError(f"Unexpected TEM-view entry {name!r}")
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
    digest = hashlib.sha256()
    for name in sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()):
        digest.update(name.encode() + b"\0" + _digest(folder / name))
    if digest.hexdigest() != TREE:
        raise OSError("SHA-256 mismatch for TEM-view runtime at 54f8bba")


def temview() -> Path:
    """Return a TEM-view checkout usable as TEMVIEW_ROOT."""
    if local := _override("TEMVIEW_ROOT", ["js/sim.js", "tools/temview-py/temview/__init__.py"]):
        return local
    folder = Path.home() / ".cache/omnimic/TEM-view-54f8bba"
    with _lock:
        if (folder / "js/sim.js").is_file():
            return folder
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            archive = Path(tmp) / "source.tar.gz"
            new = Path(tmp) / "runtime"
            _download(os.getenv("OMNIMIC_TEMVIEW_URL", TEMVIEW), archive)
            try:
                _extract(archive, new)
                new.rename(folder)
            except (tarfile.TarError, EOFError) as e:
                raise OSError(f"Invalid TEM-view archive ({e})") from e
            except OSError:
                if not (folder / "js/sim.js").is_file():
                    raise
    return folder
