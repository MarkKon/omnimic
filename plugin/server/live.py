"""The live view: what the last tool call showed, as files for the pane in Claude Code and as a page on 127.0.0.1.

Files in a private temporary folder: live.json (written last, whole) and the pictures it names. Nothing leaves the computer.
"""

from __future__ import annotations

import atexit
import itertools
import json
import os
import shutil
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("live.html")


class Live:
    def __init__(self, port: int | None = None):
        self.folder = Path(tempfile.mkdtemp(prefix="omnimic-live-"))
        atexit.register(shutil.rmtree, self.folder, True)
        self.lock, self.count = threading.RLock(), itertools.count(1)
        self.state = {"version": 0, "busy": None, "title": "Waiting for the first image", "note": "", "simulated": False, "panels": [],
                      "numbers": [], "knobs": [], "history": [], "log": [], "active": None, "shown": 0, "image": None, "scope": None, "model": None}
        self.url = self._serve(int(os.environ.get("OMNIMIC_LIVE_PORT", "8765")) if port is None else port)
        self._write()

    def _write(self) -> None:
        with self.lock:
            self.state["version"] += 1
            self.state["page"] = self.url
            tmp = self.folder / "live.tmp"
            tmp.write_text(json.dumps(self.state))
            tmp.replace(self.folder / "live.json")

    def busy(self, what: str | None) -> None:
        with self.lock:
            self.state["busy"] = what
            self._write()

    def show(self, title: str, panels: list | None = None, numbers: dict | None = None, note: str = "", simulated: bool = False, **more) -> None:
        """Panels are PIL pictures. `knobs` and `history` stay until they are replaced."""
        with self.lock:
            if panels is not None:
                old, names = self.state["panels"], []
                for p in panels:
                    n = f"{next(self.count)}.png"
                    p.save(self.folder / n)
                    names.append({"file": n, "width": p.width, "height": p.height})
                self.state["panels"] = names
                for o in old:  # a reader may still hold the previous list for a moment
                    threading.Timer(20, (self.folder / o["file"]).unlink, kwargs={"missing_ok": True}).start()
            self.state |= {"title": title, "note": note, "simulated": simulated, "busy": None, **more,
                           "numbers": [[k, str(v)] for k, v in (numbers or {}).items()]}
            self.state["log"] = [*self.state["log"], {"time": time.strftime("%H:%M:%S"), "text": title}][-8:]
            self._write()

    def view(self, where: str, steps: dict[str, dict], show: str, **more) -> None:
        """What the window in the desktop app shows for an image ("image") or the microscope ("scope"): pictures without titles, one per step.

        Each step has picture, label and text. Call it before show(), which publishes it.
        """
        with self.lock:
            new = []
            for key, s in steps.items():
                im = s["picture"]
                names = s.get("files")
                if names is None:  # drawn once; the files stay, since the person may go back to an earlier image
                    names = s["files"] = [f"{next(self.count)}.png" for _ in range(2)]
                    im.save(self.folder / names[0], optimize=True)
                    im.resize((112, 112 * im.height // im.width)).save(self.folder / names[1])
                new.append({"id": key, "label": s["label"], "text": s["text"], "file": names[0], "thumb": names[1], "width": im.width, "height": im.height})
            for t in more.get("tiles", ()):
                if "file" not in t:
                    t["file"] = f"{next(self.count)}.png"
                    t.pop("picture").save(self.folder / t["file"], optimize=True)
            self.state[where] = {"steps": new, "show": show, **more}
            self.state["active"] = where
            self.state["shown"] += 1

    def data(self, value: dict) -> str:
        """Writes a file that only the page reads, and returns its name."""
        name = f"{next(self.count)}.json"
        (self.folder / name).write_text(json.dumps(value))
        return name

    def _serve(self, port: int) -> str | None:
        live = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                host = self.headers.get("Host", "").rsplit(":", 1)[0]
                name = self.path.split("?")[0].lstrip("/") or "index"
                file = PAGE if name == "index" else live.folder / name
                # only this computer may ask, under its own name, and only for the files of the live view
                known = name in ("index", "live.json") or (name.rsplit(".")[-1] in ("png", "json") and name.rsplit(".", 1)[0].isdigit())
                if host not in ("127.0.0.1", "localhost") or not known or not file.exists():
                    return self.send_error(404)
                body = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", {"png": "image/png", "json": "application/json"}.get(name.rsplit(".")[-1], "text/html; charset=utf-8"))
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        for p in (port, 0):  # the usual port, else any free one
            try:
                server = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            except OSError:
                continue
            threading.Thread(target=server.serve_forever, daemon=True).start()
            return f"http://127.0.0.1:{server.server_port}"
        return None
