"""The Claude plugin, through a real MCP client. The model has random weights: this checks the plumbing, not the answers."""

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcp")
import anyio
import tifffile
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image

ROOT = Path(__file__).parents[1]
SERVER = ROOT / "plugin/server"
sys.path.insert(0, str(SERVER))
import engine  # noqa: E402
import live  # noqa: E402


def lattice(n=160, a=14.0, noise=12.0):
    """A square lattice of round atoms with spacing a, and one atom missing at the centre."""
    y, x = np.mgrid[:n, :n].astype(float)
    im = np.zeros((n, n))
    for i in range(int(n / a) + 2):
        for j in range(int(n / a) + 2):
            if (i, j) != (6, 6):
                im += np.exp(-((y - i * a) ** 2 + (x - j * a) ** 2) / 8)
    return (40 + 150 * im + np.random.default_rng(0).normal(0, noise, (n, n))).clip(0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    run = tmp_path_factory.mktemp("run")
    make = f"""
import torch
from omnimic.data import NAMES
from omnimic.model import OmniMic
args = dict(width=64, depth=1, endpoint=False, one_stem=False, flow_maps=True, pure_flow=False, head=16, fine=False)
torch.save(dict(names=NAMES, ema=OmniMic(64, 1, heads=1, flow_maps=True, head=16).state_dict(),
                args=args | dict(tasks="fill,lattice,spacing,crystal,self")), {str(run / "model.pt")!r})
"""
    subprocess.run([sys.executable, "-c", make], check=True)  # its own process, since other tests add names
    (run / "metrics.json").write_text("{}")
    return run


def talk(weights, calls):
    """Starts the server as Claude does, makes the calls, returns (tools, results)."""
    env = dict(os.environ, OMNIMIC_WEIGHTS=str(weights), OMNIMIC_DEVICE="cpu", OMNIMIC_LIVE_PORT="0")

    async def run():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=[str(SERVER / "server.py")], env=env)) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            return (await s.list_tools()).tools, [await s.call_tool(name, args) for name, args in calls]

    return anyio.run(run)


def test_tools_through_a_client(weights, tmp_path):
    p, flat = tmp_path / "crystal.png", tmp_path / "flat.png"
    Image.fromarray(lattice()).save(p)
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (160, 160), np.uint8)).save(flat)
    hole = np.zeros((160, 160), np.uint8)
    hole[70:90, 70:90] = 255
    Image.fromarray(hole).save(tmp_path / "mask.png")
    before = p.read_bytes()
    i = {"image": str(p)}
    tools, (look, fill, better, again, cell, no_lattice, missing, wrong_size) = talk(weights, [
        ("describe_image", i), ("repair_regions", i | {"mask": str(tmp_path / "mask.png")}), ("restore_image", i | {"picture": "sample", "truth": str(p)}),
        ("restore_image", i), ("measure_lattice", i | {"pixel_nm": 0.02}), ("find_defects", {"image": str(flat)}),
        ("describe_image", {"image": str(tmp_path / "nothing.png")}), ("restore_image", i | {"truth": str(ROOT / "demo/images/crystal_true.png")})])
    assert len(tools) == 14 and all(t.description for t in tools)
    say = lambda a: json.loads(a.content[0].text)  # noqa: E731
    for a in (look, fill, better, again, cell):
        assert not a.is_error, a.content[0].text
        assert a.content[1].type == "image"
    assert say(look)["atomic_lattice"]["visible"]

    # only masked pixels change, and the input is never touched
    filled = tifffile.imread(next(v for k, v in say(fill)["files"].items() if k.endswith("tif")))
    assert np.array_equal(filled[hole == 0], lattice()[hole == 0]) and np.isfinite(filled).all()
    assert p.read_bytes() == before

    # results are never overwritten, a drawn sample is labelled, and the comparison with the truth is given
    assert say(better)["files"]["restored_tif"] != say(again)["files"]["restored_tif"]
    assert "not a measurement" in say(better)["caveat"] and "before" in say(better)["correlation_with_truth"]

    for a, words in ((no_lattice, "lattice"), (missing, "nothing.png"), (wrong_size, "same size")):
        assert a.is_error and words in a.content[0].text


def test_lattice_of_a_known_crystal():
    im = lattice(a=14.0).astype(float)
    assert abs(engine.period(im)[0] - 14) < 1  # whole steps of the Fourier transform
    assert engine.period(im)[1] > engine.NO_LATTICE > engine.period(np.random.default_rng(0).normal(size=(160, 160)))[1]


def test_one_setting_replaces_all_weights(monkeypatch, tmp_path):
    monkeypatch.setenv("OMNIMIC_WEIGHTS", str(tmp_path))
    assert engine.run_folder("lens") == engine.run_folder("restore") == tmp_path
    assert "not measured" in engine.notes("find_defects")


def test_live_page_answers_only_this_computer():
    v = live.Live(port=0)
    v.show("Test", [Image.new("RGB", (8, 8))], {"n": 1})
    get = lambda path, **h: urllib.request.urlopen(urllib.request.Request(v.url + path, headers=h))  # noqa: E731
    state = json.load(get("/live.json"))
    assert state["title"] == "Test" and get("/" + state["panels"][0]["file"]).headers["Content-Type"] == "image/png"
    page = get("/").read().decode()
    assert "http" not in page.replace("http-equiv", "").replace("http://www.w3.org/2000/svg", "")  # no outside requests
    for path, h in (("/live.json", {"Host": "evil.example"}), ("/../server.py", {}), ("/live.tmp", {})):
        with pytest.raises(urllib.error.HTTPError):
            get(path, **h)


def test_plugin_files_fit_together():
    plugin = json.loads((ROOT / "plugin/.claude-plugin/plugin.json").read_text())
    market = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text())
    assert market["plugins"][0]["name"] == plugin["name"] == "omnimic"
    assert (ROOT / market["plugins"][0]["source"] / ".mcp.json").exists()
    assert (ROOT / "plugin/python/src/omnimic/model.py").exists()
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    assert not any(Path(name).name == "model.pt" for name in tracked)
    assert not any(name.endswith("wse2_vacancies.png") and (ROOT / name).is_file()
                   for name in tracked if not name.startswith(("film/", "report/")))


def test_marks_on_edges_are_told_from_single_defects():
    im = lattice(noise=4.0).astype(float)
    im[:, 110:] = 0  # a hole
    hole_rim, vacancy = np.array([[60.0, 109.0]]), np.array([[84.0, 84.0]])
    p = engine.period(im)[0]
    assert engine.brightness_step(im, hole_rim, p)[0] > engine.EDGE_STEP > engine.brightness_step(im, vacancy - [0, 14], p)[0]


def test_crop(weights, tmp_path):
    im = (lattice(n=240).astype(np.float32) * 7.5) - 3
    p = tmp_path / "simulated_crystal.tif"
    tifffile.imwrite(p, im)
    before, i = p.read_bytes(), {"image": str(p)}
    crop = tmp_path / "omnimic_results/simulated_crystal_crop.tif"
    calls = [("crop_image", i | {"x": 30, "y": 10, "width": 120, "height": 100, "pixel_nm": 0.02}),
             ("crop_image", {"image": str(crop), "centre_x": 1.6, "centre_y": 1.2, "width": 1.4, "unit": "nm"}),  # a crop of the crop, in nm
             ("describe_image", {"image": str(crop)}),
             ("crop_image", i | {"place": "lower right"}),
             ("crop_image", i | {"centre_x": 10, "centre_y": 120, "width": 160}),  # reaches over the left edge
             ("crop_image", i | {"x": 0, "y": 0, "width": 40}), ("crop_image", i | {"x": 900, "y": 0, "width": 100}),
             ("crop_image", i | {"x": 0, "y": 0, "width": 2, "unit": "nm"}), ("crop_image", i | {"x": 0, "y": 0, "width": 90, "place": "left"})]
    _, a = talk(weights, calls)
    say = [None if x.is_error else json.loads(x.content[0].text) for x in a]
    read = lambda s: tifffile.imread(s["files"]["crop_tif"])  # noqa: E731
    assert np.array_equal(read(say[0]), im[10:110, 30:150]) and say[0]["size_nm"] == [2.4, 2.0] and not say[0]["cut_at_the_image_border"]
    # the second crop knows the pixel size and its place in the first image
    o = say[1]["original"]
    assert o["image"] == str(p.resolve()) and (o["offset_x_px"], o["offset_y_px"]) == (30 + 45, 10 + 25)
    assert np.array_equal(read(say[1]), im[35:105, 75:145])
    assert say[2]["size_px"] == [120, 100]
    assert np.array_equal(read(say[3]), im[120:, 120:])
    assert say[4]["cut_at_the_image_border"] and say[4]["size_px"] == [90, 160]
    for x, words in zip(a[5:], ("at least 64", "outside", "pixel size", "one way")):
        assert x.is_error and words in x.content[0].text
    assert p.read_bytes() == before


def test_structure():
    """Two missing columns and the heights of a drawn WSe2 layer; what cannot be known is refused or said."""
    import structure as S
    a, n, t = 16.0, 240, np.radians(12)
    va, vb = a * np.array([np.cos(t), np.sin(t)]), a * np.array([np.cos(t + np.pi / 3), np.sin(t + np.pi / 3)])
    y, x = np.mgrid[:n, :n].astype(np.float32)
    im, gone = np.random.default_rng(0).normal(0, 0.05, (n, n)), [np.array([118.0, 121.0]), np.array([60.0, 170.0])]
    grid = [i * va + j * vb + 5 for i in range(-30, 31) for j in range(-30, 31)]
    light = [g + (va + vb) / 3 for g in grid]
    gone = [min(light, key=lambda c: np.hypot(*(c - g))) for g in gone]
    for cs, height in ((grid, 1.0), (light, 0.6)):
        for c in cs:
            if (c > -9).all() and (c < n + 9).all() and not any(c is g for g in gone):
                im += height * np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / 2 / 2.2**2)
    m = S.build(im.astype(np.float32), "WSe2", np.array([g[::-1] for g in gone]), None)
    s = S.scene(m)
    missing = [v for v in s["atoms"] if v[4] == 1]
    assert len(missing) == 4 and {v[3] for v in missing} == {"Se"}  # two columns, upper and lower place each
    assert len(s["atoms"]) <= S.MOST_ATOMS and "known WSe2" in s["label"]
    z = {e: sorted({round(v[2], 2) for v in s["atoms"] if v[3] == e}) for e in ("W", "Se")}
    assert len(z["W"]) == 1 and len(z["Se"]) == 2 and abs(z["Se"][1] - z["Se"][0] - 3.34) < 0.02
    lines = S.to_xyz(m, "drawn").splitlines()
    assert int(lines[0]) == len(lines) - 2 == len(s["atoms"]) - 4  # the missing atoms are not in the file


def test_structure_tool(weights, tmp_path):
    p = tmp_path / "simulated_square.png"
    Image.fromarray(lattice(n=200)).save(p)
    i = {"image": str(p)}
    _, (ask, wrong, flat) = talk(weights, [("show_structure_3d", i), ("show_structure_3d", i | {"material": "WSe2"}), ("show_structure_3d", i | {"material": "unknown", "pixel_nm": 0.02})])
    assert ask.is_error and "Which material" in ask.content[0].text
    assert wrong.is_error and "Traceback" not in wrong.content[0].text  # a square lattice is no WSe2
    said = json.loads(flat.content[0].text)
    assert Path(said["files"]["structure_xyz"]).exists() and "height" in json.dumps(said).lower()


def test_errors_say_what_to_do(weights, tmp_path):
    """The same plain words through MCP, HTTP and the command line."""
    p, broken, blocked = tmp_path / "crystal.png", tmp_path / "broken.png", tmp_path / "file"
    Image.fromarray(lattice()).save(p)
    broken.write_text("no image")
    blocked.write_text("")
    _, a = talk(weights, [("measure_lattice", {"image": str(p), "pixel_size_nm": 0.02}), ("crop_image", {"image": str(p), "x": 0, "y": 0, "width": -5}),
                          ("describe_image", {}), ("describe_image", {"image": str(broken)}), ("describe_image", {"image": str(tmp_path)}),
                          ("crop_image", {"image": str(p), "place": "left", "output_dir": str(blocked / "x")}), ("microscope_adjust", {})])
    for x, words in zip(a, ("no argument pixel_size_nm. It takes image, pixel_nm", "width: Input should be greater than 0", "image: Field required",
                            "broken.png cannot be read", "is a folder", "Not a directory", "Call microscope_start first")):
        said = x.content[0].text
        assert x.is_error and words in said and "Error executing" not in said and "pydantic" not in said, said
    assert not (tmp_path / "omnimic_results").exists()


@pytest.fixture
def tools(monkeypatch):
    from plugin.server.server import mcp

    monkeypatch.setenv("OMNIMIC_LIVE_PORT", "0")
    return {t.name: t for t in anyio.run(mcp.list_tools)}


def test_http(tools, tmp_path):
    from starlette.testclient import TestClient

    from omnimic.interfaces import api

    image = str(ROOT / "demo/images/crystal_true.png")
    with TestClient(api(tools), base_url="http://localhost") as client:
        response = client.post("/crop_image", json={"image": image, "x": 0, "y": 0, "width": 80, "output_dir": str(tmp_path)})
        assert response.json()["size_px"] == [80, 80], response.text
        listed = client.get("/").json()["tools"]
        assert listed.keys() == tools.keys() and listed["find_defects"]["required"] == ["image"]
        assert client.post("/find_defects").status_code == 422
        assert "no argument typo" in client.post("/find_defects", json={"typo": 0}).json()["error"]
        assert client.post("/find_defects", content=b"{").status_code == 400
        assert client.post("/find_defects", content=b"[]").status_code == 400
        assert client.post("/find_defects", content=b"x" * 65537).status_code == 413
        assert client.post("/find_defect").status_code == 404 and "find_defects" in client.post("/find_defect").json()["error"]
        assert client.get("/find_defects").json()["error"] == "Method Not Allowed"
        for path in ("/", "/find_defects"):  # web pages may neither call nor list the tools
            for h in ({"Origin": "https://example.org"}, {"Host": "evil.example"}):
                assert client.request("GET" if path == "/" else "POST", path, headers=h).status_code == 403


def test_command_line(tools, tmp_path, capsys, monkeypatch):
    from omnimic import interfaces

    cli = interfaces.parser(tools)
    assert all(name in cli.format_help() for name in tools)
    opts = cli.parse_args(["microscope_adjust", "--knobs", '{"x": 1}', "--apply-model-correction"])
    assert opts.knobs == {"x": 1} and opts.apply_model_correction
    assert cli.parse_args(["read_lens_errors", "a.tif", "b.tif", "c.tif"]).ronchigram_minus_30nm == "c.tif"

    crop = ["crop-image", str(ROOT / "demo/images/crystal_true.png"), "--width", "80", "--x", "0", "--y", "0", "--output-dir", str(tmp_path)]
    assert interfaces.main(crop) == 0
    said = json.loads(capsys.readouterr().out)  # JSON when the output is not a terminal
    assert said["size_px"] == [80, 80] and "live_view" not in said
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert interfaces.main(crop) == 0
    assert "size px: 80, 80" in capsys.readouterr().out
    assert interfaces.main(["describe_image", "nothing.png"]) == 1
    assert capsys.readouterr().err.startswith("omnimic describe_image: No file at /")
    with pytest.raises(SystemExit) as stop:
        interfaces.main(["find_defect", "x.png"])
    assert stop.value.code == 2 and "Did you mean find_defects?" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        interfaces.main(["microscope_adjust", "--knobs", "{bad"])
    assert "expected a JSON object" in capsys.readouterr().err


def test_microscope_commands_use_the_server(tools, tmp_path, monkeypatch):
    """Two commands are two processes; only a server keeps the microscope between them."""
    import socket
    import threading
    import time

    import uvicorn

    from omnimic import interfaces

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.chdir(tmp_path)
    data, status = interfaces.ask_server(tools["microscope_adjust"], {}, port)
    assert status == 503 and "omnimic serve" in data["error"]
    server = uvicorn.Server(uvicorn.Config(interfaces.api(tools), host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    try:
        data, status = interfaces.ask_server(tools["microscope_adjust"], {}, port)
        assert status == 422 and "microscope_start first" in data["error"]
        args = {}
        interfaces.ask_server(tools["microscope_take_image"], args, port)
        assert args["output_dir"] == str(tmp_path / "omnimic_results")  # of the caller, not of the server
    finally:
        server.should_exit = True
        thread.join(5)


def test_restarted_microscope_forgets_the_lens_reading():
    from unittest.mock import MagicMock

    from scope import Scope
    s = Scope.__new__(Scope)  # without Node.js
    s.m = MagicMock()
    s.start(3)
    s.reading = np.ones(10)
    s.start(5)
    assert s.reading is None


def test_release_hash_and_cleanup(monkeypatch, tmp_path):
    import hashlib

    from omnimic import weights

    monkeypatch.delenv("OMNIMIC_WEIGHTS", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OMNIMIC_BASE_URL", tmp_path.as_uri())
    monkeypatch.setattr(weights, "SHA256", {k: hashlib.sha256(k.encode()).hexdigest() for k in weights.SHA256})
    for name in weights.SHA256:
        (tmp_path / name).write_text(name)
    (tmp_path / "metrics.json").write_text("bad")
    with pytest.raises(OSError, match="SHA-256"):
        weights.path()
    assert not list((tmp_path / ".cache/omnimic/weights/core-1").iterdir())
    (tmp_path / "metrics.json").write_text("metrics.json")
    folder = weights.path()
    (tmp_path / "model.pt").unlink()
    assert (weights.path() / "model.pt").read_text() == "model.pt"
    assert folder.name == "core-1"


@pytest.mark.parametrize("name", ["root/js/../../outside", "root/js/link"])
def test_temview_rejects_unsafe_entries(name, tmp_path):
    import tarfile

    from omnimic import weights

    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo(name)
        if name.endswith("link"):
            member.type = tarfile.SYMTYPE
            member.linkname = "../../outside"
        tar.addfile(member)
    with pytest.raises(OSError, match="TEM-view"):
        weights._extract(archive, tmp_path / "runtime")
    assert not (tmp_path / "outside").exists()
