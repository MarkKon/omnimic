"""Make this film out of the 3.8 film: python3 challenges/1.20/film/build.py

Takes the finished film/index.html, replaces the alignment part by the two slides in slides.js, and keeps everything else.
Every replacement must fit exactly once, so a changed 3.8 film stops the build instead of breaking this one.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
results = here.parent / "results"
html = (here / "../../../film/index.html").resolve().read_text()
slides = (here / "slides.js").read_text()


def uri(x, name):
    Image.fromarray(x).save(here / name)
    return "data:image/png;base64," + base64.b64encode((here / name).read_bytes()).decode()


def swap(old, new):
    global html
    assert html.count(old) == 1, (html.count(old), old[:80])
    html = html.replace(old, new)


def section(start, stop, new):
    global html
    a, b = html.index(start), html.index(stop)
    assert a < b and html.count(start) == html.count(stop) == 1
    html = html[:a] + new + html[b:]


tile = json.loads((results / "example.json").read_text())[0]
z = np.load(results / "tiles.npz")
ours = json.loads((results / "spacing.json").read_text())["scores"]
atomap = json.loads((results / "native.json").read_text())
read = lambda k: [ours[f"spacing/test_turns_spacing_{k}"], atomap[f"spacing_{k}"]]
# One connected path through the crystal: across the gap, out of plane, in plane.
path = {"vdw_gap": (4, 10), "out_of_plane": (10, 12), "in_plane": (12, 16)}
pairs = {d["kind"]: d for d in tile["distances"] if path[d["kind"]] == tuple(d["columns"])}
col = {
    "atoms": tile["all_columns_xy"],
    "rows": [{"name": n, "ends": [tile["columns_xy"][i] for i in pairs[k]["columns"]], "pm": pairs[k]["pm"], "true": pairs[k]["true_pm"],
              "bias": read(k + "_bias_pm"), "std": read(k + "_std_pm")}
             for k, n in (("in_plane", "In plane"), ("out_of_plane", "Out of plane"), ("vdw_gap", "Van der Waals gap"))],
    "err": read("matched_err_pm"), "f1": read("f1"),
}

line = re.search(r"^const D=(\{.*\});$", html, re.M)
data = json.loads(line[1])
data["img"] = {k: v for k, v in data["img"].items() if not re.fullmatch(r"f\d+", k)}  # the alignment replay is not shown here
for k in ("runs", "frames"):
    del data[k]
data["col"] = col
data["img"]["col"] = uri(z["x"][0, 0], "tile.png")
data["img"]["colmap"] = uri((z["pred"][0].clip(0, 1) * 255).round().astype("uint8"), "map.png")
html = html[: line.start(1)] + json.dumps(data, separators=(",", ":")) + html[line.end(1):]

part = dict(re.findall(r"^//# (\w+)\n(.*?)(?=^//# |\Z)", slides, re.M | re.S))
swap("LEN['3']=3.5;", "LEN['38']=3.5;")
section("HOLD['3']=2;\nS['3']=", "// ---------------------------------------------------------------- 5 ten", part["carbon"] + part["columns"])
section("// ---------------------------------------------------------------- 5 ten", "// ---------------------------------------------------------------- 6 three", part["distances"])
section("LEN['6a']=4;", "LEN['6b']=5.1;", part["defect"])
swap("const TASK={", "const TASK={col:['1.20','Accurate Interatomic Distance Measurement in STEM Images'],")
swap("const one={", "const one={" + part["question"].strip() + "\n ")
swap(",worst:()=>worst([1,1,1,1,1,1])[0]", "")
swap("'3','5','6a'", "'3','5','38','6a'")
section(" '3':'Task 3.8", " '6a':'Task 1.25", part["notes"])
swap("Those four are part of nine", "Those five are part of nine")
(here / "index.html").write_text(html)
print("index.html", len(html) // 1000, "kB", json.dumps(col["rows"]), col["err"], col["f1"])
