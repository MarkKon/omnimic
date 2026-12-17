"""Put data and images into film.html -> index.html (one self-contained file). Run: python3 build.py"""
import base64
import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
A = here / "assets"
uri = lambda f: f"data:image/{ {'jpg': 'jpeg', 'svg': 'svg+xml'}.get(f[-3:], 'png')};base64," + base64.b64encode((A / f).read_bytes()).decode()
study = json.loads((here / "../challenges/3.8/results/study-101.json").read_text())
pick = lambda condition, method: [r for r in study if (r["condition"], r["method"]) == (condition, method)]
runs = pick("standard", "combine, stop")
replay = json.loads((A / "replay/replay.json").read_text())
assert len(runs) == 50 and all(len(r["states"]) * 3 == r["images"] for r in runs)
data = {
    "wall": [[r["key"], r["label"]] for r in json.loads((A / "wall/sources.json").read_text())],
    "gallery": json.loads((A / "all/answers.json").read_text()),
    "img": {k: uri(f) for k, f in {
        **{f.stem: f"wall/{f.name}" for f in (A / "wall").glob("*.jpg")},
        **{f.stem: f"all/{f.name}" for f in (A / "all").glob("*.png")},
        **{f"team_{f.stem}": f"team/{f.name}" for f in (A / "team").iterdir() if f.suffix in (".jpg", ".svg")},
        "focus": "replay/read-1-focus.png", "plus": "replay/read-1-plus30.png", "minus": "replay/read-1-minus30.png",
        **{f"f{i}": f"replay/ronch-{i:03d}.jpg" for i in range(73)},
        "crystal": "tasks/columns_in2se3_simulated.png", "map": "tasks/columns_map.png", "wse2": "tasks/wse2_vacancies.png",
        "diff": "tasks/diffraction.png", "cell": "tasks/bacterium_cryo_em.png", "mask": "tasks/bacterium_cryo_em_bacteria.png"}.items()},
    "runs": [{"seed": r["seed"], "e": [r["start"]["phase_error"], *(s["phase_error"] for s in r["states"])], "score": r["score"], "images": r["images"]} for r in runs],
    "frames": [f["phase_error"] for f in replay["frames"]],
    "first": json.loads((A / "calibration.json").read_text()),
    "diff": json.loads((A / "tasks/diffraction.json").read_text()),
    "defects": [[float(a), float(b)] for a, b, _ in list(csv.reader((A / "tasks/wse2_vacancies_defects.csv").open()))[1:]],
}
(here / "index.html").write_text((here / "film.html").read_text().replace("/*DATA*/", json.dumps(data, separators=(",", ":"))))
end = [r["phase_error"] for r in runs]
print("passed", sum(e < 2.609 for e in end), "| error 1 or less", sum(e <= 1 for e in end), "| images", sum(r["images"] for r in runs) / 50, "| score", sum(r["score"] for r in runs) / 50, "| worst", max(end))
print("seed 101: study", [s["phase_error"] for s in runs[0]["states"]], "film", [round(replay["frames"][i]["phase_error"], 2) for i in (24, 48, 72)])
