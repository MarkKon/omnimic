"""Build index.html: the film of challenge 3.8 (../../../film) with the scenes of scenes.js in the middle. Run: python3 build.py"""
import base64
import csv
import json
import re
from pathlib import Path

here = Path(__file__).resolve().parent
film = here.parents[2] / "film"
results = here.parent / "results"
CASES = ["ctf-047", "ctf-055", "ctf-005"]
NOTES = {
    "3": None, "5": None, "6b": None,
    "9a": "Task 1.9. From one TEM image the token head reads defocus and astigmatism. From a diffraction pattern it names the crystal, one of three. The lattice constant then comes from a table.",
    "9b": "Defocus erases details of certain sizes and leaves dark rings in the spectrum. Astigmatism makes them oval. The classical way is to fit the rings. We ask the model: 98.7 against 96.8 on 1,000 simulated images.",
    "38": "Task 3.8. Three Ronchigrams, ten lens errors. With them we align a simulated microscope.",
}


def replace(text, old, new):
    assert text.count(old) == 1, f"the 3.8 film has changed near: {old[:60]}"
    return text.replace(old, new)


html = (film / "film.html").read_text()
a, b = html.index("// ---------------------------------------------------------------- 3 problem 1"), html.index("// ---------------------------------------------------------------- 6d every task")
html = html[:a] + (here / "scenes.js").read_text() + html[b:]
html = replace(html, "order=['0','1','2','3','5','6a','6b','6c','6d','6e','7']", "order=['0','1','2','9a','9b','6a','38','6c','6d','6e','7']")
html = replace(html, ",worst:()=>worst([1,1,1,1,1,1])[0]", "")
for key, note in NOTES.items():
    if note is None:
        html, n = re.subn(rf"\n '{key}':'[^\n]*',(?=\n)", "", html)
        assert n == 1, key
html = replace(html, "const NOTES={", "const NOTES={" + "".join(f"'{k}':{json.dumps(v)},\n " for k, v in NOTES.items() if v))

data = json.JSONDecoder().raw_decode((film / "index.html").read_text().split("const D=", 1)[1])[0]
for i in range(73):
    del data["img"][f"f{i}"]  # frames of the alignment run, not shown here
del data["runs"], data["frames"]
told = {r["case"]: r for r in csv.DictReader((results / "predictions.csv").open())}
ctf, fit = (json.loads((results / f).read_text()) for f in ("ctf.json", "grid-fit.json"))
fit = fit["bias_corrected"]
data["optics"] = {
    "cases": [{"case": c, "defocus": float(told[c]["defocus_nm"]), "astigmatism": float(told[c]["astigmatism_nm"])} for c in CASES],
    "score": ctf["all"]["score"], "fit": fit["score"], "weak": ctf["weak_astig_lt3"]["score"],
    "byDose": [ctf[f"dose_{d}"]["score"] for d in (50, 200, 1000, 0)],
    "fitByDose": [fit[f"score_dose_{d}"] for d in ("50", "200", "1000", "noisefree")],
}
for c in CASES:
    for k in ("image", "spectrum", "rings"):
        data["img"][c + k[0]] = "data:image/png;base64," + base64.b64encode((here / f"assets/{c}-{k}.png").read_bytes()).decode()
(here / "index.html").write_text(replace(html, "/*DATA*/", json.dumps(data, separators=(",", ":"))))
print(data["optics"], f"{(here / 'index.html').stat().st_size / 1e6:.1f} MB")
