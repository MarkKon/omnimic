"""Score Challenge 3 predictions against the truth.

    python score_analysis.py predictions.csv TRUTH.csv [--by-dose cases.csv]

predictions.csv has one row per case: case, defocus_nm, astigmatism_nm, astigmatism_deg (CTF cases) or case,
specimen, a_A (diffraction cases). Missing cases score 0.

CTF case score: 100 · g(Δdefocus, 5 nm) · g(Δastigmatism, 3 nm) · axis factor, with g(e, t) = exp(−(e/t)²): errors
well inside the tolerance cost little, failures cost everything. The axis factor is g(Δangle, 10°), weighted by
how much astigmatism there is (an axis means little below 3 nm).
Diffraction case score: 50 for the right specimen + 50 · g(Δa, 0.02 Å).
"""
import argparse
import csv
import json
import math
from collections import defaultdict


def rows(path):
    with open(path) as f:
        return {r["case"]: r for r in csv.DictReader(f)}


def num(r, k):
    try:
        return float(r.get(k, ""))
    except ValueError:
        return None


def g(e, t):
    return math.exp(-((e / t) ** 2))


def case_score(p, t) -> float:
    if p is None:
        return 0.0
    if t.get("specimen"):
        s = 50.0 if (p.get("specimen") or "").strip().lower() == t["specimen"] else 0.0
        a = num(p, "a_A")
        return s + (50 * g(a - float(t["a_A"]), 0.02) if a is not None else 0)
    df, a1, ang = num(p, "defocus_nm"), num(p, "astigmatism_nm"), num(p, "astigmatism_deg")
    if df is None or a1 is None:
        return 0.0
    tdf, ta1, tang = float(t["defocus_nm"]), float(t["astigmatism_nm"]), float(t["astigmatism_deg"])
    s = g(df - tdf, 5) * g(a1 - ta1, 3)
    w = min(1.0, ta1 / 3)
    if ang is not None:
        d = abs((ang - tang + 90) % 180 - 90)
        s *= (1 - w) + w * g(d, 10)
    else:
        s *= 1 - w
    return 100 * s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions")
    ap.add_argument("truth")
    ap.add_argument("--by-dose", help="cases.csv, to break the score down by dose")
    a = ap.parse_args(argv)
    P, T = rows(a.predictions), rows(a.truth)
    per = {c: case_score(P.get(c), t) for c, t in T.items()}
    parts = defaultdict(list)
    for c, s in per.items():
        parts["ctf" if c.startswith("ctf") else "diffraction"].append(s)
    out = {k: round(sum(v) / len(v), 1) for k, v in parts.items()}
    out["total"] = round(sum(out.values()) / len(out), 1)
    if a.by_dose:
        C = rows(a.by_dose)
        d = defaultdict(list)
        for c, s in per.items():
            d[f"{C[c]['part']} @ {C[c]['counts_per_px']}"].append(s)
        out["by_dose"] = {k: round(sum(v) / len(v), 1) for k, v in sorted(d.items())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
