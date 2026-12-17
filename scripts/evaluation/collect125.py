"""Read small JSON records only. Refresh a summary only when all three picks are present."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])


def collect(study):
    root.mkdir(exist_ok=True)
    records = []
    sizes = {"flow": 140, "joint": 28, "adaptive": 60}
    for pick in (1, 2, 3):
        data = (root / f"pick{pick}" / f"{study}.json").read_text()
        rows = json.loads(data)
        assert all(
            r["pick"] == pick
            and sum(sum(x) for x in r["by_image"].values()) == r["hit"] + r["extra"] + r["miss"]
            for r in rows
        )
        print(study, pick, len(rows), "/", sizes[study])
        records.extend(rows)
    if len(records) != 3 * sizes[study]:
        return
    fields = ["split", "method", "initial", "pct"]
    scores = ["f1", "precision", "recall", "pos_px"]
    keys = sorted({tuple(r.get(k, 0) for k in fields) for r in records})
    with (root / f"{study}.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(fields + scores)
        for key in keys:
            group = [r for r in records if tuple(r.get(k, 0) for k in fields) == key]
            assert len(group) == (9 if study == "adaptive" else 3)
            writer.writerow(
                [
                    *key,
                    *(
                        mean(vals) if (vals := [r[k] for r in group if r[k] is not None]) else None
                        for k in scores
                    ),
                ]
            )


if __name__ == "__main__":
    for study in ("flow", "joint", "adaptive"):
        collect(study)
