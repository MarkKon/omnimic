"""Run the official scorer. Resolve downloads before starting its timer."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from omnimic import weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="1-10", help="e.g. 1-3,7")
    parser.add_argument(
        "--baseline", action="store_true", help="use the public TEM-only controller"
    )
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    scorer = here.parents[1] / "vendor/scorers/align_3_8"
    os.environ["TEMVIEW_ROOT"] = str(weights.temview())
    if args.baseline:
        entry = scorer / "baseline_submission.py"
    else:
        os.environ["OMNIMIC_WEIGHTS"] = str(weights.path())
        entry = here / "submission.py"
    subprocess.run(
        [sys.executable, scorer / "evaluate.py", entry, "--seeds", args.seeds, "--out", args.out],
        check=True,
    )


if __name__ == "__main__":
    main()
