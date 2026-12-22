"""Regenerate the factorial study, result tables, and report figures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "train.csv"
RESULTS = ROOT / "results"
CHUNKS = 8


def run_script(script, *args):
    env = os.environ.copy()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[variable] = "1"
    subprocess.run(
        [sys.executable, "-X", "utf8", script, *map(str, args)],
        cwd=ROOT,
        env=env,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, CHUNKS + 1), default=1)
    args = parser.parse_args()
    if not DATA.is_file():
        parser.error("Missing data/train.csv. See data/README.md for download instructions.")

    RESULTS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RESULTS) as scratch:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [
                pool.submit(run_script, "run_experiments.py", DATA, scratch, chunk, CHUNKS)
                for chunk in range(CHUNKS)
            ]
            for job in jobs:
                job.result()

        tables = (
            ("cv_results", "cv_results_all.csv", ["features", "target", "outliers", "model", "fold"], 720),
            ("sensitivity", "sensitivity_folds.csv", ["model", "outliers", "fold"], 150),
        )
        for prefix, filename, keys, row_count in tables:
            chunks = sorted(Path(scratch).glob(f"{prefix}_chunk*.csv"))
            scores = pd.concat(map(pd.read_csv, chunks), ignore_index=True).sort_values(keys)
            if len(scores) != row_count or scores.duplicated(keys).any():
                raise ValueError(f"Expected {row_count} unique rows for {filename}.")
            scores.to_csv(Path(scratch) / filename, index=False)
        for _, filename, _, _ in tables:
            (Path(scratch) / filename).replace(RESULTS / filename)

    for script in ("analyze.py", "analyze_extra.py"):
        run_script(script)


if __name__ == "__main__":
    main()
