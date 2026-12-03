"""Compare the current outputs with earlier ones and fail on any difference. Usage, from super_resolution:
    python -m scripts.compare_outputs [--baseline DIR] [--metrics NEW_RUN_DIR OLD_RUN_DIR [OLD_RUN_DIR ...]]
--baseline: DIR has the layout of data/ (DIR/processed/..., DIR/interim/regions/...); every file in it is
compared with the same file under data/ (JSON and parquet numbers with a relative tolerance, rasters and .npy
exactly). --metrics: values of the new metrics.csv are compared with the old ones on the rows both contain."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd

from satsr.data.config.general_configs import COMPARE_REL_TOL, DATA_ROOT
from satsr.utils.io.rasters import read_array
from satsr.utils.json_logs import read_json


def numbers_equal(a, b):
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=COMPARE_REL_TOL, abs_tol=1e-12)


def json_diffs(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        diffs = [f"{path}/{k}: only in one file" for k in sorted(a.keys() ^ b.keys())]
        return diffs + [d for k in a.keys() & b.keys() for d in json_diffs(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in json_diffs(x, y, f"{path}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if numbers_equal(a, b) else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def parquet_diffs(old, new):
    a, b = pd.read_parquet(old), pd.read_parquet(new)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return [f"columns or row count differ: {list(a.columns)} x {len(a)} vs {list(b.columns)} x {len(b)}"]
    diffs = []
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        if np.issubdtype(x.dtype, np.number) and np.issubdtype(y.dtype, np.number):
            same = np.allclose(x, y, rtol=COMPARE_REL_TOL, atol=0, equal_nan=True)
        else:
            same = np.array_equal(x, y)
        if not same:
            diffs.append(f"column {col}")
    return diffs


def file_diffs(old, new):
    if not new.exists():
        return ["missing"]
    if old.suffix == ".json":
        return json_diffs(read_json(old), read_json(new))
    if old.suffix == ".parquet":
        return parquet_diffs(old, new)
    if old.suffix == ".tif":
        return [] if np.array_equal(read_array(old), read_array(new)) else ["pixel values differ"]
    if old.suffix == ".npy":
        return [] if np.array_equal(np.load(old), np.load(new)) else ["values differ"]
    return []


def metric_values(run_dir):
    with open(Path(run_dir) / "metrics.csv") as f:
        return {(r["fold"], r["g"], r["shifted"], r["metric"], r["band"]): float(r["value"]) for r in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline")
    parser.add_argument("--metrics", nargs="+")
    args = parser.parse_args()

    failed = []
    if args.baseline:
        baseline = Path(args.baseline)
        files = sorted(p for p in baseline.rglob("*") if p.is_file())
        for old in files:
            diffs = file_diffs(old, DATA_ROOT / old.relative_to(baseline))
            if diffs:
                failed.append(str(old.relative_to(baseline)))
                print("DIFFERENT", old.relative_to(baseline), diffs[:5])
        print("files compared", len(files), "different", len(failed))
    if args.metrics:
        new = metric_values(args.metrics[0])
        old = {}
        for run_dir in args.metrics[1:]:
            old.update(metric_values(run_dir))
        common = sorted(new.keys() & old.keys())
        diffs = [key for key in common if not numbers_equal(old[key], new[key])]
        for key in diffs:
            print("DIFFERENT metric", key, old[key], new[key])
        print("metric values compared", len(common), "different", len(diffs))
        if not common or diffs:
            failed.append("metrics.csv")
    if failed:
        raise SystemExit(f"outputs differ: {failed}")
    print("all compared outputs are identical")


if __name__ == "__main__":
    main()
