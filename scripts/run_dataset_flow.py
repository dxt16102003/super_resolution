"""Run the whole offline dataset flow in order, optionally the bicubic baseline, then optionally compare the
outputs with a copy saved before the run. Each step runs as its own process and the run stops at the first
failing step. Usage, from the super_resolution folder:
    python -m scripts.run_dataset_flow [--evaluate] [--baseline DIR] [--reference-runs RUN_DIR ...]
"""
import argparse
import subprocess
import sys

from satsr.data.config.evaluation_configs import EVAL_RUNS_DIR
from satsr.data.config.general_configs import DATASET_FLOW_STEPS
from satsr.utils.json_logs import new_run_dir


def run(args):
    print("run", " ".join(args))
    subprocess.run([sys.executable, *args], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true", help="also run evaluate.py on all folds (slow)")
    parser.add_argument("--baseline", help="folder with copies of data/processed and data/interim/regions")
    parser.add_argument("--reference-runs", nargs="*", default=[],
                        help="older bicubic run folders whose metrics.csv values must be reproduced")
    args = parser.parse_args()

    for module in DATASET_FLOW_STEPS:
        run(["-m", module])
    compare = []
    if args.evaluate:
        eval_dir = new_run_dir(EVAL_RUNS_DIR, "dataset_flow_")
        run(["evaluate.py", "--run-id", eval_dir.name])
        if args.reference_runs:
            compare += ["--metrics", str(eval_dir), *args.reference_runs]
    if args.baseline:
        compare += ["--baseline", args.baseline]
    if compare:
        run(["-m", "scripts.compare_outputs", *compare])


if __name__ == "__main__":
    main()
