"""Run the offline dataset steps in order (one process each, stop at the first failure), then optionally the
bicubic baseline. Usage: python -m scripts.run_dataset_flow [--evaluate]"""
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
    args = parser.parse_args()
    for module in DATASET_FLOW_STEPS:
        run(["-m", module])
    if args.evaluate:
        run(["evaluate.py", "--run-id", new_run_dir(EVAL_RUNS_DIR, "dataset_flow_").name])


if __name__ == "__main__":
    main()
