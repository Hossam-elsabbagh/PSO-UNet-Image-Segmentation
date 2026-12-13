"""Run the CPU-constrained Oxford development comparison in an isolated directory."""

import argparse
import json
from pathlib import Path
import time

import torch

from enhanced.experiment import Experiment, ROOT, atomic_json, lock, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "enhanced/runs/cpu-screening")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.device = "cpu"
    output = args.output.resolve()
    if args.threads < 1 or not output.is_relative_to(ROOT / "enhanced/runs"):
        parser.error("Choose a positive thread count and an output under enhanced/runs.")
    torch.set_num_threads(args.threads)
    profile = read_json(ROOT / "enhanced/configs/cpu-screening.json")
    with lock(output):
        experiment = Experiment(profile, output, args)
        try:
            experiment.run()
        except BaseException as exc:
            atomic_json(output / "interrupted.json", {"error": repr(exc), "time_unix": time.time()})
            raise


if __name__ == "__main__":
    main()
