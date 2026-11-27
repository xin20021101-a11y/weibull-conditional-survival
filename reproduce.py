"""Reproduce the tables, resampling analysis and five journal figures."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

from weibull_efficiency.data import CSV_SHA256


def run(module, *arguments):
    subprocess.run([sys.executable, "-m", "weibull_efficiency." + module, *map(str, arguments)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the SMRD piccioto.RData file.")
    parser.add_argument("--workers", type=int, default=4, help="Number of bootstrap processes.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    data = Path("data/piccioto.csv")
    if args.source is not None:
        run("data", "--source", args.source, "--output", data)
    elif not data.exists() or hashlib.sha256(data.read_bytes()).hexdigest() != CSV_SHA256:
        run("data", "--output", data)
    run("analysis", "--data", data)
    run("bootstrap", "--data", data, "--indices", "data/bootstrap_indices.npz", "--workers", args.workers)
    run("check")
    run("figures", "--recompute", "--bootstrap-grid", "results/bootstrap_grid.csv")


if __name__ == "__main__":
    main()
