"""Refit a common-shape Weibull model for each within-group yarn resample."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

# Independent processes handle separate draws. Each process uses one BLAS thread.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from scipy.stats import binomtest

from . import physical
from .calibration import fit, read_groups


STRENGTHS = (2, 3, 4)
RATES = (0.2, 0.4, 0.6)
HORIZONS = (15, 25, 35)
LABEL_COST_SHARE = 0.2


def read_indices(path, groups):
    """Read zero-based indices into the 80-inch and 30-inch groups in CSV order."""
    with np.load(path, allow_pickle=False) as source:
        arrays = [source[name] for name in ("g80", "g30")]
    for indices, group in zip(arrays, groups):
        if indices.ndim != 2 or indices.shape[1] != len(group):
            raise ValueError("Each index row must have one entry per original group observation")
        if not np.issubdtype(indices.dtype, np.integer) or not indices.size:
            raise ValueError("Resampling indices must form a nonempty integer array")
        if indices.min() < 0 or indices.max() >= len(group):
            raise ValueError("Resampling index lies outside its group")
    if len(arrays[0]) != len(arrays[1]):
        raise ValueError("Both index arrays must have the same number of draws")
    return arrays


def efficiencies(pars, cutoff, strength, gamma, horizons):
    """Share each observed-information calculation across its prediction horizons."""
    scaled_cutoff = cutoff / physical.TIME_UNIT
    info, _, _ = physical.information(pars, strength, gamma, 80, 0.15, cutoff=scaled_cutoff)
    return [
        physical.risks(info, pars, h, cutoff=scaled_cutoff)["ARE"]
        for h in horizons
    ]


def winner(are):
    if are == 1:
        return "tie"
    return "J" if are > 1 else "CC"


def evaluate_draw(job):
    draw, samples = job
    k, (lambda0, lambda1) = fit(samples)
    pars = (lambda0 / physical.TIME_UNIT, lambda1 / physical.TIME_UNIT, k)
    grid = []
    for strength in STRENGTHS:
        for gamma in RATES:
            values = efficiencies(pars, 85, strength, gamma, HORIZONS)
            for h, are in zip(HORIZONS, values):
                grid.append(dict(draw=draw, cutoff=85, h=h, strength=strength, gamma=gamma,
                                 ARE=are, budget_ARE_sM0=are / (1 - LABEL_COST_SHARE * gamma)))

    (a85,) = efficiencies(pars, 85, 3, 0.71, (35,))
    a25, a35 = efficiencies(pars, 100, 3, 0.6, (25, 35))
    budget85 = a85 / (1 - LABEL_COST_SHARE * 0.71)
    # Below this overhead share, joint analysis has smaller first-order MSE at
    # equal expected expenditure in every setting on the grid.
    threshold = min(row["ARE"] - 1 + LABEL_COST_SHARE * row["gamma"] for row in grid)
    summary = dict(
        draw=draw, lambda0_kilocycles=float(lambda0), lambda1_kilocycles=float(lambda1), k=float(k),
        ARE85_h35_gamma71=a85, budget_ARE85_h35_gamma71=budget85,
        ARE100_h25_gamma60=a25, ARE100_h35_gamma60=a35,
        winner_equal_n_85=winner(a85), winner_equal_budget_85=winner(budget85),
        winner_h25_100=winner(a25), winner_h35_100=winner(a35),
        min_grid_ARE=min(row["ARE"] for row in grid),
        min_grid_budget_ARE_sM0=min(row["budget_ARE_sM0"] for row in grid),
        common_sM_threshold=threshold,
        adverse_cells_equal_n=sum(row["ARE"] < 1 for row in grid),
        adverse_cells_equal_budget_sM0=sum(row["budget_ARE_sM0"] < 1 for row in grid),
    )
    return summary, grid


def wilson95_pct(count, draws):
    """Two-sided Wilson interval for a resampling frequency, in percent."""
    interval = binomtest(count, draws).proportion_ci(confidence_level=0.95, method="wilson")
    return {"lower": 100 * interval.low, "upper": 100 * interval.high}


def summarize(draws):
    if not draws:
        raise ValueError("At least one resample is required")
    thresholds = np.array([row["common_sM_threshold"] for row in draws])
    adverse_equal_n = sum(row["adverse_cells_equal_n"] > 0 for row in draws)
    adverse_budget = {str(s): int((thresholds < s).sum()) for s in (0, 0.05, 0.1)}
    budget_pairs = Counter()
    horizon_pairs = Counter()
    overlap = 0
    for row in draws:
        budget = row["winner_equal_n_85"] + "/" + row["winner_equal_budget_85"]
        horizon = row["winner_h25_100"] + "/" + row["winner_h35_100"]
        budget_pairs[budget] += 1
        horizon_pairs[horizon] += 1
        overlap += budget == "CC/J" and horizon == "J/CC"
    return dict(
        draws=len(draws),
        grid_cells_per_draw=len(STRENGTHS) * len(RATES) * len(HORIZONS),
        additional_cells_per_draw=3,
        adverse_draws_equal_n=adverse_equal_n,
        adverse_cells_equal_n=sum(row["adverse_cells_equal_n"] for row in draws),
        adverse_cells_equal_budget_sM0=sum(row["adverse_cells_equal_budget_sM0"] for row in draws),
        adverse_draws_equal_budget=adverse_budget,
        adverse_frequency_wilson95_pct={
            "equal_sample_size": wilson95_pct(adverse_equal_n, len(draws)),
            "equal_expected_expenditure": {
                share: wilson95_pct(count, len(draws)) for share, count in adverse_budget.items()
            },
        },
        common_sM_threshold_percentiles_pct={
            str(p): float(100 * np.percentile(thresholds, p, method="linear")) for p in (2.5, 50, 97.5)
        },
        equal_size_then_equal_budget=dict(sorted(budget_pairs.items())),
        horizon_25_then_35=dict(sorted(horizon_pairs.items())),
        both_directional_reversals=overlap,
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(data, indices, output, workers):
    if workers < 1:
        raise ValueError("workers must be a positive integer")
    groups = read_groups(data)
    group80, group30 = read_indices(indices, groups)
    jobs = ((i, (groups[0][a], groups[1][b])) for i, (a, b) in enumerate(zip(group80, group30), 1))
    draws = []
    grid = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for draw, cells in pool.map(evaluate_draw, jobs, chunksize=5):
            draws.append(draw)
            grid.extend(cells)
    summary = summarize(draws)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        write_csv(stage / "bootstrap_grid.csv", grid)
        write_csv(stage / "bootstrap_draws.csv", draws)
        (stage / "bootstrap_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for path in stage.iterdir():
            path.replace(output / path.name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Piccioto yarn CSV")
    parser.add_argument("--indices", type=Path, required=True, help="within-group indices, NPZ")
    parser.add_argument("--output", type=Path, default=Path("results"), help="directory for results")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.indices, args.output, args.workers), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
