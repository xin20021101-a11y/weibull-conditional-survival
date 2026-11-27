"""Draw Figures 1–3, S1 and S2 or recompute their plotted values."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import figure_panels, figure_values


FIGURES = ("Fig1", "Fig2", "Fig3", "FigS1", "FigS2")
TOLERANCE = 1e-7


def compare(values, reference, name):
    """Report maximum absolute error for each coordinate, series or marker set."""
    if isinstance(reference, dict):
        if not isinstance(values, dict) or values.keys() != reference.keys():
            raise ValueError(f"{name}: series names differ from the reference")
        return {k: compare(values[k], ref, f"{name}.{k}") for k, ref in reference.items()}
    actual = np.asarray(values, dtype=float)
    expected = np.asarray(reference, dtype=float)
    if actual.shape != expected.shape:
        raise ValueError(f"{name}: expected shape {expected.shape}, got {actual.shape}")
    error = float(np.max(np.abs(actual - expected)))
    if not np.isfinite(error) or error > TOLERANCE:
        raise ValueError(f"{name}: maximum absolute difference {error:g} exceeds {TOLERANCE:g}")
    return {"count": int(expected.size), "max_absolute_difference": error}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/figures"),
                        help="Directory for the figure PDFs and recomputed values.")
    parser.add_argument("--reference-dir", type=Path, default=Path("reference"),
                        help="Directory containing figure_values.json.gz and bootstrap_grid.csv.gz.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Directory containing piccioto.csv for refitting Figure S2.")
    parser.add_argument("--bootstrap-grid", type=Path,
                        help="Figure S2 input. Default: results/bootstrap_grid.csv if present, "
                             "otherwise the reference bootstrap_grid.csv.gz.")
    parser.add_argument("--figures", nargs="+", choices=FIGURES, default=FIGURES,
                        help="Figures to render. Default: all five.")
    parser.add_argument("--recompute", action="store_true",
                        help="Recalculate every selected series, compare it with the reference "
                             "and draw the newly computed values.")
    parser.add_argument("--comparison-output", type=Path, help="Optional JSON with the size and maximum absolute difference of each recomputed series.")
    args = parser.parse_args(argv)
    if args.comparison_output is not None and not args.recompute:
        parser.error("--comparison-output requires --recompute.")

    reference = json.loads(gzip.decompress((args.reference_dir / "figure_values.json.gz").read_bytes()))
    args.output.mkdir(parents=True, exist_ok=True)
    calculations = {
        "Fig1": figure_values.mechanism,
        "Fig2": lambda: figure_values.efficiency_profiles(("D", "kappa", "rho", "alpha")),
        "Fig3": figure_values.joint_boundaries,
        "FigS1": lambda: figure_values.efficiency_profiles(("pi", "Omega")),
    }
    bootstrap_grid = args.bootstrap_grid or Path("results/bootstrap_grid.csv")
    if args.bootstrap_grid is None and not bootstrap_grid.exists():
        bootstrap_grid = args.reference_dir / "bootstrap_grid.csv.gz"
    calculations["FigS2"] = lambda: figure_values.yarn_calibration(
        args.data_dir / "piccioto.csv", bootstrap_grid)
    checks, new_values = {}, {}
    for name in dict.fromkeys(args.figures):
        values = reference[name]
        if args.recompute:
            values = calculations[name]()
            checks[name] = compare(values, reference[name], name)
            new_values[name] = values
        path = args.output / f"{name}.pdf"
        figure_panels.draw(name, values, path)
    if args.comparison_output is not None:
        report = {"absolute_tolerance": TOLERANCE, "series": checks}
        if "FigS2" in checks:
            report["bootstrap_grid"] = bootstrap_grid.name
        args.comparison_output.parent.mkdir(parents=True, exist_ok=True)
        args.comparison_output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.recompute:
        encoded = (json.dumps(new_values, separators=(",", ":"), allow_nan=False) + "\n").encode()
        name = "figure_values"
        if set(new_values) != set(FIGURES):
            name += "_" + "_".join(figure for figure in FIGURES if figure in new_values)
        (args.output / f"{name}.json.gz").write_bytes(gzip.compress(encoded, mtime=0))


if __name__ == "__main__":
    main()
