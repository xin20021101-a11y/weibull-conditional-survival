"""Compare successive quadrature rules on the numerical profiles in Section 4."""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .model import evaluate
from .profiles import REFERENCE


RULES = ((24, 0.50), (48, 0.25), (72, 0.18), (104, 0.12), (144, 0.08))
RELATIVE_TOLERANCE = 2e-7
ABSOLUTE_TOLERANCE = 2e-8
VARIANCES = ("V_CC", "V_A", "V_B", "V_J")
COMPONENTS = ("logARE", "mathcal_G", "mathcal_L_E", "mathcal_L_T", "N")
# Omega is last so that consecutive horizons reuse the same record information.
PARAMETERS = ("pi", "D", "kappa", "rho", "alpha", "Omega")


def profile_locations(figures):
    """Read design coordinates only; all information quantities are recomputed."""
    locations = set()

    def add(setting, **coordinates):
        point = REFERENCE[setting] | coordinates
        locations.add(tuple(point[name] for name in PARAMETERS))

    for strength in figures["Fig1"]["alpha"]:
        add("P", alpha=strength)
    for figure, axes in (("Fig2", ("D", "kappa", "rho", "alpha")),
                         ("FigS1", ("pi", "Omega"))):
        for axis in axes:
            for setting in REFERENCE:
                for abscissa, _ in figures[figure][axis][setting]:
                    add(setting, **{axis: abscissa})

    joint = figures["Fig3"]
    mesh = joint["mesh"]
    for omega, curve in joint["curves"].items():
        # Section 4.3 gives the range over the grid at all three multipliers.
        for rate in mesh["rate"]:
            for kappa in mesh["kappa"]:
                add("R", rho=rate, kappa=kappa, Omega=float(omega))
        for rate, lower, upper in zip(curve["rate"], curve["lower"], curve["upper"], strict=True):
            for kappa in (lower, upper):
                add("R", rho=rate, kappa=kappa, Omega=float(omega))
    # Check the endpoints used for the finite differences in panels (c) and (d).
    for coordinate, endpoints in (("rho", (mesh["rate"][0], mesh["rate"][-1])),
                                  ("Omega", (min(map(float, joint["curves"])),
                                             max(map(float, joint["curves"]))))):
        for kappa in joint["changes"][coordinate]["kappa"]:
            for value in endpoints:
                add("R", kappa=kappa, **{coordinate: value})
    return sorted(locations)


def rule_difference(coarse, fine):
    errors = {}
    for name in VARIANCES + COMPONENTS:
        value = fine[name]
        difference = abs(value - coarse[name])
        if name in VARIANCES:
            if value <= 0:
                raise ArithmeticError(f"Nonpositive {name} under the finer rule.")
            difference /= value
        if not math.isfinite(difference):
            raise ArithmeticError(f"Nonfinite quadrature difference for {name}.")
        errors[name] = difference
    return errors


def assess(locations):
    counts = Counter()
    maxima = {}
    for location in locations:
        point = dict(zip(PARAMETERS, location))
        coarse = evaluate(**point, n=RULES[0][0], step=RULES[0][1])
        for coarse_rule, fine_rule in zip(RULES, RULES[1:]):
            order, width = fine_rule
            fine = evaluate(**point, n=order, step=width)
            differences = rule_difference(coarse, fine)
            if (max(differences[k] for k in VARIANCES) < RELATIVE_TOLERANCE
                    and max(differences[k] for k in COMPONENTS) < ABSOLUTE_TOLERANCE):
                counts[fine_rule] += 1
                for name, value in differences.items():
                    if name not in maxima or value > maxima[name]["difference"]:
                        maxima[name] = {"difference": value, "coordinates": point,
                                        "coarse_rule": coarse_rule, "fine_rule": fine_rule}
                break
            coarse = fine
        else:
            raise ArithmeticError(f"Quadrature tolerances exceeded at {point}: {differences}")
    if not counts:
        raise ValueError("No profile coordinates supplied.")
    return {
        "distinct_settings": sum(counts.values()),
        "relative_tolerance_V": RELATIVE_TOLERANCE,
        "absolute_tolerance_components_and_logARE": ABSOLUTE_TOLERANCE,
        "rules": [{"order": n, "panel_width": step, "settings_converged": counts[n, step]}
                  for n, step in RULES],
        "largest_relative_difference": {name: maxima[name] for name in VARIANCES},
        "largest_absolute_difference": {name: maxima[name] for name in COMPONENTS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", type=Path, default=Path("reference/figure_values.json.gz"),
                        help="Figure file supplying the grids and crossing locations.")
    parser.add_argument("--output", type=Path, default=Path("results/quadrature.json"))
    args = parser.parse_args()
    with gzip.open(args.coordinates, "rt", encoding="utf-8") as stream:
        locations = profile_locations(json.load(stream))
    summary = assess(locations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8", delete=False) as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(args.output)
    print(f"{summary['distinct_settings']} profile settings meet the S4.2 tolerances.")


if __name__ == "__main__":
    main()
