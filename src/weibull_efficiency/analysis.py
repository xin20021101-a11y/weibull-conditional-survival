"""Reproduce the population comparisons and yarn tables from the SMRD data."""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from . import physical
from .calibration import (
    CUTOFF, GROUP_CODES, HORIZONS, LABEL_COST_SHARE, RATES, STRENGTHS,
    fit, read_groups, shape_test, survival_by_class, yarn_point,
)
from .figure_values import joint_kappa_grid, population
from .model import evaluate
from .profiles import REFERENCE, joint_crossings, reference_crossings, yarn_weak_strength


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table3():
    """The raw zero-overhead boundary is (1 - ARE)/gamma for a strict inequality."""
    settings = {**REFERENCE, "MCAR(P)": REFERENCE["P"] | {"alpha": 0.0}}
    rows = []
    for name, settings_at_truth in settings.items():
        point = evaluate(**settings_at_truth, n=64, step=0.20)
        are, gamma = point["ARE"], point["rho"]
        rows.append({
            "setting": name, "gamma": gamma, "ARE": are,
            "label_share_boundary": (1 - are) / gamma,
            "all_label_shares_favour_J": are > 1,
            "overhead_boundary": are - 1 + LABEL_COST_SHARE * gamma,
        })
    return rows


def horizon_reversal():
    """Relative efficiencies at the two Figure 3(d) endpoints cited in Section 4.3."""
    kappa_grid = joint_kappa_grid()
    kappa = kappa_grid[np.argmin(abs(kappa_grid - 0.1682))]
    rows = []
    for omega in (2.05, 2.35):
        point = population("R", kappa=kappa, Omega=omega)
        rows.append({"reference_setting": "R", "pi": point["pi"], "D": point["D"], "kappa": kappa,
                     "Omega": omega, "gamma": point["rho"], "strength": point["alpha"],
                     "ARE": point["ARE"]})
    return rows


def point_row(shape, scales, cutoff, h, gamma, strength):
    point = yarn_point(shape, scales, cutoff, h, gamma, strength, n=64, step=0.20)
    are = point["ARE"]
    cost_ratio = 1 - LABEL_COST_SHARE * gamma
    return {"cutoff": cutoff, "h": h, "gamma": gamma, "strength": strength,
            "xi0": point["xi0"], "ARE": are, "budget_ARE": are / cost_ratio,
            "overhead_boundary": are - 1 + LABEL_COST_SHARE * gamma,
            "J_MSE_change_pct_equal_n": 100 * (1 / are - 1),
            "J_MSE_change_pct_equal_budget": 100 * (cost_ratio / are - 1),
            "psi": point["psi"], "G": point["mathcal_G"], "L_E": point["mathcal_L_E"],
            "L_T": point["mathcal_L_T"], "net_gain": point["N"]}


def survival_tables(groups, shape, scales, cutoff85_rows):
    """Group-balance survival functions first, then condition on surviving to 85."""
    table4b, table_s1 = [], []
    ns = np.array([len(group) for group in groups])
    at_cutoff = np.array([np.sum(group > CUTOFF) for group in groups])
    fitted_start = survival_by_class(shape, scales, CUTOFF)
    for h in HORIZONS:
        at_end = np.array([np.sum(group > CUTOFF + h) for group in groups])
        fitted_end = survival_by_class(shape, scales, CUTOFF + h)
        thresholds = [row["overhead_boundary"] for row in cutoff85_rows
                      if row["h"] == h and row["strength"] > 0]
        table4b.append({"h": h, "fitted": fitted_end.mean() / fitted_start.mean(),
                        "empirical": (at_end / ns).mean() / (at_cutoff / ns).mean(),
                        "min_overhead_pct": 100 * min(thresholds)})
        class_row = {"h": h}
        for z, code in enumerate(GROUP_CODES):
            class_row[f"group{code}_fitted"] = fitted_end[z] / fitted_start[z]
            class_row[f"group{code}_end"] = int(at_end[z])
            class_row[f"group{code}_cutoff"] = int(at_cutoff[z])
        table_s1.append(class_row)
    return table4b, table_s1


def physical_check(groups, rows):
    """Independently fit the lifetime scores and integrate in physical log time."""
    scaled = [group / physical.TIME_UNIT for group in groups]
    parameters, residual = physical.fit_balanced(scaled)
    matrices = {}
    maxima = dict.fromkeys(("xi0", "psi", "ARE", "G", "L_E", "L_T", "net_gain"), 0.0)
    for row in rows:
        scaled_cutoff = row["cutoff"] / physical.TIME_UNIT
        key = (row["strength"], row["gamma"], scaled_cutoff)
        if key not in matrices:
            matrices[key] = physical.information(parameters, *key[:2], 80, 0.15,
                                                  cutoff=scaled_cutoff)
        info, intercept, diagnostics = matrices[key]
        if max(diagnostics[name] for name in ("mass_error", "intercept_error", "mean_score_error")) > 2e-8:
            raise ArithmeticError(f"Physical integration failed at {key}")
        metrics = physical.risks(info, parameters, row["h"], cutoff=scaled_cutoff)
        metrics.update(xi0=intercept, net_gain=metrics["N"])
        for field in maxima:
            difference = abs(row[field] - metrics[field])
            if not np.isfinite(difference) or difference > 2e-8:
                raise ArithmeticError(f"Physical-coordinate difference for {field} at {key}: {difference}")
            maxima[field] = max(maxima[field], difference)
    return {
        "settings_compared": len(rows), "maximum_absolute_difference": maxima,
        "maximum_allowed_absolute_difference": 2e-8,
        "physical_shape": parameters[2],
        "physical_scales_kilocycles": [v * physical.TIME_UNIT for v in parameters[:2]],
        "maximum_absolute_lifetime_score": residual,
        "quadrature_order": 80, "maximum_log_time_panel_width": 0.15,
    }


def missing_among_survivors(shape, scales):
    point = yarn_point(shape, scales, CUTOFF, 25, 0.4, 3, return_matrices=True)
    # Rows are classes 0 and 1; columns are observed and missing label atoms.
    atoms = point["tail_log_probabilities"].reshape(2, 2)
    totals = logsumexp(atoms, axis=1)
    return {
        "gamma": 0.4, "strength": 3, "cutoff": CUTOFF,
        "qbar0": float(np.exp(atoms[0, 1] - totals[0])),
        "qbar1": float(np.exp(atoms[1, 1] - totals[1])),
        "class0_share_among_survivors": float(np.exp(totals[0] - logsumexp(totals))),
        "class0_share_among_labelled_survivors": float(np.exp(atoms[0, 0] - logsumexp(atoms[:, 0]))),
    }


def run(data, output, comparison_output=None):
    groups = read_groups(data)
    shape, scales = fit(groups)
    calibration = {
        "k": shape, "lambda0": scales[0], "lambda1": scales[1], "pi": 0.5, "C0": CUTOFF,
        "D": shape * math.log(scales[1] / scales[0]),
        "kappa": float(survival_by_class(shape, scales, CUTOFF).mean()),
        "Omega_by_h": {str(h): (1 + h / CUTOFF) ** shape for h in HORIZONS},
        "group_counts": {str(code): len(g) for code, g in zip(GROUP_CODES, groups)},
        "common_shape_test": shape_test(groups),
    }
    cutoff85_rows = [point_row(shape, scales, CUTOFF, h, gamma, strength)
                     for h, strength, gamma in product(HORIZONS, (0, *STRENGTHS), RATES)]
    cutoff100_rows = [point_row(shape, scales, 100, h, gamma, strength)
                      for h, strength, gamma in product(HORIZONS, STRENGTHS, RATES)]
    high_rate = [point_row(shape, scales, CUTOFF, h, 0.71, strength)
                 for h, strength in product(HORIZONS, STRENGTHS)]
    rows4b, rows_s1 = survival_tables(groups, shape, scales, cutoff85_rows)
    rows4a = [{key: row[key] for key in ("h", "strength", "gamma", "ARE", "budget_ARE")}
              for row in cutoff85_rows]
    rows_s2 = [{key: row[key] for key in ("gamma", "G", "L_E", "L_T", "net_gain")}
               for row in cutoff85_rows if row["h"] == 25 and row["strength"] == 3 and row["gamma"] in (0.4, 0.6)]
    weak = yarn_weak_strength(shape, scales)
    profile_rows = reference_crossings() + joint_crossings()
    physical_accuracy = physical_check(groups, cutoff85_rows + cutoff100_rows + high_rate)
    rate_crossing = brentq(lambda gamma: yarn_point(shape, scales, CUTOFF, 35, gamma, 3)["logARE"],
                           0.70, 0.71)
    positive = [r for r in cutoff85_rows if r["strength"] > 0]
    weak_ranges = {}
    for field in ("ARE_at_strength_0.05", "extra_loss_minus_gain", "crossing_strength"):
        values = [row[field] for row in weak]
        weak_ranges[field] = {"min": min(values), "max": max(values)}
    summary = {
        "cutoff85_positive_strength_count": len(positive),
        "cutoff85_positive_strength_ARE_range": [min(r["ARE"] for r in positive),
                                                 max(r["ARE"] for r in positive)],
        "cutoff85_common_overhead_pct": min(r["min_overhead_pct"] for r in rows4b),
        "conditional_survivor_missingness": missing_among_survivors(shape, scales),
        "gamma_crossing_at_cutoff85_h35_strength3": rate_crossing,
        "cutoff100_positive_strength_count": len(cutoff100_rows),
        "cutoff100_count_ARE_below_one": sum(r["ARE"] < 1 for r in cutoff100_rows),
        "cutoff100_count_budget_ARE_above_one": sum(r["budget_ARE"] > 1 for r in cutoff100_rows),
        "cutoff85_weak_strength_ranges": weak_ranges,
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "calibration.json", calibration)
    if comparison_output is not None:
        comparison_output.parent.mkdir(parents=True, exist_ok=True)
        write_json(comparison_output, physical_accuracy)
    write_json(output / "yarn_summary.json", summary)
    for filename, rows in [
        ("table3.csv", table3()), ("table4a.csv", rows4a), ("table4b.csv", rows4b),
        ("table_s1.csv", rows_s1), ("table_s2.csv", rows_s2),
        ("yarn_sensitivity.csv", high_rate + cutoff100_rows), ("yarn_weak_strength.csv", weak),
        ("profile_crossings.csv", profile_rows), ("horizon_reversal.csv", horizon_reversal()),
    ]:
        write_csv(output / filename, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/piccioto.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--comparison-output", type=Path, help="Optional JSON for the physical-time comparison.")
    args = parser.parse_args()
    run(args.data, args.output, args.comparison_output)


if __name__ == "__main__":
    main()
