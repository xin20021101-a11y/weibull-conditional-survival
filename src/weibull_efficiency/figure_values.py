"""Evaluate the numerical coordinates of the five figures."""

import csv
import gzip
from itertools import product

import numpy as np
from scipy.optimize import brentq

from .calibration import fit, read_groups, yarn_point
from .model import evaluate
from .profiles import REFERENCE


DOMAINS = {
    "pi": (0.2, 0.8),
    "D": (0.6, 1.8),
    "kappa": (0.05, 0.85),
    "Omega": (1.5, 3.0),
    "rho": (0.2, 0.75),
    "alpha": (0.0, 3.0),
}
COMPONENTS = ("mathcal_G", "mathcal_L_E", "mathcal_L_T", "N")
CHANGES = dict(zip(("delta_G", "minus_delta_LE", "minus_delta_LT", "delta_N"), COMPONENTS))
SETTINGS = ("P", "R")


def population(setting, **overrides):
    return evaluate(**(REFERENCE[setting] | overrides), n=48, step=0.25)


def mechanism():
    def gain(strength):
        return population("P", alpha=strength)["logARE"]

    root = brentq(gain, 0, 0.5, xtol=4e-14)
    strengths = np.union1d(np.linspace(0, 0.5, 101), [root])
    rows = [population("P", alpha=value) for value in strengths]
    return {
        "alpha": strengths.tolist(),
        "root": root,
        **{key: [row[key] for row in rows] for key in ("ARE", *COMPONENTS)},
    }


def efficiency_profiles(coordinates):
    result = {"reference_logARE": {s: population(s)["logARE"] for s in SETTINGS}}
    for coordinate in coordinates:
        result[coordinate] = {}
        grid = np.linspace(*DOMAINS[coordinate], 101)
        for setting in SETTINGS:
            def gain(x):
                return population(setting, **{coordinate: x})["logARE"]

            values = np.array([gain(x) for x in grid])
            brackets = np.flatnonzero(values[:-1] * values[1:] < 0)
            roots = [brentq(gain, grid[i], grid[i + 1], xtol=4e-14) for i in brackets]
            roots = sorted(roots + grid[values == 0].tolist())
            if coordinate == "pi":
                result.setdefault("pi_crossings", {})[setting] = roots
            # Include the background and each detected crossing in the drawn line.
            points = dict(zip(grid.tolist(), values.tolist()))
            for x in [REFERENCE[setting][coordinate], *roots]:
                if x not in points:
                    points[x] = gain(x)
            result[coordinate][setting] = sorted(points.items())
    return result


def joint_kappa_grid():
    return np.union1d(np.linspace(0.14198904858394903, 0.375020930175577, 81),
                      [REFERENCE["R"]["kappa"]])


def joint_boundaries():
    rates = np.linspace(0.4, 0.6, 81)
    kappas = joint_kappa_grid()
    mesh = {"rate": rates.tolist(), "kappa": kappas.tolist(), "value": []}
    curves = {
        str(omega): {"rate": rates.tolist(), "lower": [], "upper": []}
        for omega in (2.05, 2.2, 2.35)
    }
    for rate in rates:
        mesh["value"].append([population("R", rho=rate, kappa=k)["logARE"] for k in kappas])
        for omega, curve in curves.items():
            def gain(kappa):
                return population("R", rho=rate, kappa=kappa, Omega=float(omega))["logARE"]

            for branch, interval in (("lower", (0.105, 0.211)), ("upper", (0.245, 0.42))):
                curve[branch].append(brentq(gain, *interval, xtol=4e-14))

    changes = {}
    for coordinate, endpoints in (("rho", (0.4, 0.6)), ("Omega", (2.05, 2.35))):
        panel = {"kappa": kappas.tolist(), **{key: [] for key in CHANGES}}
        for kappa in kappas:
            lo, hi = (population("R", kappa=kappa, **{coordinate: x}) for x in endpoints)
            for key, component in CHANGES.items():
                sign = -1 if key.startswith("minus_") else 1
                panel[key].append(sign * (hi[component] - lo[component]))
        changes[coordinate] = panel
    return {"mesh": mesh, "curves": curves, "changes": changes}


def resample_thresholds(path):
    """Minimum ARE - 1 + 0.20 gamma over the 27 design settings in each draw."""
    expected = set(product((15, 25, 35), (2, 3, 4), (0.2, 0.4, 0.6)))
    open_table = gzip.open if path.suffix == ".gz" else open
    by_draw = {}
    with open_table(path, "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            draw = int(row["draw"])
            gamma = float(row["gamma"])
            setting = (float(row["h"]), float(row["strength"]), gamma)
            thresholds = by_draw.setdefault(draw, {})
            if float(row["cutoff"]) != 85 or setting not in expected or setting in thresholds:
                raise ValueError(f"Unexpected or duplicate bootstrap setting at draw {draw}: {setting}")
            thresholds[setting] = float(row["ARE"]) - 1 + 0.20 * gamma
    if len(by_draw) != 1000 or any(values.keys() != expected for values in by_draw.values()):
        raise ValueError("Figure S2 requires 1,000 complete draws with 27 settings each.")
    return sorted(min(values.values()) for values in by_draw.values())


def yarn_calibration(data_path, bootstrap_grid):
    groups = read_groups(data_path)
    shape, scales = fit(groups)
    cutoff = 85
    horizons = (15, 25, 35)
    times = np.linspace(cutoff, cutoff + max(horizons), 351)
    marks = cutoff + np.array(horizons)
    observations = np.concatenate(groups)
    events = np.unique(np.r_[cutoff, observations[(observations > cutoff) &
                                                  (observations < times[-1])], times[-1]])

    def fitted(ts):
        return np.exp(-(ts[:, None] / np.asarray(scales)) ** shape).mean(axis=1)

    def empirical(ts):
        return np.mean([(group > ts[:, None]).mean(axis=1) for group in groups], axis=0)

    def conditional(function, ts):
        return (function(ts) / function(np.array([cutoff]))[0]).tolist()

    thresholds = [
        yarn_point(shape, scales, cutoff, h, gamma, strength, n=48, step=0.25)["ARE"]
        - 1 + 0.20 * gamma
        for h, gamma, strength in product(horizons, (0.2, 0.4, 0.6), (2, 3, 4))
    ]
    return {
        "time": times.tolist(), "survival": conditional(fitted, times),
        "event": events.tolist(), "empirical": conditional(empirical, events),
        "mark_t": marks.tolist(), "mark_model": conditional(fitted, marks),
        "mark_empirical": conditional(empirical, marks),
        "threshold": min(thresholds), "resample_thresholds": resample_thresholds(bootstrap_grid),
    }
