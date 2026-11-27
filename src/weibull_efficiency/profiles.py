"""Numerical crossings along one-coordinate population efficiency profiles."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .calibration import CUTOFF, HORIZONS, RATES, yarn_point
from .model import evaluate


# Effective coordinates are pi, D, kappa, Omega, gamma (rho), and -xi_1 (alpha).
REFERENCE = {
    "P": dict(pi=0.20, D=1.0, kappa=0.11, Omega=1.5, rho=0.20, alpha=0.5),
    "R": dict(pi=0.45, D=1.025, kappa=0.24, Omega=2.2, rho=0.5, alpha=1.81),
}
PROFILE_RANGES = {
    "pi": (0.2, 0.8),
    "D": (0.6, 1.8),
    "kappa": (0.05, 0.85),
    "Omega": (1.5, 3.0),
    "rho": (0.2, 0.75),
    "alpha": (0.0, 3.0),
}
PAPER_NAMES = {"rho": "gamma", "alpha": "strength"}


def crossings(function, grid):
    """Locate zeros bracketed by adjacent grid points. Return local directions."""
    values = [function(x) for x in grid]
    found = []
    for left, right, a, b in zip(grid, grid[1:], values, values[1:]):
        if a == 0:
            found.append((left, right, left, "up" if b > 0 else "down"))
        elif a * b < 0:
            root = brentq(function, left, right, xtol=5e-13)
            found.append((left, right, root, "up" if a < 0 else "down"))
    if values[-1] == 0:
        found.append((grid[-2], grid[-1], grid[-1], "up" if values[-2] < 0 else "down"))
    return found


def reference_crossings():
    """Recompute sign-changing intervals on the displayed one-coordinate ranges."""
    rows = []
    for setting, base in REFERENCE.items():
        for name, bounds in PROFILE_RANGES.items():
            def log_are(value):
                return evaluate(**(base | {name: value}))["logARE"]

            for left, right, root, direction in crossings(log_are, np.linspace(*bounds, 101)):
                rows.append({"profile": setting, "coordinate": PAPER_NAMES.get(name, name),
                             "gamma_fixed": "" if name == "rho" else base["rho"],
                             "Omega_fixed": "" if name == "Omega" else base["Omega"],
                             "left": left, "right": right, "crossing": root, "direction": direction})
    return rows


def joint_crossings():
    """Follow the two kappa crossings at the three reported rates and horizons."""
    rows = []
    for gamma in (0.4, 0.5, 0.6):
        for omega in (2.05, 2.2, 2.35):
            def log_are(kappa):
                params = REFERENCE["R"] | {"rho": gamma, "Omega": omega, "kappa": kappa}
                return evaluate(**params)["logARE"]

            for left, right, root, direction in crossings(log_are, np.linspace(0.105, 0.42, 32)):
                rows.append({"profile": "joint", "coordinate": "kappa", "gamma_fixed": gamma,
                             "Omega_fixed": omega, "left": left, "right": right,
                             "crossing": root, "direction": direction})
    return rows


def yarn_weak_strength(shape, scales):
    """Search all nine horizon/rate combinations on the weak-strength grid."""
    strengths = np.unique(np.r_[0, 1e-5, 1e-4, 1e-3, 0.0025, np.arange(1, 161) * 0.005])
    rows = []
    for gamma in RATES:
        for horizon in HORIZONS:
            def point(a):
                return yarn_point(shape, scales, CUTOFF, horizon, gamma, a)

            mcar, weak = point(0), point(0.05)
            delta_gain = weak["mathcal_G"] - mcar["mathcal_G"]
            delta_tail_loss = weak["mathcal_L_T"] - mcar["mathcal_L_T"]
            roots = crossings(lambda a: point(a)["logARE"], strengths)
            for left, right, root, direction in roots:
                rows.append({
                    "h": horizon, "gamma": gamma, "ARE_MCAR": mcar["ARE"],
                    "ARE_at_strength_0.05": weak["ARE"],
                    "change_in_mechanism_gain": delta_gain,
                    "change_in_survivor_label_loss": delta_tail_loss,
                    "extra_loss_minus_gain": delta_tail_loss - delta_gain,
                    "left": left, "right": right, "crossing_strength": root,
                    "direction": direction, "crossings_on_grid": len(roots),
                })
    return rows
