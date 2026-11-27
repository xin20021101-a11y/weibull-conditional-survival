"""Group-balanced Weibull calibration for the two selected yarn lengths."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import chi2

from .model import evaluate


GROUP_CODES = (80, 30)
HORIZONS = (15, 25, 35)
RATES = (0.2, 0.4, 0.6)
STRENGTHS = (2, 3, 4)
CUTOFF = 85
LABEL_COST_SHARE = 0.20


def read_groups(path):
    """Read the SMRD piccioto CSV, retaining original order within each group."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["inches", "kilocycles"]:
            raise ValueError("Expected CSV columns inches,kilocycles")
        rows = [(int(r["inches"]), float(r["kilocycles"])) for r in reader]
    if len(rows) != 797 or len({group for group, _ in rows}) != 8:
        raise ValueError("Expected the 797 observations in eight specimen lengths")
    groups = tuple(np.array([t for group, t in rows if group == code]) for code in GROUP_CODES)
    if tuple(map(len, groups)) != (100, 99):
        raise ValueError("Expected 100 group-80 and 99 group-30 lifetimes")
    if any(not np.all(np.isfinite(g) & (g > 0)) for g in groups):
        raise ValueError("Selected lifetimes must be positive and finite")
    return groups


def fit(groups, weights=None):
    """Profile out the scales and solve the common-shape score equation.

    Equal group weights reproduce the calibration. Passing group-size weights
    yields the ordinary likelihood used for the supplementary shape test.
    """
    if weights is None:
        weights = np.full(len(groups), 1.0 / len(groups))
    logs = [np.log(group) for group in groups]

    def shape_score(shape):
        terms = []
        for t in logs:
            powers = np.exp(shape * t - logsumexp(shape * t))
            terms.append(t.mean() - t @ powers)
        return 1 / shape + np.dot(weights, terms)

    shape = brentq(shape_score, 0.05, 20.0, xtol=1e-13)
    scales = [float(np.exp((logsumexp(shape * t) - math.log(len(t))) / shape)) for t in logs]
    return float(shape), scales


def shape_test(groups):
    """Ordinary likelihood ratio for group-specific versus common shape."""
    counts = np.array([len(group) for group in groups])
    shape, scales = fit(groups, counts / counts.sum())
    differences = []
    for group, scale in zip(groups, scales):
        free_shape, (free_scale,) = fit([group])

        def log_likelihood(k, lam):
            x = np.log(group / lam)
            return np.sum(math.log(k / lam) + (k - 1) * x - np.exp(k * x))

        differences.append(log_likelihood(free_shape, free_scale) - log_likelihood(shape, scale))
    statistic = float(2 * sum(differences))
    return {"likelihood_ratio": statistic, "degrees_of_freedom": 1,
            "p_value": float(chi2.sf(statistic, 1))}


def survival_by_class(k, scales, time):
    """Weibull survival probabilities at a time in kilocycles."""
    return np.exp(-np.power(time / np.asarray(scales), k))


def yarn_point(k, scales, cutoff, horizon, gamma, strength, **kwargs):
    """Evaluate the canonical model at a fitted lifetime law and physical horizon.

    Use cutoff and horizon in the same units as scales. The fitted population
    has pi=0.5. All four lifetime coordinates remain free in the information.
    For the fitted law read k, scales, cutoff and horizon from the arguments:
    the returned dictionary models the equivalent canonical setting C0=h=1.
    """
    separation = k * math.log(scales[1] / scales[0])
    kappa = float(survival_by_class(k, scales, cutoff).mean())
    omega = (1 + horizon / cutoff) ** k
    return evaluate(0.5, separation, kappa, omega, gamma, strength, **kwargs)
