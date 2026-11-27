"""Independent information calculation on physical log time for the yarn model.

Scales and cutoff are expressed in units of 100 kilocycles; horizon is in
kilocycles. Parameters are (lambda0/100, lambda1/100, k). The four lifetime
score coordinates are logit(pi), log(lambda0), log(lambda1), and log(k).
The two additional mechanism scores are for xi_0 and xi_1. All time
derivatives are evaluated with the observed lifetime held fixed.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq, root
from scipy.special import expit, logsumexp, roots_legendre


TIME_UNIT = 100.0
CUTOFF = 85.0 / TIME_UNIT
PI = 0.5


def fit_balanced(samples):
    """Joint root of the two scale and common-shape score equations."""
    log_samples = [np.log(s) for s in samples]

    def score(theta):
        k = np.exp(theta[2])
        log_hazards = [k * (lt - lam) for lt, lam in zip(log_samples, theta[:2])]
        hazards = [np.exp(lh) for lh in log_hazards]
        scale_scores = [.5 * k * (haz.mean() - 1.) for haz in hazards]
        shape_score = sum(.5 * np.mean(1. + (1. - haz) * lh)
                          for lh, haz in zip(log_hazards, hazards))
        return np.array(scale_scores + [shape_score])

    start = [math.log(np.mean(s)) for s in samples] + [math.log(1.5)]
    result = root(score, start, tol=1e-12)
    residual = float(np.linalg.norm(score(result.x), np.inf))
    if residual > 1e-11 or not np.isfinite(result.x).all():
        raise ArithmeticError(f"Physical lifetime fit did not satisfy score equations: {result}")
    l0, l1, k = np.exp(result.x)
    if not (0 < l0 < l1 and k > 0):
        raise ArithmeticError("Unordered or nonpositive group scales or shape")
    return (float(l0), float(l1), float(k)), residual


@lru_cache(maxsize=4)
def legendre_rule(order):
    return roots_legendre(order)


def log_time_rule(lower, upper, order, step):
    splits = np.linspace(lower, upper, 1 + math.ceil((upper - lower) / step))
    mid, half = (splits[1:] + splits[:-1]) / 2., np.diff(splits) / 2.
    nodes, weights = legendre_rule(order)
    return (mid[:, None] + half[:, None] * nodes).ravel(), (half[:, None] * weights).ravel()


def physical_features(log_t, pars):
    l0, l1, k = pars
    lh = k * (log_t[:, None] - np.log([l0, l1]))
    hazards = np.exp(lh)
    densities = np.array([1. - PI, PI]) * k * hazards * np.exp(-hazards)
    scores = np.zeros((len(log_t), 2, 6))
    scores[:, :, 0] = [-PI, 1. - PI]
    scores[:, 0, 1] = k * (hazards[:, 0] - 1.)
    scores[:, 1, 2] = k * (hazards[:, 1] - 1.)
    scores[:, :, 3] = 1. + (1. - hazards) * lh
    log_odds = (math.log(PI / (1. - PI)) - k * math.log(l1 / l0)
                + hazards[:, 0] - hazards[:, 1])
    return densities, scores, log_odds


def survival(time, pars):
    l0, l1, k = pars
    lh = k * (math.log(time) - np.log([l0, l1]))
    haz = np.exp(lh)
    log_joint = np.log([1. - PI, PI]) - haz
    log_survival = float(logsumexp(log_joint))
    share = np.exp(log_joint - log_survival)
    score = np.array([[-PI, k*haz[0], 0., -haz[0]*lh[0]],
                      [1.-PI, 0., k*haz[1], -haz[1]*lh[1]]])
    return log_survival, share @ score


def target(pars, horizon, cutoff=CUTOFF):
    log0, s0 = survival(cutoff, pars)
    log1, s1 = survival(cutoff + horizon / TIME_UNIT, pars)
    return math.exp(log1 - log0), s1 - s0


def information(pars, alpha, rho, order, step, cutoff=CUTOFF):
    """Integrate Fisher information for CC, A, B and J at a fixed cutoff."""
    l0, l1, k = pars
    lo = np.log(l0) - 55./k
    hi = np.log(l1) + np.log(180.)/k
    pieces = [(lo, math.log(cutoff)), (math.log(cutoff), hi)]
    partitions = []
    for left, right in pieces:
        log_t, weights = log_time_rule(left, right, order, step)
        density, scores, odds = physical_features(log_t, pars)
        partitions.append((weights, density, scores, odds))
    mass = np.concatenate([w * dens.sum(axis=1) for w, dens, _, _ in partitions])
    discriminant = np.concatenate([odds for _, _, _, odds in partitions])

    def rate(b):
        return float(mass @ expit(b-alpha*discriminant**2))

    beta = brentq(lambda b: rate(b)-rho, -200., 250., xtol=2.e-14)
    dimensions = {"CC":4, "A":6, "B":6, "J":6}
    gram = {name:np.zeros((size,size)) for name,size in dimensions.items()}
    mean_score = np.zeros(6)
    minimum_atom = 1.
    for tail, (w, dens, scores, odds) in enumerate(partitions):
        q = expit(beta - alpha*odds**2)
        available = expit(alpha*odds**2 - beta)
        dq = (-2.*alpha*odds)[:, None] * (scores[:,1]-scores[:,0])
        dq[:,4] = 1.
        dq[:,5] = odds**2
        mass_z = w[:,None]*dens
        unlabelled_tail_prob = 0.
        unlabelled_tail_gradient = np.zeros(6)
        for z in range(2):
            sc = scores[:,z]
            wz = mass_z[:,z]
            if tail:
                deriv = wz @ sc[:,:4]
                gram["CC"] += np.outer(deriv, deriv) / wz.sum()
            else:
                gram["CC"] += sc[:,:4].T @ (wz[:,None]*sc[:,:4])
            for m, prob in ((0, available), (1, q)):
                wm = wz*prob
                s = sc + (m-q)[:,None]*dq
                deriv = wm @ s
                mean_score += deriv
                if tail:
                    p = float(wm.sum())
                    if p <= 0:
                        raise ArithmeticError("Zero observed tail atom")
                    minimum_atom = min(minimum_atom,p)
                    channel = np.outer(deriv,deriv)/p
                    gram["B"] += channel
                    if m:
                        unlabelled_tail_prob += p
                        unlabelled_tail_gradient += deriv
                    else:
                        gram["J"] += channel
                else:
                    channel = s.T @ (wm[:,None]*s)
                    if m==0:
                        gram["J"] += channel
                        gram["B"] += channel
                gram["A"] += channel
        if tail:
            gram["J"] += np.outer(unlabelled_tail_gradient, unlabelled_tail_gradient)/unlabelled_tail_prob
        else:
            post = expit(odds)[:,None]
            s = (1.-post)*scores[:,0] + post*scores[:,1] + available[:,None]*dq
            pooled = s.T @ ((mass_z.sum(axis=1)*q)[:,None]*s)
            gram["J"] += pooled
            gram["B"] += pooled
    diagnostics = {"mass_error":abs(float(mass.sum())-1.),
                   "intercept_error":abs(rate(beta)-rho),
                   "mean_score_error":float(np.linalg.norm(mean_score, np.inf)),
                   "minimum_tail_atom":minimum_atom}
    return gram, beta, diagnostics


def risks(gram, pars, horizon, cutoff=CUTOFF):
    psi, target_gradient = target(pars, horizon, cutoff)
    log_risks = {}
    max_cond = 0.
    for name, info in gram.items():
        g = target_gradient if name=="CC" else np.r_[target_gradient,[0.,0.]]
        scales = np.sqrt(np.diag(info))
        if not np.all(scales > 0):
            raise ArithmeticError(f"Zero information diagonal {name}")
        corr = info/scales[:,None]/scales[None,:]
        factor = np.linalg.cholesky((corr+corr.T)/2.)
        u = solve_triangular(factor,g/scales,lower=True)
        log_risks[name] = float(u @ u)
        max_cond = max(max_cond,float(np.linalg.cond(corr)))
    C,A,B,J = (log_risks[key] for key in ("CC","A","B","J"))
    return {"psi":psi, "v_CC":psi**2*C, "v_A":psi**2*A, "v_B":psi**2*B, "v_J":psi**2*J,
            "ARE":C/J, "G":(C-A)/C, "L_E":(B-A)/C, "L_T":(J-B)/C, "N":(C-J)/C,
            "max_condition":max_cond}
