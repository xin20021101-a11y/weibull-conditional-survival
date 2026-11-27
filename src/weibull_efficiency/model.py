"""Population information for four observation schemes in a Weibull mixture.

The lifetime scores correspond to mixing proportion, two scales and common
shape. A, B and J estimate both missingness coefficients, including at zero
true slope. The effective coordinates fix the transformation to a canonical
time scale at the evaluation point. Changing Omega changes the target
gradient while leaving the Fisher information from records observed through the cutoff fixed.

Positive weighted-score rows are assembled separately for each scheme.
QR factorizations give the delta-method variances on the log survival-ratio
scale. Censored observations contribute probability-weighted conditional
scores integrated beyond the cutoff.
"""
from __future__ import annotations

from functools import lru_cache
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import expit, logsumexp
from scipy.linalg import solve_triangular

LOWER_LOG_TIME = -55.0
UPPER_COMPONENT_HAZARD = 150.0
EXPERIMENTS = ("CC", "A", "B", "J")


@lru_cache(maxsize=16)
def _rule(n):
    return leggauss(n)


def _nodes(lo, hi, n, step, extras=()):
    if not lo < hi:
        raise ValueError("invalid quadrature interval")
    # The remote lower tail is smooth in log-time; retain the stated fine
    # step throughout the informative part, with exact mechanism breakpoints.
    cut = min(hi, -8.0)
    ed = [lo, hi]
    if lo < cut:
        ed.extend(np.linspace(lo, cut, max(1, math.ceil((cut-lo)/.75))+1))
    start = max(lo, -8.0)
    if start < hi:
        ed.extend(np.linspace(start, hi, max(1, math.ceil((hi-start)/step))+1))
    ed.extend(v for v in extras if lo < v < hi)
    ed = np.unique(np.asarray(ed, dtype=float))
    x, w = _rule(n)
    half = np.diff(ed)/2
    mid = (ed[1:]+ed[:-1])/2
    return (mid[:, None]+half[:, None]*x).ravel(), (half[:, None]*w).ravel()


def _raw(x, pi, D):
    """Class-specific log masses and scores at x = log((time/lambda0)**k)."""
    t = np.exp(x)
    u = t*np.exp(-D)
    logmass = np.stack((np.log1p(-pi)+x-t, np.log(pi)+x-D-u))
    scores = np.zeros((2, x.size, 6))
    scores[0, :, 0], scores[1, :, 0] = -pi, 1-pi
    scores[0, :, 1], scores[1, :, 2] = t-1, u-1
    scores[0, :, 3] = 1+(1-t)*x
    scores[1, :, 3] = 1+(1-u)*(x-D)
    d = math.log(pi/(1-pi))-D+t*(-np.expm1(-D))
    return logmass, scores, d


def _mechanism_breaks(pi, D, alpha, xi0):
    out = [0.0, D]
    intercept = math.log(pi/(1-pi))-D
    slope = -np.expm1(-D)
    if intercept < 0:
        out.append(math.log(-intercept/slope))
    if alpha != 0:
        for level in (-36., -18., -8., -3., 0., 3., 8., 18., 36.):
            square = (xi0-level)/alpha
            if square < 0:
                continue
            root = math.sqrt(square)
            for val in (-root, root):
                t = (val-intercept)/slope
                if t > 0:
                    out.append(math.log(t))
    return out


def _log_survival(c, pi, D):
    return float(np.logaddexp(np.log1p(-pi)-c,
                             np.log(pi)-np.exp(-D)*c))


@lru_cache(maxsize=8192)
def _cutoff(pi, D, kappa):
    logk = math.log(kappa)
    # The slow-component survival gives an explicit finite upper bracket.
    hi = math.log((-logk+1)*math.exp(D))
    lo = min(-40., math.log1p(-kappa)-4.)
    y = brentq(lambda y: _log_survival(math.exp(y), pi, D)-logk,
               lo, hi, xtol=4e-14, rtol=9e-16)
    return float(y), abs(math.exp(_log_survival(math.exp(y), pi, D))-kappa)


@lru_cache(maxsize=8192)
def _calibrate(pi, D, alpha, rho, n, step):
    hi_x = D+math.log(UPPER_COMPONENT_HAZARD)
    cal_n, cal_step = max(48, n), min(.2, step)
    def grid(extra):
        x, w = _nodes(LOWER_LOG_TIME, hi_x, cal_n, cal_step, extra)
        lm, _, d = _raw(x, pi, D)
        return w*np.exp(np.logaddexp(lm[0], lm[1])), d
    weights, d = grid(())
    mass_error = abs(float(weights.sum())-1.)
    if alpha == 0:
        xi0 = math.log(rho/(1-rho))
        return xi0, float(weights@expit(xi0-alpha*d*d)-rho), mass_error, 0., cal_n, cal_step
    def solve(weights, d, anchor=None):
        fun = lambda b: float(weights@expit(b-alpha*d*d)-rho)
        low, high = -40., 40.
        if anchor is not None:
            low, high = min(low, anchor-4), max(high, anchor+4)
        for _ in range(64):
            if fun(low) <= 0:
                break
            low = 2*low-1
        else:
            raise ArithmeticError("could not bracket missing-rate intercept below")
        for _ in range(64):
            if fun(high) >= 0:
                break
            high = 2*high+1
        else:
            raise ArithmeticError("could not bracket missing-rate intercept above")
        value = brentq(fun, low, high, xtol=4e-14, rtol=9e-16)
        return float(value), float(fun(value))
    initial, _ = solve(weights, d)
    weights, d = grid(_mechanism_breaks(pi, D, alpha, initial))
    xi0, residual = solve(weights, d, initial)
    return xi0, residual, abs(float(weights.sum())-1), abs(xi0-initial), cal_n, cal_step


def _factor(rows, dim):
    mat = np.vstack(rows)
    if mat.shape[1] != dim or not np.all(np.isfinite(mat)):
        raise ArithmeticError("nonfinite or incorrectly sized score rows")
    scale = np.linalg.norm(mat, axis=0)
    if np.any(scale <= 0):
        raise ArithmeticError("zero information score column")
    R = np.linalg.qr(mat/scale, mode="r")[:dim]
    return R*scale[None, :]


def _atom(logweights, scores):
    logp = float(logsumexp(logweights))
    if not np.isfinite(logp):
        raise ArithmeticError("nonfinite tail log probability")
    mean = np.exp(logweights-logp)@scores
    row = math.exp(.5*logp)*mean
    return logp, mean, row


def _relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(a), np.linalg.norm(b), 1e-300))


@lru_cache(maxsize=2048)
def _record_information(pi, D, kappa, rho, alpha, n, step):
    y, cutoff_error = _cutoff(pi, D, kappa)
    c = math.exp(y)
    xi0, cal_res, cal_mass, cal_shift, cal_n, cal_step = _calibrate(pi, D, alpha, rho, n, step)
    breaks = _mechanism_breaks(pi, D, alpha, xi0)
    hi = max(D+math.log(UPPER_COMPONENT_HAZARD), y+.5)
    event_C, event_A, event_J = [], [], []
    tail_C, tail_A, tail_J = [], [], []
    tail_marks, missing_marks = [], []
    E = np.zeros((6, 6))
    K = np.zeros((6, 6))
    total_mass = 0.
    missing_mass = 0.
    mean_score = np.zeros(6)
    nodes_count = 0
    for is_tail, (lo, upper) in enumerate(((LOWER_LOG_TIME, y), (y, hi))):
        x, w = _nodes(lo, upper, n, step, breaks)
        nodes_count += x.size
        lw = np.log(w)
        lm, score, d = _raw(x, pi, D)
        eta = xi0-alpha*d*d
        lq, lr = -np.logaddexp(0., -eta), -np.logaddexp(0., eta)
        q, r = np.exp(lq), np.exp(lr)
        U = (-2*alpha*d)[:, None]*(score[1]-score[0])
        U[:, 4], U[:, 5] = 1., d*d
        logmix = np.logaddexp(lm[0], lm[1])
        # Before cutoff, the exact failure time and its recorded marks contribute.
        if not is_tail:
            kp = np.exp(.5*(lw+logmix+lq+lr))[:, None]*U
            K += kp.T@kp
            lp = -np.logaddexp(0., -d)-np.logaddexp(0., d)
            ep = np.exp(.5*(lw+logmix+lq+lp))[:, None]*(score[1]-score[0])
            E += ep.T@ep
        for z in (0, 1):
            base = lw+lm[z]
            known_s = score[z]-q[:, None]*U
            missing_s = score[z]+r[:, None]*U
            lp_known, lp_missing = base+lr, base+lq
            p_known, p_missing = np.exp(lp_known), np.exp(lp_missing)
            total_mass += float(p_known.sum()+p_missing.sum())
            missing_mass += float(p_missing.sum())
            mean_score += p_known@known_s+p_missing@missing_s
            if not is_tail:
                event_C.append(np.exp(.5*base)[:, None]*score[z, :, :4])
                label_row = np.exp(.5*lp_known)[:, None]*known_s
                miss_row = np.exp(.5*lp_missing)[:, None]*missing_s
                event_A.extend((label_row, miss_row))
                event_J.append(label_row)
            else:
                known = _atom(lp_known, known_s)
                missing = _atom(lp_missing, missing_s)
                tail_marks.extend((known, missing))
                missing_marks.append(missing)
                tail_A.extend((known[2], missing[2]))
                tail_J.append(known[2])
                hz = c*math.exp(-z*D)
                logpz = (math.log(pi) if z else math.log1p(-pi))-hz
                sc = np.array([z-pi, c if z == 0 else 0., hz if z else 0., -hz*(y-z*D)])
                tail_C.append(math.exp(.5*logpz)*sc)
                loglambda = known[0]+missing[0]-np.logaddexp(known[0], missing[0])
                contrast = missing[1]-known[1]
                scaled = math.exp(.5*loglambda)*contrast
                K += np.outer(scaled, scaled)
        if not is_tail:
            ms = score[0]+expit(d)[:, None]*(score[1]-score[0])+r[:, None]*U
            event_J.append(np.exp(.5*(lw+logmix+lq))[:, None]*ms)
    # A and B retain survivor labels; J pools the two missing-label tail atoms.
    logmp = float(np.logaddexp(missing_marks[0][0], missing_marks[1][0]))
    missing_mean = sum(math.exp(v[0]-logmp)*v[1] for v in missing_marks)
    tail_J.append(math.exp(.5*logmp)*missing_mean)
    RC0 = _factor(event_C, 4)
    RA0 = _factor(event_A, 6)
    RJ0 = _factor(event_J, 6)
    factors = {"CC": _factor([RC0, *tail_C], 4),
               "A": _factor([RA0, *tail_A], 6),
               "B": _factor([RJ0, *tail_A], 6),
               "J": _factor([RJ0, *tail_J], 6)}
    matrices = {e: R.T@R for e, R in factors.items()}
    C6 = np.zeros((6, 6))
    C6[:4, :4] = matrices["CC"]
    loglambda = missing_marks[0][0]+missing_marks[1][0]-logmp
    tail_delta = missing_marks[1][1]-missing_marks[0][1]
    tail_scaled_delta = math.exp(.5*loglambda)*tail_delta
    Dtail = np.outer(tail_scaled_delta, tail_scaled_delta)
    diagnostics = {
        "cutoff_residual": cutoff_error,
        "calibration_residual": cal_res,
        "calibration_mass_error": cal_mass,
        "calibration_partition_shift": cal_shift,
        "missing_rate_error": abs(missing_mass-rho),
        "mass_error": abs(total_mass-1),
        "mean_score_error": float(np.max(np.abs(mean_score))),
        "augmented_identity_relative_error": _relative(matrices["A"], C6+K),
        "event_identity_relative_error": _relative(matrices["B"], matrices["A"]-E),
        "tail_identity_relative_error": _relative(matrices["J"], matrices["B"]-Dtail),
        "min_tail_log_probability": min(v[0] for v in tail_marks),
        "underflowed_tail_probabilities": sum(v[0] < math.log(np.nextafter(0., 1.)) for v in tail_marks),
        "quadrature_nodes": int(nodes_count),
        "calibration_n": cal_n, "calibration_step": cal_step,
    }
    return {"y": y, "c": c, "xi0": xi0, "factors": factors,
            "matrices": matrices, "mechanism_information": K,
            "event_information_loss": E, "tail_scaled_delta": tail_scaled_delta,
            "diagnostics": diagnostics,
            "tail_log_probabilities": np.array([v[0] for v in tail_marks]),
            "tail_conditional_scores": np.array([v[1] for v in tail_marks])}


def _target_gradient(c, pi, D):
    a = math.exp(-D)
    v = expit(math.log(pi/(1-pi))+c*(1-a))
    y = math.log(c)
    return np.array([v-pi, (1-v)*c, v*a*c,
                     -(1-v)*c*y-v*a*c*(y-D)])


def _qr_variance(R, g):
    scale = np.linalg.norm(R, axis=0)
    Q = R/scale[None, :]
    singular = np.linalg.svd(Q, compute_uv=False)
    if singular[-1] <= 0:
        raise ArithmeticError("singular score information")
    gg = g/scale
    z = solve_triangular(Q.T, gg, lower=True, check_finite=False)
    variance = float(z@z)
    if not np.isfinite(variance) or variance <= 0:
        raise ArithmeticError("invalid positive target variance")
    inverse_g = solve_triangular(Q, z, lower=False, check_finite=False)/scale
    diag = {"condition_scaled": float((singular[0]/singular[-1])**2),
            "min_scaled_eigenvalue": float(singular[-1]**2),
            "solve_residual": float(np.linalg.norm(Q.T@z-gg, np.inf)/(1+np.linalg.norm(gg, np.inf)))}
    return variance, inverse_g, diag


def evaluate(pi, D, kappa, Omega, rho, alpha, n=48, step=.25, return_matrices=False):
    """Compute equal-sample ARE and its decomposition at one population setting.

    rho is the initial missing-label rate gamma and alpha is strength -xi_1.
    Parameters are effective truth coordinates. Fitted mechanism parameters
    remain free.  return_matrices additionally returns independent copies of
    canonical information matrices, QR score factors, target gradients, tail
    log probabilities/conditional scores and the independently formed loss
    and mechanism matrices.  Default output is JSON-serialisable.
    """
    pi, D, kappa, Omega, rho, alpha, step = map(float, (pi, D, kappa, Omega, rho, alpha, step))
    if not all(np.isfinite(v) for v in (pi, D, kappa, Omega, rho, alpha, step)):
        raise ValueError("all effective coordinates and quadrature settings must be finite")
    if not (0 < pi < 1 and D > 0 and 0 < kappa < 1 and Omega > 1 and 0 < rho < 1):
        raise ValueError("require 0<pi,kappa,rho<1, D>0, Omega>1")
    if isinstance(n, bool) or int(n) != n or n < 8 or step <= 0:
        raise ValueError("require integer n>=8 and positive step")
    n = int(n)
    pack = _record_information(pi, D, kappa, rho, alpha, n, step)
    c = pack["c"]
    g = _target_gradient(c*Omega, pi, D)-_target_gradient(c, pi, D)
    g6 = np.r_[g, 0., 0.]
    gradients = {e: g if e == "CC" else g6 for e in EXPERIMENTS}
    variances, inverse_g, solver = {}, {}, {}
    for e in EXPERIMENTS:
        variances[e], inverse_g[e], solver[e] = _qr_variance(pack["factors"][e], gradients[e])
    vc, va, vb, vj = (variances[e] for e in EXPERIMENTS)
    G, LE, LT = (vc-va)/vc, (vb-va)/vc, (vj-vb)/vc
    logARE = math.log(vc)-math.log(vj)
    ARE = vc/vj
    N = (vc-vj)/vc
    logpsi = _log_survival(c*Omega, pi, D)-_log_survival(c, pi, D)
    psi = math.exp(logpsi)
    k = math.log(Omega)/math.log(2.)
    loglambda0, loglambda1 = -pack["y"]/k, (D-pack["y"])/k
    # The rank-one formula gives a second expression for V_J - V_B.
    delta = pack["tail_scaled_delta"]
    scale = np.linalg.norm(pack["factors"]["B"], axis=0)
    RB = pack["factors"]["B"]/scale[None, :]
    zdelta = solve_triangular(RB.T, delta/scale, lower=True, check_finite=False)
    leverage = float(zdelta@zdelta)
    denom = 1-leverage
    tail_rank1 = float((delta@inverse_g["B"])**2/denom) if denom > 0 else None
    out = {"pi": pi, "D": D,
           "kappa": kappa, "Omega": Omega, "rho": rho, "alpha": alpha,
           "C0": 1., "h": 1., "c": c, "y": pack["y"], "xi0": pack["xi0"],
           "k": k, "lambda0": math.exp(loglambda0), "lambda1": math.exp(loglambda1),
           "loglambda0": loglambda0, "loglambda1": loglambda1,
           "psi": psi, "logpsi": logpsi,
           "ARE": ARE, "logARE": logARE, "H_log": vc-vj,
           "mathcal_G": G, "mathcal_L_E": LE, "mathcal_L_T": LT, "N": N,
           "decomposition_residual": abs(N-(G-LE-LT)),
           "N_ARE_residual": abs(N-(1-1/ARE)),
           "tail_rank1_log_risk": tail_rank1,
           "tail_rank1_denominator": denom,
           "tail_rank1_discrepancy_normalized": None if tail_rank1 is None else abs((vj-vb)-tail_rank1)/vc,
           "positive_information_check": all(v["min_scaled_eigenvalue"] > 0 for v in solver.values()),
           "component_nonnegative_within_roundoff": bool(min(G, LE, LT) >= -128*np.finfo(float).eps*max(1., va/vc, vb/vc, vj/vc)),
           "solver_backend": "column-scaled positive weighted-score QR",
           "solve_residual": max(v["solve_residual"] for v in solver.values()),
           "solver_diagnostics": solver,
           "quadrature_n": n, "quadrature_step": step,
           **pack["diagnostics"]}
    for e in EXPERIMENTS:
        out["V_"+e] = variances[e]
        out["v_"+e] = math.exp(2*logpsi)*variances[e]
        out["condition_"+e+"_scaled"] = solver[e]["condition_scaled"]
    if return_matrices:
        out["matrices"] = {e: m.copy() for e, m in pack["matrices"].items()}
        out["score_factors"] = {e: r.copy() for e, r in pack["factors"].items()}
        out["target_gradients"] = {e: a.copy() for e, a in gradients.items()}
        for name in ("mechanism_information", "event_information_loss", "tail_scaled_delta", "tail_log_probabilities", "tail_conditional_scores"):
            out[name] = pack[name].copy()
    return out


def cache_info():
    return {"information": _record_information.cache_info()._asdict(),
            "calibration": _calibrate.cache_info()._asdict(),
            "cutoff": _cutoff.cache_info()._asdict()}


def cache_clear():
    _record_information.cache_clear()
    _calibrate.cache_clear()
    _cutoff.cache_clear()


__all__ = ["evaluate", "cache_info", "cache_clear"]
