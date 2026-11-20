"""Throwaway port of R's data-driven start ``mlt:::.mlt_start`` (mlt 1.8-4), exact data.

Research only (#224); not library code. R computes the start of every fit as a
constrained least-squares fit of the model matrix to the base quantiles of an
empirical CDF:

    pstart = weighted ECDF of y            (mlt:::.wecdf; exact responses)
    Z      = F^{-1}(pstart) - offset       (rows with infinite Z dropped)
    min ||sqrt(w) (M theta - Z)||^2 + 1e-8 ||theta||^2
    s.t. D theta_b >= sqrt(eps)            (monotone rows, R's ci + sqrt(eps))

with ``M = [B(y) | X]``. R solves the QP with ``quadprog::solve.QP``; here it is
solved exactly as bounded least squares in increments ``theta_b = cumsum(delta)``
with ``delta_k >= sqrt(eps)`` for k >= 1. Censored responses (R: Turnbull NPMLE
via ``icenReg::ic_np``) are not ported; every truncated corpus case is exact.

mltpy's exponential support rows are not part of R's constraints; exponential
starts are lifted onto them with the restart projection (``_project_shift_start``).
On the witness ``features_27_s1`` this matches R's start to 12 digits.
"""

import numpy as np
from scipy import stats
from scipy.optimize import lsq_linear

import mltpy.optimizer as opt
from mltpy.constraints import build_constraint_matrices

PPF = {
    "normal": stats.norm.ppf,
    "logistic": stats.logistic.ppf,
    "min_extreme_value": stats.gumbel_l.ppf,
    "max_extreme_value": stats.gumbel_r.ppf,
    "exponential": stats.expon.ppf,
}


def wecdf(y, w):
    """mlt:::.wecdf evaluated at y: cumulative weight share at each value."""
    vals, inv = np.unique(y, return_inverse=True)
    cw = np.cumsum(np.bincount(inv, weights=w, minlength=len(vals))) / w.sum()
    return cw[inv]


def r_start(case):
    """R's start for a corpus case with exact responses (shift path)."""
    yv = np.asarray(case["y"].exact, dtype=float)
    if not np.isfinite(yv).all():
        raise ValueError("mlt_start port covers exact responses only")
    n = len(yv)
    w = np.ones(n) if case.get("weights") is None else np.asarray(case["weights"], float)
    off = np.zeros(n) if case.get("offset") is None else np.asarray(case["offset"], float)
    X = case.get("X")
    B = case["basis"].evaluate(yv)
    p = B.shape[1]
    M = B if X is None else np.hstack([B, np.asarray(X, float)])
    k = M.shape[1]
    Z = PPF[case["base_distribution"]](np.minimum(1.0, wecdf(yv, w))) - off
    keep = np.isfinite(Z)
    Ms, Zs = (M * np.sqrt(w)[:, None])[keep], (Z * np.sqrt(w))[keep]
    T = np.eye(k)
    T[:p, :p] = np.tril(np.ones((p, p)))
    A = np.vstack([Ms @ T, np.sqrt(1e-8) * T])
    b = np.r_[Zs, np.zeros(k)]
    lb = np.full(k, -np.inf)
    lb[1:p] = np.sqrt(np.finfo(float).eps)
    delta = lsq_linear(A, b, bounds=(lb, np.full(k, np.inf)), method="bvls", tol=1e-14).x
    theta = T @ delta
    if case["base_distribution"] == "exponential":
        cm = build_constraint_matrices(
            p,
            total_params=k,
            nonneg_lower=True,
            X=None if X is None else np.asarray(X, float),
            offset=off,
        )
        theta = opt._project_shift_start(theta, p, {}, cm)
    return theta
