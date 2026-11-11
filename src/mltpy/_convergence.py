"""Solver-independent smooth first-order gate (the calibrated audit protocol).

The library supplies its unpenalised value/gradient; independent mathematical
oracles stay in tests. This is neither full audit acceptance nor optimality.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.constraints import ConstraintMatrices
from mltpy.variables import CensoredData

# Heterogeneous certificate evidence: arrays, scalars and per-threshold records.
type Verification = dict[str, Any]


def laplace_differentiable(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
    pins: dict[int, float],
) -> bool:
    """Only movable, positive-weight exact-row |h| terms have first-order kinks.

    Zero CDF/survival endpoints are first-order smooth. Near-zero cancellation
    within a floating-point summation error bound leaves regularity unresolved.
    """
    exact = y.exact if isinstance(y, CensoredData) else y
    keep = np.isfinite(exact)
    if weights is not None:
        keep &= weights > 0
    if not np.any(keep):
        return True
    x = X[keep] if X is not None else None
    if isinstance(basis, InteractionBasis):
        if x is None:
            raise ValueError("InteractionBasis requires X for Laplace verification")
        B = basis.evaluate(exact[keep], x)
        p = basis.n_params
    else:
        B = basis.evaluate(exact[keep])
        p = basis.order + 1
    q = x.shape[1] if x is not None and not isinstance(basis, InteractionBasis) else 0
    fac = np.ones(int(keep.sum()))
    if scaling is not None:
        fac = np.exp(0.5 * (scaling[keep] @ theta[p + q :]))
    terms = B * theta[:p] * fac[:, None]
    h = (B @ theta[:p]) * fac
    J = B * fac[:, None]
    if q and x is not None:
        h += x @ theta[p : p + q]
        terms = np.column_stack([terms, x * theta[p : p + q]])
        J = np.column_stack([J, x])
    if scaling is not None:
        J = np.column_stack([J, 0.5 * ((B @ theta[:p]) * fac)[:, None] * scaling[keep]])
    if offset is not None:
        h += offset[keep]
        terms = np.column_stack([terms, offset[keep]])
    free = [j for j in range(theta.size) if j not in pins]
    movable = np.any(J[:, free] != 0, axis=1)
    # gamma_m bounds rounding in a length-m sum; extra operations cover scaling.
    m_eps = (2 * theta.size + 10) * np.finfo(float).eps
    error = m_eps / (1 - m_eps) * np.abs(terms).sum(axis=1)
    return bool(np.all(np.abs(h[movable]) > error[movable]))


type _Rows = tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]


def _canonical_rows(
    theta: NDArray[np.float64], cm: ConstraintMatrices, anchor: NDArray[np.float64]
) -> _Rows:
    """Raw and anchor-normalised slacks, equalities and Jacobians.

    Returns ``(raw_slack, g, J, raw_equality, eq, C)``. Raises ``ValueError``
    when a value, Jacobian or nonlinear anchor scale is nonfinite.
    """
    s_lin = np.maximum.reduce(
        [np.ones(cm.b_ineq.size), np.abs(cm.b_ineq), np.abs(cm.A_ineq).sum(axis=1)]
    )
    s_eq = np.maximum.reduce(
        [np.ones(cm.d_eq.size), np.abs(cm.d_eq), np.abs(cm.C_eq).sum(axis=1)]
    )
    raw = cm.A_ineq @ theta - cm.b_ineq
    g, J = raw / s_lin, cm.A_ineq / s_lin[:, None]
    if cm.nonlinear_ineq is not None:
        g0, J0 = cm.nonlinear_ineq(anchor)
        scale = np.maximum.reduce(
            [np.ones(g0.size), np.abs(g0), np.abs(J0).sum(axis=1)]
        )
        gn, Jn = cm.nonlinear_ineq(theta)
        if not np.isfinite(scale).all():
            raise ValueError("nonfinite nonlinear anchor scale")
        raw = np.concatenate([raw, gn])
        g = np.concatenate([g, gn / scale])
        J = np.vstack([J, Jn / scale[:, None]])
    eq_raw = cm.C_eq @ theta - cm.d_eq
    eq, C = eq_raw / s_eq, cm.C_eq / s_eq[:, None]
    if not all(np.isfinite(a).all() for a in (g, J, eq, C)):
        raise ValueError("nonfinite constraint values or Jacobian")
    return raw, g, J, eq_raw, eq, C


def primal_violation(
    theta: NDArray[np.float64], cm: ConstraintMatrices, anchor: NDArray[np.float64]
) -> float:
    """Largest normalised row violation, as :func:`verify` measures it.

    ``inf`` when θ or any row value or Jacobian is nonfinite.
    """
    if not np.isfinite(theta).all():
        return float(np.inf)
    try:
        _, g, _, _, eq, _ = _canonical_rows(theta, cm, anchor)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return float(np.inf)
    return float(max(np.max(-g, initial=0.0), np.max(np.abs(eq), initial=0.0)))


def verify(
    theta: NDArray[np.float64],
    value: float,
    gradient: NDArray[np.float64],
    cm: ConstraintMatrices,
    anchor: NDArray[np.float64],
) -> Verification:
    """Check F-scale derivatives in canonical coordinates, without projection."""
    if not np.isfinite(theta).all() or not np.isfinite(value):
        return {"verdict": "rejected", "reason": "nonfinite parameters or original NLL"}
    try:
        raw, g, J, eq_raw, eq, C = _canonical_rows(theta, cm, anchor)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return {"verdict": "inconclusive", "reason": f"constraint check failed: {exc}"}

    primal = float(max(np.max(-g, initial=0.0), np.max(np.abs(eq), initial=0.0)))
    rec: Verification = {
        "primal_violation": primal,
        "raw_slack": raw,
        "raw_equality": eq_raw,
        "normalized_slack": g,
        "normalized_equality": eq,
    }
    if primal > 1e-8:
        return {**rec, "verdict": "rejected", "reason": "primal violation > 1e-8"}
    if gradient.shape != theta.shape or not np.isfinite(gradient).all():
        return {
            **rec,
            "verdict": "inconclusive",
            "reason": "nonfinite or misaligned gradient",
        }

    per: dict[str, Verification] = {}
    try:
        for tau in (1e-8, 1e-7, 1e-6):
            active = g <= tau
            M = np.hstack([C.T, J[active].T])
            sv = np.linalg.svd(M, compute_uv=False)
            tol = 100 * np.finfo(float).eps * max(M.shape) * sv.max(initial=0.0)
            ranks = [int(np.sum(sv > tol * factor)) for factor in (1, 10, 0.1)]
            # Rank must be conclusive before BVLS; avoid fitting n multipliers
            # to p equations on large, dependent support-row active sets.
            if any(rank != M.shape[1] for rank in ranks):
                return {
                    **rec,
                    "verdict": "inconclusive",
                    "reason": "rank-deficient or rank-sensitive active Jacobian",
                    "activity_threshold": tau,
                    "ranks": ranks,
                }
            z = np.zeros(M.shape[1])
            if M.shape[1]:
                lower = np.r_[np.full(C.shape[0], -np.inf), np.zeros(int(active.sum()))]
                sol = lsq_linear(
                    M, gradient, bounds=(lower, np.inf), method="bvls", tol=1e-14
                )
                if not sol.success or not np.isfinite(sol.x).all():
                    raise RuntimeError("BVLS multiplier refit failed")
                z = sol.x
            mu = z[C.shape[0] :]
            stationarity = float(np.max(np.abs(gradient - M @ z)))
            dual = float(np.max(-mu, initial=0.0))
            comp = float(np.abs(mu * g[active]).sum())
            per[f"{tau:g}"] = {
                "stationarity": stationarity,
                "dual_violation": dual,
                "complementarity": comp,
                "active": np.flatnonzero(active),
                "lambda_eq": z[: C.shape[0]],
                "mu_ineq": mu,
                "pass": stationarity <= 1e-6 and dual <= 1e-8 and comp <= 1e-6,
            }
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return {
            **rec,
            "verdict": "inconclusive",
            "reason": f"multiplier check failed: {exc}",
        }
    passes = [row["pass"] for row in per.values()]
    verdict = (
        "verified" if all(passes) else "inconclusive" if any(passes) else "rejected"
    )
    return {
        **rec,
        "per_threshold": per,
        "verdict": verdict,
        "reason": {
            "verified": "all first-order gates pass",
            "inconclusive": "pass/fail depends on activity threshold",
            "rejected": "first-order gates fail at every activity threshold",
        }[verdict],
    }
