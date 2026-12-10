"""Solver-independent smooth first-order gate (the calibrated audit protocol).

The library supplies its unpenalised value/gradient; independent mathematical
oracles stay in tests. This is neither full audit acceptance nor optimality.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog, lsq_linear

from mltpy._kink import positive_exact_rows
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.constraints import ConstraintMatrices
from mltpy.variables import CensoredData

# Heterogeneous certificate evidence: arrays, scalars and per-threshold records.
type Verification = dict[str, Any]


# A smooth-gate rejection within this |h| of a Laplace kink is reported
# unverified, not rejected (ADR 0017, Decision 6): the widest activity threshold.
NEAR_KINK_BAND = 1e-6


def _laplace_exact_rows(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
    pins: dict[int, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """h, its summation error bound and movability at positive-weight exact rows.

    A row is movable when its h depends on a coefficient ``pins`` leaves free.
    """
    exact = y.exact if isinstance(y, CensoredData) else y
    keep = positive_exact_rows(y, weights)
    if not np.any(keep):
        empty = np.zeros(0)
        return empty, empty, np.zeros(0, dtype=np.bool_)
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
    return h, error, movable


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
    h, error, movable = _laplace_exact_rows(
        theta, basis, y, X, weights, offset, scaling, pins
    )
    return bool(np.all(np.abs(h[movable]) > error[movable]))


def laplace_near_kink(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
    pins: dict[int, float],
) -> bool:
    """Whether a movable, positive-weight exact row has ``|h| <= NEAR_KINK_BAND``.

    Such a row is a kink row at the widest activity threshold of the test
    checker's kink certificate (ADR 0017, Decisions 3 and 6). A NaN h counts
    as near the kink: nothing shows it away from it.
    """
    h, _, movable = _laplace_exact_rows(
        theta, basis, y, X, weights, offset, scaling, pins
    )
    return bool(np.any(~(np.abs(h[movable]) > NEAR_KINK_BAND)))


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


_THRESHOLDS = (1e-8, 1e-7, 1e-6)
# ADR 0015: the library's own MFCQ margin floor and LP tolerances. They equal
# the test checker's values (ADR 0011) but are deliberately not shared with it.
_MFCQ_FLOOR = 1e-3
_LP_OPTIONS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


def _ranks(M: NDArray[np.float64]) -> list[int]:
    """Numerical ranks of ``M`` at the gate's three singular-value cut-offs."""
    sv = np.linalg.svd(M, compute_uv=False)
    tol = 100 * np.finfo(float).eps * max(M.shape) * sv.max(initial=0.0)
    return [int(np.sum(sv > tol * factor)) for factor in (1, 10, 0.1)]


def _residuals(
    M: NDArray[np.float64],
    gradient: NDArray[np.float64],
    n_eq: int,
    g: NDArray[np.float64],
    active: NDArray[np.bool_],
) -> Verification:
    """BVLS multipliers and the first-order residual gates at one threshold."""
    z = np.zeros(M.shape[1])
    if M.shape[1]:
        lower = np.r_[np.full(n_eq, -np.inf), np.zeros(int(active.sum()))]
        sol = lsq_linear(M, gradient, bounds=(lower, np.inf), method="bvls", tol=1e-14)
        if not sol.success or not np.isfinite(sol.x).all():
            raise RuntimeError("BVLS multiplier refit failed")
        z = sol.x
    mu = z[n_eq:]
    stationarity = float(np.max(np.abs(gradient - M @ z)))
    dual = float(np.max(-mu, initial=0.0))
    comp = float(np.abs(mu * g[active]).sum())
    return {
        "stationarity": stationarity,
        "dual_violation": dual,
        "complementarity": comp,
        "active": np.flatnonzero(active),
        "lambda_eq": z[:n_eq],
        "mu_ineq": mu,
        "pass": stationarity <= 1e-6 and dual <= 1e-8 and comp <= 1e-6,
    }


def _mfcq_margin(
    J_active: NDArray[np.float64], Z: NDArray[np.float64], identity: bool
) -> tuple[float, int | None]:
    """``(t*, LP status)`` for the active rows over directions ``d = Z u``.

    t* = max{t : J_active d ≥ t, −1 ≤ d ≤ 1}. The margin is recomputed from
    the LP's direction, scaled back into the box, so it never exceeds what
    that direction attains. A failed LP (a nonzero status or a nonfinite
    solution) gives ``(nan, status)``; no LP is solved for an empty active
    set (``inf``) or a zero-dimensional null space (``0``).
    """
    n, k = Z.shape
    m = J_active.shape[0]
    if not m:
        return float(np.inf), None
    if not k:  # the equality rows fix every coordinate, so d = 0
        return 0.0, None
    # Variables (u, t): maximise t subject to t − (J Z u)_i ≤ 0.
    A_ub = np.hstack([-(J_active @ Z), np.ones((m, 1))])
    b_ub = np.zeros(m)
    bounds: list[tuple[float | None, float | None]]
    if identity:
        bounds = [(-1.0, 1.0)] * k + [(None, None)]
    else:
        box = np.hstack([np.vstack([Z, -Z]), np.zeros((2 * n, 1))])
        A_ub = np.vstack([A_ub, box])
        b_ub = np.r_[b_ub, np.ones(2 * n)]
        bounds = [(None, None)] * (k + 1)
    res = linprog(
        np.r_[np.zeros(k), -1.0],
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options=_LP_OPTIONS,
    )
    if res.status != 0 or res.x is None or not np.isfinite(res.x).all():
        return float(np.nan), int(res.status)
    d = Z @ res.x[:k]
    d = d / max(1.0, float(np.max(np.abs(d))))
    return float(np.min(J_active @ d)), 0


def _verify_mfcq(
    rec: Verification,
    gradient: NDArray[np.float64],
    g: NDArray[np.float64],
    J: NDArray[np.float64],
    C: NDArray[np.float64],
) -> Verification:
    """The rank-deficient branch of :func:`verify` (ADR 0015).

    Verified when the residual gates pass and MFCQ holds at every threshold:
    independent equality rows and an LP margin t* ≥ ``_MFCQ_FLOOR``. Anything
    else is ``inconclusive``, with every failure named in the reason.
    """
    n_eq = C.shape[0]
    eq_ranks = _ranks(C.T) if n_eq else [0, 0, 0]
    independent = all(rank == n_eq for rank in eq_ranks)
    if n_eq:
        Z = np.linalg.svd(C)[2][eq_ranks[0] :].T
    else:
        Z = np.eye(C.shape[1])
    margins: dict[bytes, tuple[float, int | None]] = {}
    per: dict[str, Verification] = {}
    try:
        for tau in _THRESHOLDS:
            active = g <= tau
            M = np.hstack([C.T, J[active].T])
            key = active.tobytes()
            if key not in margins:  # one LP per distinct active set
                margins[key] = _mfcq_margin(J[active], Z, identity=not n_eq)
            t_star, lp_status = margins[key]
            per[f"{tau:g}"] = {
                **_residuals(M, gradient, n_eq, g, active),
                "ranks": _ranks(M),
                "t_star": t_star,
                "lp_status": lp_status,
            }
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return {
            **rec,
            "verdict": "inconclusive",
            "reason": f"multiplier check failed: {exc}",
        }
    failures = []
    failed = [tau for tau, row in per.items() if not row["pass"]]
    if failed:
        failures.append(f"first-order gates fail at tau = {', '.join(failed)}")
    if not independent:
        failures.append("equality and pin rows are linearly dependent")
    # t* is NaN only when the LP failed (an empty active set gives inf).
    lp_failed = [tau for tau, row in per.items() if np.isnan(row["t_star"])]
    if lp_failed:
        failures.append(f"MFCQ LP failed at tau = {', '.join(lp_failed)}")
    low = [
        tau
        for tau, row in per.items()
        if tau not in lp_failed and not row["t_star"] >= _MFCQ_FLOOR
    ]
    if low:
        failures.append(f"MFCQ margin t* < {_MFCQ_FLOOR:g} at tau = {', '.join(low)}")
    mfcq = independent and not lp_failed and not low
    return {
        **rec,
        "per_threshold": per,
        "equality_ranks": eq_ranks,
        "t_star": {tau: row["t_star"] for tau, row in per.items()},
        "constraint_qualification": "MFCQ" if mfcq else None,
        "verdict": "inconclusive" if failures else "verified",
        "reason": (
            "rank-deficient active Jacobian; not verified under MFCQ: "
            + "; ".join(failures)
            if failures
            else "all first-order gates pass under MFCQ (rank-deficient active "
            "Jacobian)"
        ),
    }


def verify(
    theta: NDArray[np.float64],
    value: float,
    gradient: NDArray[np.float64],
    cm: ConstraintMatrices,
    anchor: NDArray[np.float64],
    *,
    mfcq: bool = True,
) -> Verification:
    """Check F-scale derivatives in canonical coordinates, without projection.

    Parameters
    ----------
    theta, value, gradient:
        The point, its original NLL and that NLL's gradient on the F scale.
    cm:
        The constraint rows the solvers saw, pins included as equality rows.
    anchor:
        Point at which nonlinear rows are normalised.
    mfcq:
        Whether the objective is smooth on its feasible set (ADR 0011's
        class), so that MFCQ may stand in for a rank-deficient active
        Jacobian. ``False`` keeps the rank veto.

    Returns
    -------
    Verification
        ``verdict`` is ``verified`` when the residual gates pass at every
        activity threshold τ ∈ {1e-8, 1e-7, 1e-6} and a constraint
        qualification holds at every τ, recorded as
        ``constraint_qualification``:

        - ``"LICQ"``: the active Jacobian ``[Cᵀ | J_activeᵀ]`` has full
          column rank;
        - ``"MFCQ"`` (only where LICQ fails): the equality and pin rows have
          full rank and t* ≥ 1e-3, with ``t_star`` per τ recorded.

    Notes
    -----
    With canonical rows ``g(θ) ≥ 0`` (‖a_i‖₁ ≤ 1) and ``C θ = d``, MFCQ's
    margin is the linear programme

        t* = max{t : a_i·d ≥ t for active i, C d = 0, −1 ≤ d ≤ 1}.

    t* > 0 makes KKT necessary at a local minimum and bounds every
    stationary multiplier vector, Σμ ≤ (‖∇F‖₁ + ‖r‖₁)/t*, so the residual
    gates keep their meaning when active rows are dependent (ADR 0011,
    ADR 0015). A rank-deficient point that does not qualify is
    ``inconclusive``, never ``rejected``.
    """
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
        for tau in _THRESHOLDS:
            active = g <= tau
            M = np.hstack([C.T, J[active].T])
            ranks = _ranks(M)
            # The LICQ path needs a conclusive rank before BVLS; a dependent
            # active set goes to MFCQ, which may fit n multipliers to p equations.
            if any(rank != M.shape[1] for rank in ranks):
                if mfcq:
                    return _verify_mfcq(rec, gradient, g, J, C)
                return {
                    **rec,
                    "verdict": "inconclusive",
                    "reason": "rank-deficient or rank-sensitive active Jacobian",
                    "activity_threshold": tau,
                    "ranks": ranks,
                }
            per[f"{tau:g}"] = _residuals(M, gradient, C.shape[0], g, active)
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
        "constraint_qualification": "LICQ",
        "verdict": verdict,
        "reason": {
            "verified": "all first-order gates pass",
            "inconclusive": "pass/fail depends on activity threshold",
            "rejected": "first-order gates fail at every activity threshold",
        }[verdict],
    }
