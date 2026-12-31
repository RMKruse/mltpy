"""Solver-independent first-order gate (the calibrated audit protocol).

:func:`verify` is the smooth gate. :func:`verify_kink` is the kink certificate
for points of a Laplace kink fit on ``h = 0`` (ADR 0018). The library supplies
its unpenalised value/gradient; independent mathematical oracles stay in tests.
This is neither full audit acceptance nor optimality.

Both certificates screen the point with :func:`_feasible_rows` and read their
evidence from one loop over the activity thresholds, :func:`_sweep`. Each passes
it the objective's side of the stationarity equation, says where MFCQ is read,
and turns the evidence into a verdict. They differ on purpose in two rules:

- *Where MFCQ is read once LICQ fails at some threshold.* The smooth gate reads
  it at every threshold and rejects a mix of the two (ADR 0015, Decision 3). The
  kink certificate reads it only where LICQ fails (ADR 0017, Decision 4;
  ADR 0018). The active sets are nested and t* can only fall as rows join, so in
  exact arithmetic both rules qualify the same points; they differ in the
  margins they solve for and record.
- *Residual gates that fail at every threshold under MFCQ.* The smooth gate calls
  the point ``inconclusive`` (ADR 0015, Decision 3), the kink certificate
  ``rejected`` (ADR 0018, Decision 5).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog, lsq_linear

from mltpy._kink import LaplaceKinkRows
from mltpy.constraints import ConstraintMatrices

# Heterogeneous certificate evidence: arrays, scalars and per-threshold records.
type Verification = dict[str, Any]


@dataclass(frozen=True, eq=False)
class KinkGate:
    """What the gate needs to judge the points of a Laplace kink fit.

    Parameters
    ----------
    rows:
        The fit's kink candidates: the positive-weight exact rows whose ``h``
        depends on a free coefficient.
    smooth_gradient:
        ``∇F_s(θ)`` on the mean-weight scale, the gradient of the objective
        with every positive-weight exact row's ``|h|`` term dropped. A row
        outside ``rows`` is constant on the pins, so its term's gradient lies
        in the span of the pin rows, whose multipliers are free. Dropping it
        changes no stationarity residual.
    """

    rows: LaplaceKinkRows
    smooth_gradient: Callable[[NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True, eq=False)
class KinkPoint:
    """The kink candidates of one fit, evaluated at a point.

    Parameters
    ----------
    h:
        ``h_i(θ)``.
    terms:
        ``w_i ∇h_i(θ) / W``, one row per candidate: the gradient of its
        ``|h|`` term up to its sign (off the kink) or its weight in
        ``[−1, 1]`` (on it).
    movable:
        Whether ``∇h_i(θ)`` is non-zero on a free coefficient. Any other row
        is a constant, not a kink (ADR 0017, Decision 3).
    unresolved:
        Movable rows whose ``h_i`` is within its rounding error of 0, so that
        its sign is unknown. A NaN ``h_i`` counts: nothing shows it off 0.
    rows:
        The candidates' indices into the fit's observations.
    """

    h: NDArray[np.float64]
    terms: NDArray[np.float64]
    movable: NDArray[np.bool_]
    unresolved: NDArray[np.bool_]
    rows: NDArray[np.intp]

    @property
    def unresolved_off_kink(self) -> bool:
        """Whether an unresolved row is not a kink row at every threshold."""
        return bool(np.any(self.unresolved & ~(np.abs(self.h) <= _THRESHOLDS[0])))

    @property
    def has_kink_row(self) -> bool:
        """Whether some row is a kink row at the widest threshold."""
        return bool(np.any(self.movable & (np.abs(self.h) <= _THRESHOLDS[-1])))


def kink_point(rows: LaplaceKinkRows, theta: NDArray[np.float64]) -> KinkPoint:
    """Evaluate the kink candidates ``rows`` at ``theta``.

    Zero CDF and survival endpoints of censored or truncated rows are
    first-order smooth, so only exact rows are candidates.
    """
    h, jac = rows(theta)
    movable = np.any(jac[:, rows.free] != 0, axis=1)
    return KinkPoint(
        h=h,
        terms=rows.weights[:, None] * jac,
        movable=movable,
        unresolved=movable & ~(np.abs(h) > rows.roundoff(theta)),
        rows=rows.rows,
    )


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


@dataclass(frozen=True, eq=False)
class _FeasibleRows:
    """The canonical rows at a feasible point: ``g ≥ 0`` and ``C θ = d``.

    Parameters
    ----------
    g, J:
        Normalised slacks of the inequality rows and their Jacobian.
    C:
        The normalised equality and pin rows.
    """

    g: NDArray[np.float64]
    J: NDArray[np.float64]
    C: NDArray[np.float64]


_NONFINITE = "nonfinite parameters or original NLL"


def _feasible_rows(
    theta: NDArray[np.float64], cm: ConstraintMatrices, anchor: NDArray[np.float64]
) -> tuple[Verification, _FeasibleRows | None]:
    """The point's primal record, and its rows if it is feasible.

    Without rows the record is final: it holds the verdict on a point that is
    nonfinite, violates a row by more than 1e-8, or has nonfinite row values.
    """
    if not np.isfinite(theta).all():
        return {"verdict": "rejected", "reason": _NONFINITE}, None
    try:
        raw, g, J, eq_raw, eq, C = _canonical_rows(theta, cm, anchor)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        reason = f"constraint check failed: {exc}"
        return {"verdict": "inconclusive", "reason": reason}, None
    rec: Verification = {
        "primal_violation": float(
            max(np.max(-g, initial=0.0), np.max(np.abs(eq), initial=0.0))
        ),
        "raw_slack": raw,
        "raw_equality": eq_raw,
        "normalized_slack": g,
        "normalized_equality": eq,
    }
    if rec["primal_violation"] > 1e-8:
        reason = "primal violation > 1e-8"
        return {**rec, "verdict": "rejected", "reason": reason}, None
    return rec, _FeasibleRows(g, J, C)


def primal_violation(
    theta: NDArray[np.float64], cm: ConstraintMatrices, anchor: NDArray[np.float64]
) -> float:
    """Largest normalised row violation, as :func:`verify` measures it.

    ``inf`` when θ or any row value or Jacobian is nonfinite.
    """
    rec, _ = _feasible_rows(theta, cm, anchor)
    return float(rec.get("primal_violation", np.inf))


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


@dataclass(frozen=True, eq=False)
class _ObjectiveSide:
    """The objective's side of the stationarity equation at one threshold.

    Parameters
    ----------
    gradient:
        The objective's gradient, without the kink rows' ``|h|`` terms.
    kink_terms:
        The kink rows' ``w_i ∇h_i / W`` (ADR 0018); ``None`` for the smooth
        gate, which has no kink rows.
    kink_rows:
        Their indices into the fit's observations.
    """

    gradient: NDArray[np.float64]
    kink_terms: NDArray[np.float64] | None = None
    kink_rows: NDArray[np.intp] | None = None


def _residuals(
    M: NDArray[np.float64],
    side: _ObjectiveSide,
    n_eq: int,
    g: NDArray[np.float64],
    active: NDArray[np.bool_],
) -> Verification:
    """BVLS multipliers and the first-order residual gates at one threshold.

    Each kink row adds a column ``−w_i ∇h_i / W`` whose multiplier, the row's
    weight, is bounded in ``[−1, 1]``.
    """
    n_rows = M.shape[1]
    gradient, kink = side.gradient, side.kink_terms
    lower = np.r_[np.full(n_eq, -np.inf), np.zeros(int(active.sum()))]
    upper = np.full(n_rows, np.inf)
    if kink is not None:
        M = np.hstack([M, -kink.T])
        lower = np.r_[lower, np.full(kink.shape[0], -1.0)]
        upper = np.r_[upper, np.ones(kink.shape[0])]
    z = np.zeros(M.shape[1])
    if M.shape[1]:
        sol = lsq_linear(M, gradient, bounds=(lower, upper), method="bvls", tol=1e-14)
        if not sol.success or not np.isfinite(sol.x).all():
            raise RuntimeError("BVLS multiplier refit failed")
        z = sol.x
    mu = z[n_eq:n_rows]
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
        **(
            {}
            if kink is None
            else {"kink_weights": z[n_rows:], "kink_rows": side.kink_rows}
        ),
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


def _equality_null_space(
    C: NDArray[np.float64],
) -> tuple[list[int], bool, NDArray[np.float64]]:
    """Ranks of the equality and pin rows, their independence, and null space."""
    n_eq, n = C.shape
    if not n_eq:
        return [0, 0, 0], True, np.eye(n)
    ranks = _ranks(C.T)
    independent = all(rank == n_eq for rank in ranks)
    return ranks, independent, np.linalg.svd(C)[2][ranks[0] :].T


def _read_mfcq(
    rows: _FeasibleRows, per: dict[str, Verification], taus: Iterable[float]
) -> tuple[list[int], list[str]]:
    """Record MFCQ's margin at each of ``taus`` in ``per`` (ADR 0015).

    Returns the ranks of the equality and pin rows, and why MFCQ fails: one
    entry per cause, none where the rows are independent and t* ≥
    ``_MFCQ_FLOOR`` at every one of ``taus``.
    """
    eq_ranks, independent, Z = _equality_null_space(rows.C)
    margins: dict[bytes, tuple[float, int | None]] = {}
    failed, low = [], []
    for tau in taus:
        active = rows.g <= tau
        key = active.tobytes()
        if key not in margins:  # one LP per distinct active set
            margins[key] = _mfcq_margin(rows.J[active], Z, identity=not rows.C.shape[0])
        t_star, lp_status = margins[key]
        per[f"{tau:g}"] |= {"t_star": t_star, "lp_status": lp_status}
        # t* is NaN only when the LP failed (an empty active set gives inf).
        if np.isnan(t_star):
            failed.append(f"{tau:g}")
        elif t_star < _MFCQ_FLOOR:
            low.append(f"{tau:g}")
    causes = []
    if not independent:
        causes.append("equality and pin rows are linearly dependent")
    if failed:
        causes.append(f"MFCQ LP failed at tau = {', '.join(failed)}")
    if low:
        causes.append(f"MFCQ margin t* < {_MFCQ_FLOOR:g} at tau = {', '.join(low)}")
    return eq_ranks, causes


@dataclass(frozen=True, eq=False)
class _Sweep:
    """The first-order evidence at the activity thresholds, before any verdict.

    Parameters
    ----------
    per:
        One record per threshold: the rank evidence, the residual gates and,
        where MFCQ was read, its margin and LP status.
    deficient:
        The thresholds where LICQ fails.
    equality_ranks:
        Ranks of the equality and pin rows; empty unless MFCQ was read.
    unqualified:
        Why MFCQ fails where it was read, one entry per cause.
    """

    per: dict[str, Verification]
    deficient: list[float]
    equality_ranks: list[int]
    unqualified: list[str]

    @property
    def residual_failure(self) -> list[str]:
        """The thresholds where the residual gates fail, as a reason or none."""
        failed = [tau for tau, row in self.per.items() if not row["pass"]]
        if not failed:
            return []
        return [f"first-order gates fail at tau = {', '.join(failed)}"]

    def residual_verdict(self) -> tuple[str, str]:
        """Verdict and reason of the residual gates at a qualified point."""
        passes = [row["pass"] for row in self.per.values()]
        if all(passes):
            return "verified", "all first-order gates pass"
        if any(passes):
            return "inconclusive", "pass/fail depends on activity threshold"
        return "rejected", "first-order gates fail at every activity threshold"


def _sweep(
    rows: _FeasibleRows,
    side: Callable[[float], _ObjectiveSide],
    mfcq: Literal["never", "every", "deficient"],
) -> _Sweep | str:
    """Rank, residual gates and MFCQ margins over the activity thresholds.

    Parameters
    ----------
    rows:
        The point's canonical rows. Those with ``g ≤ τ`` are active at τ.
    side:
        The certificate's adapter: the objective's side at a threshold.
    mfcq:
        Where MFCQ is read once LICQ fails at some threshold: at ``"every"``
        one, only at the ``"deficient"`` ones, or ``"never"``. The last is the
        rank veto: the sweep ends at the first deficient threshold, with its
        ranks but no residuals.

    Returns
    -------
    _Sweep | str
        The evidence, or the reason why a solve failed.
    """
    per: dict[str, Verification] = {}
    deficient: list[float] = []
    eq_ranks: list[int] = []
    unqualified: list[str] = []
    try:
        for tau in _THRESHOLDS:
            active = rows.g <= tau
            M = np.hstack([rows.C.T, rows.J[active].T])
            ranks = _ranks(M)
            per[f"{tau:g}"] = {"ranks": ranks}
            if any(rank != M.shape[1] for rank in ranks):
                deficient.append(tau)
                if mfcq == "never":
                    break
            per[f"{tau:g}"] |= _residuals(M, side(tau), rows.C.shape[0], rows.g, active)
        if deficient and mfcq != "never":
            taus = _THRESHOLDS if mfcq == "every" else deficient
            eq_ranks, unqualified = _read_mfcq(rows, per, taus)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return f"multiplier check failed: {exc}"
    return _Sweep(per, deficient, eq_ranks, unqualified)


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
    if not np.isfinite(value):
        return {"verdict": "rejected", "reason": _NONFINITE}
    rec, rows = _feasible_rows(theta, cm, anchor)
    if rows is None:
        return rec
    if gradient.shape != theta.shape or not np.isfinite(gradient).all():
        return {
            **rec,
            "verdict": "inconclusive",
            "reason": "nonfinite or misaligned gradient",
        }

    side = _ObjectiveSide(gradient)
    sweep = _sweep(rows, lambda tau: side, "every" if mfcq else "never")
    if isinstance(sweep, str):
        return {**rec, "verdict": "inconclusive", "reason": sweep}
    if not sweep.deficient:
        verdict, reason = sweep.residual_verdict()
        return {
            **rec,
            "per_threshold": sweep.per,
            "constraint_qualification": "LICQ",
            "verdict": verdict,
            "reason": reason,
        }
    if not mfcq:
        tau = sweep.deficient[0]
        return {
            **rec,
            "verdict": "inconclusive",
            "reason": "rank-deficient or rank-sensitive active Jacobian",
            "activity_threshold": tau,
            "ranks": sweep.per[f"{tau:g}"]["ranks"],
        }
    failures = sweep.residual_failure + sweep.unqualified
    return {
        **rec,
        "per_threshold": sweep.per,
        "equality_ranks": sweep.equality_ranks,
        "t_star": {tau: row["t_star"] for tau, row in sweep.per.items()},
        "constraint_qualification": None if sweep.unqualified else "MFCQ",
        "verdict": "inconclusive" if failures else "verified",
        "reason": (
            "rank-deficient active Jacobian; not verified under MFCQ: "
            + "; ".join(failures)
            if failures
            else "all first-order gates pass under MFCQ (rank-deficient active "
            "Jacobian)"
        ),
    }


def verify_kink(
    theta: NDArray[np.float64],
    smooth_gradient: NDArray[np.float64],
    point: KinkPoint,
    cm: ConstraintMatrices,
    anchor: NDArray[np.float64],
) -> Verification:
    """The kink certificate at a point of a Laplace kink fit (ADR 0018).

    Parameters
    ----------
    theta:
        The point. Its original NLL must be finite; :func:`verify` checks that.
    smooth_gradient:
        ``∇F_s(θ)``, on the mean-weight scale (:class:`KinkGate`).
    point:
        The kink candidates at ``theta``. No unresolved row may lie beyond
        ``|h| = 1e-8`` (``point.unresolved_off_kink``), so that a row whose
        sign is used has a known one.
    cm, anchor:
        As for :func:`verify`.

    Returns
    -------
    Verification
        The fields of :func:`verify`, with ``certificate = "kink"`` and, per
        threshold, the kink rows (``kink_rows``, observation indices) and
        their weights (``kink_weights``). The verdict is:

        - ``verified``: the residual gates pass and a constraint qualification
          holds at every threshold;
        - ``rejected``: the point is infeasible, or the residual gates fail at
          every threshold under a constraint qualification;
        - ``inconclusive``: anything else.

    Notes
    -----
    With ``F = F_s + Σ w_i|h_i| / W``, each ``h_i`` continuously
    differentiable, F is Clarke regular (Clarke 1983, Theorem 2.3.10), so

        0 = ∇F_s + Σ_{not kink} sign(h_i) w_i∇h_i/W
              + Σ_{kink} s_i w_i∇h_i/W − Cᵀλ − J_activeᵀμ,
        s_i ∈ [−1, 1], μ ≥ 0,

    is directional stationarity, ``F′(θ; d) ≥ 0`` for every feasible d (ADR
    0017). The kink rows at threshold τ are the movable candidates with
    ``|h_i| ≤ τ``. The constraint qualification is on the constraint rows
    only: LICQ, or MFCQ with ``t* ≥ 1e-3`` at a threshold where LICQ fails.
    Kink rows need none, because their weights are bounded. This is
    first-order evidence only.
    """
    primal, rows = _feasible_rows(theta, cm, anchor)
    rec = {**primal, "certificate": "kink"}
    if rows is None:
        return rec
    if smooth_gradient.shape != theta.shape or not (
        np.isfinite(smooth_gradient).all() and np.isfinite(point.terms).all()
    ):
        return {
            **rec,
            "verdict": "inconclusive",
            "reason": "kink certificate: nonfinite or misaligned smooth gradient",
        }

    def side(tau: float) -> _ObjectiveSide:
        on = point.movable & (np.abs(point.h) <= tau)
        return _ObjectiveSide(
            smooth_gradient + np.sign(point.h[~on]) @ point.terms[~on],
            point.terms[on],
            point.rows[on],
        )

    sweep = _sweep(rows, side, "deficient")
    if isinstance(sweep, str):
        return {
            **rec,
            "verdict": "inconclusive",
            "reason": f"kink certificate: {sweep}",
        }
    qualification: str | None = "MFCQ" if sweep.deficient else "LICQ"
    if sweep.unqualified:
        qualification = None
        verdict = "inconclusive"
        reason = "no constraint qualification: " + "; ".join(
            sweep.unqualified + sweep.residual_failure
        )
    else:
        verdict, reason = sweep.residual_verdict()
    return {
        **rec,
        "per_threshold": sweep.per,
        "constraint_qualification": qualification,
        "verdict": verdict,
        "reason": f"kink certificate: {reason}",
    }
