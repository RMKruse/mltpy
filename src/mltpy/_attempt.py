"""What happens to one SciPy attempt after ``minimize`` returns (#298).

An *attempt* is one solver run from one start. On the SciPy solvers (SLSQP
and trust-constr) its raw result is finished here: the SLSQP refinement,
the active-set polish (ADR 0012), the kink-aware polish (ADR 0008,
amendment of 2026-12-08), or nothing; and on trust-constr a caller's warm
start competes with it (ADR 0012, Decision 10). What is returned is the
*attempt's candidate*, the point the restart ranking judges
(:func:`_candidate_rank`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.linalg import LinAlgError
from numpy.typing import NDArray
from scipy.optimize import (
    LinearConstraint,
    NonlinearConstraint,
    OptimizeResult,
    minimize,
)
from scipy.sparse import issparse

from mltpy._convergence import Verification
from mltpy._polish import PolishProblem, PolishResult, active_set_polish
from mltpy.likelihood import InfeasibleParameterError

# Round-off allowance, per unit weight, when a polished candidate's original NLL
# is compared with the raw attempt's (ADR 0008). Far below the 1e-4 per unit
# weight at which verified objectives count as distinct.
_POLISH_NLL_TOL = 1e-12

# How far, per unit weight, the polished warm start must beat trust-constr's
# point in original NLL to replace it within one certificate class (ADR 0012,
# Decision 10). Points of one basin agree to about 1e-12 per unit weight, and
# the basin losses of #280 start at 5e-5.
_WARM_START_NLL_TOL = 1e-8


def _candidate_rank(nll: float, evidence: Verification) -> tuple[int, float]:
    """Order verified, finite feasible, then unusable candidates by original NLL."""
    if not np.isfinite(nll) or not evidence.get("primal_violation", np.inf) <= 1e-8:
        return (2, np.inf)
    return (0 if evidence["verdict"] == "verified" else 1, nll)


# The message of numpy's ``asarray_chkfinite``, which SciPy's linear algebra
# runs on every operand. It has no error class of its own.
_NONFINITE_OPERAND = "array must not contain infs or NaNs"


def _minimize(*args: Any, **kwargs: Any) -> Any:
    """:func:`scipy.optimize.minimize`, with a breakdown as a failed attempt.

    Two numerical breakdowns of one run leave SciPy as a ``ValueError``. Both
    are raised as ``LinAlgError``, as a singular matrix is, which every caller
    handles already.

    trust-constr has no guard on its own arithmetic. On a far excursion a
    finite gradient can be large enough (``1e143`` on the witness of #282)
    that its quasi-Newton matrix and conjugate-gradient products overflow, and
    the next triangular solve refuses the operand with a bare ``ValueError``.

    trust-constr also keeps the constraints only through its slacks, so an
    iterate can break monotonicity. The likelihood is undefined there. The
    objective returns its finite penalty, but the exact Hessian has no value
    to return and raises ``InfeasibleParameterError`` (#284). The Hessian is
    the only callback that raises it: the objective catches its own.

    Any other error, argument errors included, propagates unchanged.

    Raises
    ------
    LinAlgError
        If SciPy's linear algebra meets a non-finite operand, or if the exact
        Hessian is undefined at an iterate; chained from the original error.
    """
    try:
        return minimize(*args, **kwargs)
    except InfeasibleParameterError as exc:
        raise LinAlgError(
            f"{kwargs['method']} broke down numerically: it expected a defined "
            f"exact Hessian at every iterate, received none: {exc}"
        ) from exc
    except ValueError as exc:
        if str(exc) != _NONFINITE_OPERAND:
            raise
        raise LinAlgError(
            f"{kwargs['method']} broke down numerically: its linear algebra "
            f"expected finite operands, received infs or NaNs"
        ) from exc


def _refinement_skips(
    result: Any, constraints: Any, *, polish: bool, max_iter: int
) -> bool:
    """Whether :func:`_scipy_polish` leaves this attempt unrefined.

    The SLSQP refinement skips an attempt when ``polish`` is off, on
    a raw failure (such as ``maxiter``), when no ``max_iter`` budget is
    left, and above 1000 constraint rows. This is the single source for
    that rule: on trust-constr fits without support rows the active-set
    polish runs on exactly these attempts (ADR 0012, Decision 6), so the
    two cannot drift apart.
    """
    if not (polish and result.success):
        return True
    if max_iter - int(result.nit) <= 0:
        return True
    # shortcut: cap dense polishing at 1000 rows; use sparse polishing above that.
    n_rows = sum(
        np.size(c["fun"](result.x))
        if isinstance(c, dict)
        else c.A.shape[0]
        if isinstance(c, LinearConstraint)
        else np.size(c.fun(result.x))
        for c in constraints
    )
    return bool(n_rows > 1000)


def _scipy_polish(
    result: Any,
    obj: Callable[[NDArray[np.float64]], Any],
    true_nll: Callable[[NDArray[np.float64]], float],
    constraints: Any,
    jac: bool | None,
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    *,
    solver: str,
    polish: bool,
    max_iter: int,
    tol: float,
) -> Any:
    """SLSQP refinement within the original attempt's remaining budget.

    Returns ``result`` unrefined wherever :func:`_refinement_skips` holds.
    ``solver``, ``polish``, ``max_iter`` and ``tol`` are the fit's
    configuration; ``solver`` names the attempt's solver in the message.
    """
    if _refinement_skips(result, constraints, polish=polish, max_iter=max_iter):
        return result
    remaining = max_iter - int(result.nit)
    try:
        before = true_nll(result.x)
        if not np.isfinite(before):
            return result
        polish_constraints = []
        for constraint in constraints:
            if isinstance(constraint, NonlinearConstraint):

                def dense_jac(
                    t: NDArray[np.float64], _jac: Any = constraint.jac
                ) -> Any:
                    J = _jac(t)
                    return J.toarray() if issparse(J) else J

                constraint = NonlinearConstraint(
                    constraint.fun, constraint.lb, constraint.ub, jac=dense_jac
                )
            polish_constraints.append(constraint)
        polished = _minimize(
            obj,
            result.x,
            method="slsqp",
            jac=jac,
            constraints=polish_constraints,
            options={"ftol": tol, "maxiter": remaining},
        )
        result.nit += int(polished.nit)
        polished.nit = result.nit
        after = true_nll(polished.x)
        rank = _candidate_rank(after, verification_fn(polished.x))
        if rank[0] == 2 or rank > _candidate_rank(before, verification_fn(result.x)):
            return result
        polished.message = (
            f"{solver}: {result.message}; SLSQP polish: {polished.message}"
        )
        polished.raw_status = getattr(result, "status", None)
        polished.raw_success = bool(result.success)
        return polished
    except (InfeasibleParameterError, LinAlgError):
        return result


# Errors that make a candidate unscorable: :func:`_restart_loop` ranks such a
# point as unusable.
_SCORING_ERRORS = (InfeasibleParameterError, FloatingPointError, LinAlgError)


def _polish_competes(
    before: tuple[int, float],
    theta_polished: NDArray[np.float64],
    true_nll: Callable[[NDArray[np.float64]], float],
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    nll_allowance: float,
) -> bool:
    """Whether a converged polish replaces its attempt's raw point.

    ADR 0008, Decision 3, on every solver that polishes on the active set.
    ``before`` is the raw point's :func:`_candidate_rank`. A polished θ in a
    better class (verified over finite and feasible) wins, and an unusable,
    unscorable or worse-class one never does. Within one class its original
    NLL may exceed the raw point's by at most ``nll_allowance``.
    """
    try:
        rank = _candidate_rank(
            true_nll(theta_polished), verification_fn(theta_polished)
        )
    except _SCORING_ERRORS:
        return False
    if rank[0] == 2 or rank[0] > before[0]:
        return False
    return not (rank[0] == before[0] and rank[1] > before[1] + nll_allowance)


def _identity(theta: NDArray[np.float64]) -> NDArray[np.float64]:
    return theta


def _polish_scipy_attempt(
    result: Any,
    problem: PolishProblem,
    *,
    solver: str,
    true_nll: Callable[[NDArray[np.float64]], float],
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    weight_sum: float,
    to_full: Callable[[NDArray[np.float64]], NDArray[np.float64]] = _identity,
    to_free: Callable[[NDArray[np.float64]], NDArray[np.float64]] = _identity,
    require_kink_rows: bool = False,
) -> Any:
    """Polish one trust-constr attempt on its active set (ADR 0012).

    Runs on trust-constr fits with observation-wise exponential support rows,
    inside each attempt and so before the restart stop test, ahead of
    :func:`_scipy_polish`. It runs whenever the attempt's point is a usable
    candidate (finite original NLL, feasible), whatever the raw status. An
    infeasible point is not polished: the polish cannot evaluate ``F`` there.
    When it proposes no accepted candidate it returns ``result`` itself, and
    :func:`finish_attempt` falls back to the SLSQP refinement (ADR 0012,
    amended): from a point whose rows all sit well off their boundary the
    local Newton polish can stall where a fresh SLSQP solve still converges.
    On trust-constr fits without support rows :func:`finish_attempt` runs it
    only on the attempts :func:`_refinement_skips` names (Decision 6), where
    that fallback returns the raw point.

    ``problem`` is ADR 0008's polish problem in full-θ coordinates, with
    ``fixed_params`` pins (which the SciPy route eliminates) as equality rows;
    ``to_full`` lifts the solver's free vector to full θ with the pins exact,
    ``to_free`` takes it back. ``true_nll`` and ``verification_fn`` act on
    full θ. Only a converged polish proposes a candidate, and it competes
    with the raw point under :func:`_polish_competes` with ADR 0008's
    allowance ``W·(price + 1e-12)``, ``W = weight_sum``. An accepted polish
    keeps the raw status and success, and its message names both stages. A
    polish that fails numerically keeps the raw point.

    On a Laplace kink fit the problem is the kink-aware one, run on every
    usable attempt after any SLSQP refinement (ADR 0008, amendment of
    2026-12-08, Decision 4). ``require_kink_rows`` marks an attempt the plain
    polish would not run on; there a polish that settles with no kink row in
    its working set is the plain polish, and it proposes no candidate (the
    amendment's development record).
    """
    theta = to_full(np.asarray(result.x, dtype=np.float64))
    if not np.all(np.isfinite(theta)):
        return result
    try:
        before = _candidate_rank(true_nll(theta), verification_fn(theta))
    except _SCORING_ERRORS:
        return result
    if before[0] == 2:
        return result
    try:
        polished = active_set_polish(problem, theta)
    except (InfeasibleParameterError, LinAlgError):
        return result
    if not polished.converged:
        return result
    if require_kink_rows and polished.kink_working.size == 0:
        return result
    x = to_free(polished.theta)
    candidate = to_full(x)
    if np.array_equal(candidate, theta) or not _polish_competes(
        before,
        candidate,
        true_nll,
        verification_fn,
        weight_sum * (polished.price + _POLISH_NLL_TOL),
    ):
        return result
    step = float(np.max(np.abs(candidate - theta)))
    out = OptimizeResult(result)
    out.x = x
    # An SLSQP-refined input (kink fits, ADR 0008 amendment of 2026-12-08,
    # Decision 4) already names its stages and carries the raw status.
    staged = hasattr(result, "raw_status")
    head = str(result.message) if staged else f"{solver}: {result.message}"
    out.message = f"{head}; {_polish_stage(polished)} moved θ by {step:.2e} (max abs)."
    out.raw_status = result.raw_status if staged else getattr(result, "status", None)
    out.raw_success = bool(result.raw_success if staged else result.success)
    return out


def _warm_start_competes(
    result: Any,
    start: NDArray[np.float64],
    problem: PolishProblem | None,
    *,
    true_nll: Callable[[NDArray[np.float64]], float],
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    weight_sum: float,
    to_full: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    to_free: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> Any:
    """Let a caller's warm start compete with trust-constr's point (#280).

    trust-constr does not keep a warm start: SciPy starts every slack at
    ``max(-1.5·c, 1)``, so at a start with active rows (``c = 0``) its barrier
    problem begins infeasible by 1 per active row, and restoring that moves θ
    by several units, into another basin where the likelihood has one. So the
    start itself, polished on its active set where ``problem`` is given
    (ADR 0008), competes as a local candidate (ADR 0012, Decision 10).

    It replaces ``result`` when it is in a better :func:`_candidate_rank`
    class, or in the same class with an original NLL lower by more than
    ``_WARM_START_NLL_TOL`` per unit weight, so refits that stay in the basin
    are returned bit for bit. The raw status stays trust-constr's, and the
    message names the stage.
    """
    local = OptimizeResult(result)
    local.x = to_free(start)
    if problem is not None:
        local = _polish_scipy_attempt(
            local,
            problem,
            solver="trust-constr",
            true_nll=true_nll,
            verification_fn=verification_fn,
            weight_sum=weight_sum,
            to_full=to_full,
            to_free=to_free,
        )

    def rank(x: NDArray[np.float64]) -> tuple[int, float]:
        theta = to_full(np.asarray(x, dtype=np.float64))
        if not np.all(np.isfinite(theta)):
            return (2, np.inf)
        try:
            return _candidate_rank(true_nll(theta), verification_fn(theta))
        except _SCORING_ERRORS:
            return (2, np.inf)

    ours, theirs = rank(local.x), rank(result.x)
    if ours[0] > theirs[0] or (
        ours[0] == theirs[0]
        and not ours[1] < theirs[1] - weight_sum * _WARM_START_NLL_TOL
    ):
        return result
    out = OptimizeResult(result)
    out.x = local.x
    out.raw_status = getattr(result, "raw_status", getattr(result, "status", None))
    out.raw_success = bool(getattr(result, "raw_success", result.success))
    staged = hasattr(result, "raw_status")
    head = str(result.message) if staged else f"trust-constr: {result.message}"
    out.message = f"{head}; replaced by the polished warm start."
    return out


def _polish_stage(polished: PolishResult) -> str:
    """The polish's stage text in a solver message."""
    rows = f"{polished.working.size} working inequality rows"
    if polished.kink_working.size:
        rows += f", {polished.kink_working.size} kink rows"
    name = "active-set polish"
    return f"{name} ({polished.n_iter} iterations, {rows}: {polished.reason})"


type _Coordinates = Callable[[NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True)
class _AttemptContext:
    """What finishing an attempt needs from its fit and run (#298).

    Built once per run by each SciPy path from its problem and run, after
    the path's own coordinate handling: the shift path eliminates the
    ``fixed_params`` pins from the solver's vector and converts support
    rows to sparse form; the interaction path solves on full θ.

    Attributes
    ----------
    solver:
        ``"slsqp"`` or ``"trust-constr"``, as the stage messages name it.
    polish, max_iter, tol:
        The resolved configuration's ``polish``, ``max_iter`` and ``tol``.
    objective, jac, constraints:
        The solver objective (``F``, centred), ``minimize``'s ``jac`` and the
        constraints, all in solver coordinates, as the attempt ran on them.
        The SLSQP refinement reuses them.
    to_full, to_free:
        Solver vector to full θ with the pins exact, and back; identity on
        the interaction path.
    true_nll, verify:
        The original NLL and the library gate, on full θ.
    weight_sum:
        The total weight ``W`` of the polish allowance (ADR 0008).
    polish_problem:
        ADR 0012's active-set polish problem on full θ (pins as equality
        rows), on trust-constr with ``polish``; else ``None``.
    kink_problem:
        The kink-aware polish problem of a Laplace kink fit with
        ``polish`` (ADR 0008, amendment of 2026-12-08); else ``None``.
    support_rows:
        Whether the fit has observation-wise exponential support rows.
    warm_start:
        The caller's full-θ start on a trust-constr fit with
        ``theta_start`` (ADR 0012, Decision 10); else ``None``.
    """

    solver: str
    polish: bool
    max_iter: int
    tol: float
    objective: Callable[[NDArray[np.float64]], Any]
    jac: bool | None
    constraints: Any
    to_full: _Coordinates
    to_free: _Coordinates
    true_nll: Callable[[NDArray[np.float64]], float]
    verify: Callable[[NDArray[np.float64]], Verification]
    weight_sum: float
    polish_problem: PolishProblem | None
    kink_problem: PolishProblem | None
    support_rows: bool
    warm_start: NDArray[np.float64] | None = None


def finish_attempt(
    raw: Any, start: NDArray[np.float64], ctx: _AttemptContext
) -> OptimizeResult:
    """The attempt's candidate: what the restart ranking judges.

    Parameters
    ----------
    raw : OptimizeResult
        ``minimize``'s result for the attempt, in solver coordinates.
    start : NDArray of float64
        The attempt's full-θ start.
    ctx : _AttemptContext
        The fit and run the attempt belongs to.

    Returns
    -------
    OptimizeResult
        ``raw`` itself or a finished copy, in solver coordinates. A finished
        candidate names each stage in ``message`` and keeps the raw
        ``status`` and ``success`` as ``raw_status`` and ``raw_success``.

    Notes
    -----
    The routing of ADR 0008 and ADR 0012. Let *refinable* be
    ``not _refinement_skips(raw)``: ``polish`` on, a raw success, ``max_iter``
    budget left and at most 1000 constraint rows.

    1. A Laplace kink fit (``kink_problem``, both solvers): the SLSQP
       refinement where refinable, then the kink-aware polish from its
       result. Where the plain polish would not run (below), only a
       candidate that holds a kink row is offered.
    2. A trust-constr fit with ``polish_problem``: the plain polish runs on
       support-row fits always and otherwise where not refinable
       (Decision 6). When it proposes no accepted candidate, the SLSQP
       refinement is the fallback (ADR 0012, amended).
    3. Every other attempt: the SLSQP refinement where refinable, else
       ``raw``.

    On a trust-constr fit with a caller's start (``warm_start``) the
    attempt from that start then competes with the polished start itself
    (:func:`_warm_start_competes`).
    """
    candidate = _finish_raw(raw, ctx)
    if ctx.warm_start is None or not np.array_equal(start, ctx.warm_start):
        return candidate
    return _warm_start_competes(
        candidate,
        start,
        ctx.polish_problem if ctx.kink_problem is None else ctx.kink_problem,
        true_nll=ctx.true_nll,
        verification_fn=ctx.verify,
        weight_sum=ctx.weight_sum,
        to_full=ctx.to_full,
        to_free=ctx.to_free,
    )


def _refine(result: Any, ctx: _AttemptContext) -> Any:
    """:func:`_scipy_polish` in ``ctx``'s solver coordinates."""
    return _scipy_polish(
        result,
        ctx.objective,
        lambda t: ctx.true_nll(ctx.to_full(t)),
        ctx.constraints,
        ctx.jac,
        lambda t: ctx.verify(ctx.to_full(t)),
        solver=ctx.solver,
        polish=ctx.polish,
        max_iter=ctx.max_iter,
        tol=ctx.tol,
    )


def _polish(
    result: Any, problem: PolishProblem, ctx: _AttemptContext, **kw: bool
) -> Any:
    """:func:`_polish_scipy_attempt` on ``problem`` in ``ctx``'s coordinates."""
    return _polish_scipy_attempt(
        result,
        problem,
        solver=ctx.solver,
        true_nll=ctx.true_nll,
        verification_fn=ctx.verify,
        weight_sum=ctx.weight_sum,
        to_full=ctx.to_full,
        to_free=ctx.to_free,
        **kw,
    )


def _finish_raw(raw: Any, ctx: _AttemptContext) -> Any:
    """Steps 1–3 of :func:`finish_attempt`'s Notes."""
    plain_polish = ctx.polish_problem is not None and (
        ctx.support_rows
        or _refinement_skips(
            raw, ctx.constraints, polish=ctx.polish, max_iter=ctx.max_iter
        )
    )
    if ctx.kink_problem is not None:
        return _polish(
            _refine(raw, ctx),
            ctx.kink_problem,
            ctx,
            require_kink_rows=not plain_polish,
        )
    if plain_polish and ctx.polish_problem is not None:
        polished = _polish(raw, ctx.polish_problem, ctx)
        if polished is not raw:
            return polished
    return _refine(raw, ctx)
