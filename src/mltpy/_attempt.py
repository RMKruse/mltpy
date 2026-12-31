"""What happens to one attempt after its solver returns (#298, #328).

An *attempt* is one solver run from one start. Its raw result is finished
here on every solver: auglag's active-set polish (ADR 0008); on the SciPy
solvers (SLSQP and trust-constr) the SLSQP refinement, the active-set polish
(ADR 0012), the kink-aware polish (ADR 0008, amendment of 2026-12-08), or
nothing; and on trust-constr a caller's warm start competes with it (ADR 0012,
Decision 10). What is returned is the *attempt's candidate*
(:class:`Candidate`), the point the restart ranking judges
(:func:`score_candidate`). The polish and the ranking are called from this
module only.

The solvers themselves are the pair a run holds (:class:`Solvers`, #329), the
real ones unless a test scripted them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.linalg import LinAlgError
from numpy.typing import NDArray
from scipy.optimize import (
    LinearConstraint,
    NonlinearConstraint,
    minimize,
)
from scipy.sparse import issparse

from mltpy._auglag import AugLagResult, auglag_minimize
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

type Solver = Literal["auglag", "slsqp", "trust-constr"]
type _Coordinates = Callable[[NDArray[np.float64]], NDArray[np.float64]]


# ---------------------------------------------------------------------------
# The solvers a fit calls
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Solvers:
    """The two optimisers a fit calls: the adapter tests replace (#329).

    Production code calls a solver only through the pair its run holds, which
    is :data:`REAL_SOLVERS` unless a test opened :func:`using_solvers`. Never
    part of the public API or of ``OptimizerConfig``.

    Attributes
    ----------
    minimize:
        :func:`scipy.optimize.minimize`'s signature: SLSQP and trust-constr
        attempts and the SLSQP refinement. ``Any`` because ``OptimizeResult``'s
        fields have no static types.
    auglag:
        :func:`~mltpy._auglag.auglag_minimize`'s signature.
    """

    minimize: Callable[..., Any]
    auglag: Callable[..., AugLagResult]


REAL_SOLVERS = Solvers(minimize=minimize, auglag=auglag_minimize)

# Set by tests only. A ``ContextVar``, so concurrent fits in other threads keep
# the real solvers.
_solvers_holder: ContextVar[Solvers | None] = ContextVar(
    "_solvers_holder", default=None
)


@contextmanager
def using_solvers(solvers: Solvers) -> Iterator[None]:
    """Give every run built inside the block ``solvers``; the innermost wins.

    The holder is reset on exit, also on an exception. A run reads it once,
    when it is built (:func:`solvers_in_use`).
    """
    token = _solvers_holder.set(solvers)
    try:
        yield
    finally:
        _solvers_holder.reset(token)


def solvers_in_use() -> Solvers:
    """The innermost :func:`using_solvers` pair, else :data:`REAL_SOLVERS`.

    Read only where a run is built (``optimizer._Run``).
    """
    solvers = _solvers_holder.get()
    return REAL_SOLVERS if solvers is None else solvers


# ---------------------------------------------------------------------------
# The candidate and its ranking
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Candidate:
    """The point one attempt offers the restart ranking, on any solver (#328).

    Attributes
    ----------
    theta:
        The point in full θ, with the pins the solver eliminated exact.
    solver:
        The attempt's solver; ``None`` for the pinned point of a fit that ran
        no solver.
    raw_message, raw_success, raw_status:
        What the solver itself reported, whatever stage moved θ afterwards.
        ``raw_status`` is SciPy's termination code, ``None`` on auglag.
        Without a solver both are ``None``.
    n_iter:
        Iterations of the attempt: auglag's inner iterations, or SciPy's with
        the SLSQP refinement's, accepted or not.
    stages:
        The text of each stage that moved θ, in order; empty on a raw point.
    auglag:
        auglag's diagnostics at ``theta`` (re-evaluated where the polish moved
        it); ``None`` on the other solvers.
    """

    theta: NDArray[np.float64]
    solver: Solver | None
    raw_message: str
    raw_success: bool | None
    raw_status: int | None = None
    n_iter: int = 0
    stages: tuple[str, ...] = ()
    auglag: AugLagResult | None = None

    @property
    def message(self) -> str:
        """The raw message, or the solver, the raw message and every stage."""
        if not self.stages:
            return self.raw_message
        return "; ".join((f"{self.solver}: {self.raw_message}", *self.stages))

    def moved(
        self,
        theta: NDArray[np.float64],
        stage: str,
        *,
        auglag: AugLagResult | None,
    ) -> Candidate:
        """This attempt's candidate after ``stage`` moved it to ``theta``.

        ``auglag`` is auglag's diagnostics at the new ``theta`` (``None`` on
        SciPy); the old ones describe the old point, so they are never kept.
        """
        return replace(self, theta=theta, stages=(*self.stages, stage), auglag=auglag)


class CertificateClass(IntEnum):
    """How far a point is certified, best first: the ranking's first key."""

    VERIFIED = 0
    """Verified by the library gate."""
    UNVERIFIED = 1
    """Finite original NLL and feasible, but rejected or inconclusive."""
    UNUSABLE = 2
    """No finite original NLL, or infeasible."""


@dataclass(frozen=True, order=True)
class CandidateRank:
    """A point's place in the restart ranking (#333).

    Ranks order by certificate class, then by original NLL; the smaller rank
    is the better one. Equal ranks do not beat each other, so a caller that
    replaces its best only by a strictly smaller rank keeps the earlier
    candidate. The field order is the ranking: do not change it.

    Attributes
    ----------
    certificate_class:
        Verified, unverified or unusable.
    nll:
        The original NLL; ``inf`` on an unusable point.
    """

    certificate_class: CertificateClass
    nll: float

    @property
    def verified(self) -> bool:
        """Whether the library gate verified the point."""
        return self.certificate_class is CertificateClass.VERIFIED

    @property
    def usable(self) -> bool:
        """Whether the point may be selected: a finite NLL, and feasible."""
        return self.certificate_class is not CertificateClass.UNUSABLE


# The rank of every unusable point.
UNUSABLE = CandidateRank(CertificateClass.UNUSABLE, np.inf)

# Errors that make a candidate unscorable: the ranking then treats the point
# as unusable.
_SCORING_ERRORS = (InfeasibleParameterError, FloatingPointError, LinAlgError)


def _candidate_rank(nll: float, evidence: Verification) -> CandidateRank:
    """Order verified, finite feasible, then unusable candidates by original NLL."""
    if not np.isfinite(nll) or not evidence.get("primal_violation", np.inf) <= 1e-8:
        return UNUSABLE
    if evidence["verdict"] == "verified":
        return CandidateRank(CertificateClass.VERIFIED, nll)
    return CandidateRank(CertificateClass.UNVERIFIED, nll)


def score_candidate(
    theta: NDArray[np.float64],
    true_nll: Callable[[NDArray[np.float64]], float],
    gate: Callable[[NDArray[np.float64]], Verification],
) -> tuple[CandidateRank, Verification]:
    """Rank a point of the fit, and the gate's evidence for it.

    The rank is :func:`_candidate_rank`'s. A point whose NLL or gate
    evaluation fails is unusable, and its evidence is a rejection that carries
    the error's text.
    """
    try:
        nll = float(true_nll(theta))
        evidence = gate(theta)
    except _SCORING_ERRORS as exc:
        return UNUSABLE, {"verdict": "rejected", "reason": str(exc)}
    return _candidate_rank(nll, evidence), evidence


def outranks(
    nll: float, evidence: Verification, other_nll: float, other: Verification
) -> bool:
    """Whether one judged point ranks strictly before another; a tie does not."""
    return _candidate_rank(nll, evidence) < _candidate_rank(other_nll, other)


# ---------------------------------------------------------------------------
# What an attempt is finished with
# ---------------------------------------------------------------------------


def _identity(theta: NDArray[np.float64]) -> NDArray[np.float64]:
    return theta


@dataclass(frozen=True, kw_only=True)
class _AttemptContext:
    """What finishing an attempt needs from its fit and run (#298, #328).

    Built once per run by each solver path from its problem and run:
    :class:`_AuglagContext` on auglag, :class:`_ScipyContext` on SLSQP and
    trust-constr.

    Attributes
    ----------
    solver:
        The attempt's solver, as the stage messages name it.
    true_nll, gate:
        The original NLL and the library gate, on full θ.
    weight_sum:
        The total weight ``W`` of the polish allowance (ADR 0008).
    polish_problem:
        The active-set polish problem on full θ (pins as equality rows), on
        auglag and trust-constr with ``polish``; else ``None``.
    kink_problem:
        The kink-aware polish problem of a Laplace kink fit with
        ``polish`` (ADR 0008, amendment of 2026-12-08); else ``None``.
    to_full, to_free:
        Solver vector to full θ with the pins exact, and back; the identity
        wherever the solver works on full θ (auglag, the interaction path).
    polishes_unusable:
        Whether an unusable raw point is polished too. If so, the raw point is
        scored only once a converged polish has moved it.
    """

    polishes_unusable: ClassVar[bool] = False

    solver: Solver
    true_nll: Callable[[NDArray[np.float64]], float]
    gate: Callable[[NDArray[np.float64]], Verification]
    weight_sum: float
    polish_problem: PolishProblem | None
    kink_problem: PolishProblem | None
    to_full: _Coordinates = _identity
    to_free: _Coordinates = _identity

    @property
    def effective_polish(self) -> PolishProblem | None:
        """The kink-aware problem where the fit has one, else the plain one."""
        return self.polish_problem if self.kink_problem is None else self.kink_problem

    def score(self, theta: NDArray[np.float64]) -> CandidateRank:
        """:func:`score_candidate`'s rank of ``theta``."""
        return score_candidate(theta, self.true_nll, self.gate)[0]

    def diagnostics_at(
        self, theta: NDArray[np.float64], candidate: Candidate, polished: PolishResult
    ) -> AugLagResult | None:
        """auglag's diagnostics at the θ a polish moved ``candidate`` to.

        ``None`` where the solver has none.
        """
        return None


@dataclass(frozen=True, kw_only=True)
class _AuglagContext(_AttemptContext):
    """An auglag run's attempts (ADR 0008).

    An unusable raw point is polished: it ranks as unusable, so a usable
    polish replaces it (#228).

    Attributes
    ----------
    reevaluate:
        ``(θ, result) ↦ result`` with its diagnostics recomputed at θ, in the
        coordinates the attempts are solved in.
    """

    polishes_unusable: ClassVar[bool] = True

    reevaluate: Callable[[NDArray[np.float64], AugLagResult], AugLagResult]

    def diagnostics_at(
        self, theta: NDArray[np.float64], candidate: Candidate, polished: PolishResult
    ) -> AugLagResult | None:
        """Re-evaluated at ``theta`` with the polish's multipliers in force."""
        raw = candidate.auglag
        return None if raw is None else self.reevaluate(theta, _seeded(raw, polished))


@dataclass(frozen=True, kw_only=True)
class _ScipyContext(_AttemptContext):
    """An SLSQP or trust-constr run's attempts (ADR 0012).

    Built after the path's own coordinate handling: the shift path eliminates
    the ``fixed_params`` pins from the solver's vector and converts support
    rows to sparse form; the interaction path solves on full θ.

    Attributes
    ----------
    polish, max_iter, tol:
        The resolved configuration's ``polish``, ``max_iter`` and ``tol``.
    objective, jac, constraints:
        The solver objective (``F``, centred), ``minimize``'s ``jac`` and the
        constraints, all in solver coordinates, as the attempt ran on them.
        The SLSQP refinement reuses them.
    support_rows:
        Whether the fit has observation-wise exponential support rows.
    solvers:
        The run's solvers, which the SLSQP refinement calls too (#329).
    warm_start:
        The caller's full-θ start on a trust-constr fit with
        ``theta_start`` (ADR 0012, Decision 10); else ``None``.
    """

    polish: bool
    max_iter: int
    tol: float
    objective: Callable[[NDArray[np.float64]], Any]
    jac: bool | None
    constraints: Any
    support_rows: bool
    solvers: Solvers
    warm_start: NDArray[np.float64] | None = None


# ---------------------------------------------------------------------------
# The SciPy call
# ---------------------------------------------------------------------------

# The message of numpy's ``asarray_chkfinite``, which SciPy's linear algebra
# runs on every operand. It has no error class of its own.
_NONFINITE_OPERAND = "array must not contain infs or NaNs"


def _minimize(*args: Any, solvers: Solvers, **kwargs: Any) -> Any:
    """``solvers.minimize``, with a breakdown as a failed attempt.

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
        return solvers.minimize(*args, **kwargs)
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


# ---------------------------------------------------------------------------
# The stages
# ---------------------------------------------------------------------------


def _refinement_skips(candidate: Candidate, ctx: _ScipyContext) -> bool:
    """Whether :func:`_refine` leaves this raw attempt unrefined.

    The SLSQP refinement skips an attempt when ``polish`` is off, on
    a raw failure (such as ``maxiter``), when no ``max_iter`` budget is
    left, and above 1000 constraint rows. This is the single source for
    that rule: on trust-constr fits without support rows the active-set
    polish runs on exactly these attempts (ADR 0012, Decision 6), so the
    two cannot drift apart.
    """
    if not (ctx.polish and candidate.raw_success):
        return True
    if ctx.max_iter - candidate.n_iter <= 0:
        return True
    x = ctx.to_free(candidate.theta)
    # shortcut: cap dense polishing at 1000 rows; use sparse polishing above that.
    n_rows = sum(
        np.size(c["fun"](x))
        if isinstance(c, dict)
        else c.A.shape[0]
        if isinstance(c, LinearConstraint)
        else np.size(c.fun(x))
        for c in ctx.constraints
    )
    return bool(n_rows > 1000)


def _refine(candidate: Candidate, ctx: _ScipyContext) -> Candidate:
    """SLSQP refinement within the original attempt's remaining budget.

    Returns ``candidate`` unrefined wherever :func:`_refinement_skips` holds.
    The refined point replaces the raw one unless it ranks behind it. The
    refinement's iterations count whether or not its point is accepted, and
    its own raw status does not matter.
    """
    if _refinement_skips(candidate, ctx):
        return candidate
    remaining = ctx.max_iter - candidate.n_iter
    try:
        before = ctx.true_nll(candidate.theta)
        if not np.isfinite(before):
            return candidate
        constraints = []
        for constraint in ctx.constraints:
            if isinstance(constraint, NonlinearConstraint):

                def dense_jac(
                    t: NDArray[np.float64], _jac: Any = constraint.jac
                ) -> Any:
                    J = _jac(t)
                    return J.toarray() if issparse(J) else J

                constraint = NonlinearConstraint(
                    constraint.fun, constraint.lb, constraint.ub, jac=dense_jac
                )
            constraints.append(constraint)
        refined = _minimize(
            ctx.objective,
            ctx.to_free(candidate.theta),
            method="slsqp",
            jac=ctx.jac,
            constraints=constraints,
            options={"ftol": ctx.tol, "maxiter": remaining},
            solvers=ctx.solvers,
        )
        candidate = replace(candidate, n_iter=candidate.n_iter + int(refined.nit))
        theta = ctx.to_full(refined.x)
        # Not ``ctx.score``: an error at either point keeps the raw point, where
        # a score would rank an unscorable raw point as unusable.
        rank = _candidate_rank(ctx.true_nll(theta), ctx.gate(theta))
        if not rank.usable or rank > _candidate_rank(before, ctx.gate(candidate.theta)):
            return candidate
        return candidate.moved(theta, f"SLSQP polish: {refined.message}", auglag=None)
    except (InfeasibleParameterError, LinAlgError):
        return candidate


def _polish_competes(
    before: CandidateRank,
    theta_polished: NDArray[np.float64],
    nll_allowance: float,
    ctx: _AttemptContext,
) -> bool:
    """Whether a converged polish replaces its attempt's raw point.

    ADR 0008, Decision 3, on every solver that polishes on the active set.
    ``before`` is the raw point's rank. A polished θ in a better class
    (verified over finite and feasible) wins, and an unusable, unscorable or
    worse-class one never does. Within one class its original NLL may exceed
    the raw point's by at most ``nll_allowance``.
    """
    rank = ctx.score(theta_polished)
    if not rank.usable or rank.certificate_class > before.certificate_class:
        return False
    return not (
        rank.certificate_class == before.certificate_class
        and rank.nll > before.nll + nll_allowance
    )


def _polish(
    candidate: Candidate,
    problem: PolishProblem,
    ctx: _AttemptContext,
    *,
    require_kink_rows: bool = False,
) -> Candidate:
    """Polish one attempt on its active set (ADR 0008, ADR 0012).

    Returns ``candidate`` itself when the polish proposes no accepted
    candidate: it fails numerically, does not converge, does not move θ, or
    loses. Only a polish whose Newton iteration converged proposes one: its
    last full Newton step was negligible and its multiplier signs hold. An
    iteration-limit or line-search exit can still pass the first-order gate
    in a nearly flat valley far from any minimiser, so it is never offered.

    The polished θ competes with the attempt's point under
    :func:`_polish_competes` with the allowance ``W·(price + 1e-12)``: the
    first-order price of moving the point's working rows exactly onto their
    boundaries, plus round-off. Both terms are differences, so the allowance
    does not depend on an objective constant (ADR 0006). An accepted polish
    keeps the raw status and success, and its stage text joins the message.

    A nonfinite θ gives the polish no start on any solver. On SciPy an
    unusable point (infeasible, or an undefined NLL) is not polished either
    (ADR 0012, Decision 3). On auglag it is (ADR 0008, #228): the context's
    ``polishes_unusable`` says which.

    ``problem`` is in full-θ coordinates, with the pins the SciPy route
    eliminates as equality rows; ``ctx.to_free`` and ``ctx.to_full`` restore
    those pins exactly. On auglag the accepted point's diagnostics are
    re-evaluated with the polish's multipliers in force (the context's
    ``diagnostics_at``).

    On a Laplace kink fit the problem is the kink-aware one (ADR 0008,
    amendment of 2026-12-08, Decision 4). ``require_kink_rows`` marks an
    attempt the plain polish would not run on; there a polish that settles
    with no kink row in its working set is the plain polish, and it proposes
    no candidate (the amendment's development record).
    """
    if not np.all(np.isfinite(candidate.theta)):
        return candidate
    before: CandidateRank | None = None
    if not ctx.polishes_unusable:
        before = ctx.score(candidate.theta)
        if not before.usable:
            return candidate
    try:
        polished = active_set_polish(problem, candidate.theta)
    except (InfeasibleParameterError, LinAlgError):
        return candidate
    if not polished.converged:
        return candidate
    if require_kink_rows and polished.kink_working.size == 0:
        return candidate
    theta = ctx.to_full(ctx.to_free(polished.theta))
    if np.array_equal(theta, candidate.theta):
        return candidate
    if before is None:
        before = ctx.score(candidate.theta)
    allowance = ctx.weight_sum * (polished.price + _POLISH_NLL_TOL)
    if not _polish_competes(before, theta, allowance, ctx):
        return candidate
    step = float(np.max(np.abs(theta - candidate.theta)))
    stage = f"{_polish_stage(polished)} moved θ by {step:.2e} (max abs)"
    diagnostics = ctx.diagnostics_at(theta, candidate, polished)
    if diagnostics is not None:
        stage += f"; KKT residual at the polished θ {diagnostics.kkt_residual:.2e}"
    return candidate.moved(theta, f"{stage}.", auglag=diagnostics)


def _seeded(result: AugLagResult, polished: PolishResult) -> AugLagResult:
    """``result`` with the polish's multipliers in force.

    They refer to the same rows as auglag's (inequality rows, then the
    nonlinear block; equality rows), so the diagnostics at the polished θ are
    evaluated with them rather than with auglag's estimates from its own, less
    stationary, end point. Multipliers of another shape leave ``result`` as is.
    """
    if result.mu_ineq.size < polished.working.size or (
        result.lambda_eq.size != polished.multipliers_eq.size
    ):
        return result
    mu = np.zeros_like(result.mu_ineq)
    mu[polished.working] = polished.multipliers_ineq
    return replace(result, mu_ineq=mu, lambda_eq=polished.multipliers_eq.copy())


def _polish_stage(polished: PolishResult) -> str:
    """The polish's stage text in a solver message."""
    rows = f"{polished.working.size} working inequality rows"
    if polished.kink_working.size:
        rows += f", {polished.kink_working.size} kink rows"
    name = "active-set polish"
    return f"{name} ({polished.n_iter} iterations, {rows}: {polished.reason})"


def _warm_start_competes(
    candidate: Candidate, start: NDArray[np.float64], ctx: _ScipyContext
) -> Candidate:
    """Let a caller's warm start compete with trust-constr's point (#280).

    trust-constr does not keep a warm start: SciPy starts every slack at
    ``max(-1.5·c, 1)``, so at a start with active rows (``c = 0``) its barrier
    problem begins infeasible by 1 per active row, and restoring that moves θ
    by several units, into another basin where the likelihood has one. So the
    start itself, polished on its active set where ``ctx`` has a polish
    problem (ADR 0008), competes as a local candidate (ADR 0012, Decision 10).

    It replaces ``candidate`` when it is in a better class, or in the same
    class with an original NLL lower by more than ``_WARM_START_NLL_TOL`` per
    unit weight, so refits that stay in the basin are returned bit for bit.
    The raw status stays trust-constr's, and the message names the stage.
    """
    local = replace(candidate, theta=ctx.to_full(ctx.to_free(start)))
    if ctx.effective_polish is not None:
        local = _polish(local, ctx.effective_polish, ctx)

    def rank(theta: NDArray[np.float64]) -> CandidateRank:
        return ctx.score(theta) if np.all(np.isfinite(theta)) else UNUSABLE

    ours, theirs = rank(local.theta), rank(candidate.theta)
    if ours.certificate_class > theirs.certificate_class or (
        ours.certificate_class == theirs.certificate_class
        and not ours.nll < theirs.nll - ctx.weight_sum * _WARM_START_NLL_TOL
    ):
        return candidate
    return candidate.moved(
        local.theta, "replaced by the polished warm start.", auglag=None
    )


# ---------------------------------------------------------------------------
# Finishing an attempt
# ---------------------------------------------------------------------------


def finish_attempt(
    raw: Any, start: NDArray[np.float64], ctx: _AuglagContext | _ScipyContext
) -> Candidate:
    """The attempt's candidate: what the restart ranking judges.

    Parameters
    ----------
    raw : AugLagResult or OptimizeResult
        The solver's result for the attempt: auglag's, in full θ, with an
        :class:`_AuglagContext`; ``minimize``'s, in solver coordinates, with a
        :class:`_ScipyContext`. It is not changed. Typed ``Any`` because
        ``OptimizeResult``'s fields have no static types.
    start : NDArray of float64
        The attempt's full-θ start.
    ctx : _AuglagContext or _ScipyContext
        The fit and run the attempt belongs to.

    Returns
    -------
    Candidate
        The raw point or a finished one, in full θ. A finished candidate
        names each stage in ``message`` and keeps the raw status and success.

    Notes
    -----
    The routing of ADR 0008 and ADR 0012. Every auglag attempt gets the
    active-set polish where the run has one (``polish`` on): the kink-aware
    one on a Laplace kink fit, else the plain one (#228).

    On the SciPy solvers, let *refinable* be ``not _refinement_skips(raw)``:
    ``polish`` on, a raw success, ``max_iter`` budget left and at most 1000
    constraint rows.

    1. A Laplace kink fit (``kink_problem``, both solvers): the SLSQP
       refinement where refinable, then the kink-aware polish from its
       result. Where the plain polish would not run (below), only a
       candidate that holds a kink row is offered.
    2. A trust-constr fit with ``polish_problem``: the plain polish runs on
       support-row fits always and otherwise where not refinable
       (Decision 6). When it proposes no accepted candidate, the SLSQP
       refinement is the fallback (ADR 0012, amended): from a point whose
       rows all sit well off their boundary the local Newton polish can stall
       where a fresh SLSQP solve still converges.
    3. Every other attempt: the SLSQP refinement where refinable, else
       the raw point.

    On a trust-constr fit with a caller's start (``warm_start``) the
    attempt from that start then competes with the polished start itself
    (:func:`_warm_start_competes`).
    """
    if isinstance(ctx, _AuglagContext):
        candidate = Candidate(
            theta=raw.theta,
            solver=ctx.solver,
            raw_message=str(raw.message),
            raw_success=bool(raw.converged),
            n_iter=raw.n_inner_iter,
            auglag=raw,
        )
        problem = ctx.effective_polish
        return candidate if problem is None else _polish(candidate, problem, ctx)
    candidate = _finish_scipy(
        Candidate(
            theta=ctx.to_full(np.asarray(raw.x, dtype=np.float64)),
            solver=ctx.solver,
            raw_message=str(raw.message),
            raw_success=bool(raw.success),
            raw_status=getattr(raw, "status", None),
            n_iter=int(getattr(raw, "nit", 0)),
        ),
        ctx,
    )
    if ctx.warm_start is None or not np.array_equal(start, ctx.warm_start):
        return candidate
    return _warm_start_competes(candidate, start, ctx)


def _finish_scipy(raw: Candidate, ctx: _ScipyContext) -> Candidate:
    """Steps 1–3 of :func:`finish_attempt`'s Notes."""
    plain_polish = ctx.polish_problem is not None and (
        ctx.support_rows or _refinement_skips(raw, ctx)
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
