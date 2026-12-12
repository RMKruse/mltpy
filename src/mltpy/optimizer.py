"""Optimisation wrapper for conditional transformation models.

The likelihood and the constraints live in :mod:`mltpy.likelihood` and
:mod:`mltpy.constraints`; this module chooses starts, runs the solvers on
them and verifies what they return.

One fit runs one solver (``OptimizerConfig.solver``) from its exploration
starts, then failure retries if none verifies; there is no solver cascade
like R's ``mltoptim()``. Failure retries are the analogue of the ``maxtry``
restarts R ``mlt`` had before 1.7-0. The package start is R's data-driven
start (``mlt:::.mlt_start``) for truncated fits whose positive-weight
responses are exact (ADR 0013) and the linear start otherwise.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal, cast

import numpy as np
from numpy.linalg import LinAlgError
from numpy.typing import NDArray
from scipy.optimize import (
    LinearConstraint,
    NonlinearConstraint,
    OptimizeResult,
    linprog,
    lsq_linear,
    minimize,
)
from scipy.sparse import csr_matrix, issparse

from mltpy._auglag import (
    AugLagOptions,
    AugLagResult,
    _objective_center,
    auglag_minimize,
    auglag_reevaluate,
)
from mltpy._convergence import (
    KinkGate,
    KinkPoint,
    Verification,
    kink_point,
    primal_violation,
    verify,
    verify_kink,
)
from mltpy._kink import LaplaceKinkRows, laplace_kink_rows
from mltpy._polish import PolishProblem, PolishResult, active_set_polish
from mltpy.basis import (
    BernsteinBasis,
    InteractionBasis,
    OrdinalBasis,
    _bernstein_design_holder,
)
from mltpy.constraints import (
    ConstraintMatrices,
    MonotonicityConstraint,
    ScaledSupportConstraint,
    _scaled_support_is_nonlinear,
    build_constraint_matrices,
    build_constraint_matrices_interaction,
    build_constraints,
    fixed_only_rows,
)
from mltpy.likelihood import (
    _LAPLACE_SMOOTH_OPS,
    BaseDistribution,
    DistOps,
    InfeasibleParameterError,
    _CensoredDesign,
    _get_dist,
    _hessian_from_dist,
    _hessian_interaction,
    _interaction_nll,
    _interaction_nll_and_grad,
    _InteractionDesign,
    _negative_log_likelihood_from_dist,
    _validate_likelihood_input,
    _validate_nonempty,
    _validate_weights_offset,
)
from mltpy.variables import CensoredData, CensoringType

# Objective value returned for an infeasible θ (non-finite log-likelihood,
# typically h' ≤ 0 after a trial step leaves the monotone cone).  Finite so
# that line searches (SLSQP, L-BFGS-B inside auglag) can backtrack from it; an
# ``inf`` value stalls L-BFGS-B's line search (issue #134).  Paired with the
# subgradient of the monotonicity-violation penalty — see ``_make_objective``
# and ``_optimize_interaction``.
#
# Valid solver values are F minus its first valid evaluation, so additive
# constants and uniform weight multipliers cannot change this recovery signal.
# It is never a likelihood: _restart_loop re-scores the original NLL (ADR 0006).
_INFEASIBLE_NLL = 1e10

# Round-off allowance, per unit weight, when a polished candidate's original NLL
# is compared with the raw attempt's (ADR 0008). Far below the 1e-4 per unit
# weight at which verified objectives count as distinct.
_POLISH_NLL_TOL = 1e-12

# Initial barrier of every trust-constr attempt with the exact objective
# Hessian, on F's scale and independent of ``tol`` (ADR 0012, Decision 1).
# Empirical: the smallest tested value at which no frozen feasible start of
# the #210 corpus loses feasibility.
_TRUST_CONSTR_BARRIER = 1e-6

# How far, per unit weight, the polished warm start must beat trust-constr's
# point in original NLL to replace it within one certificate class (ADR 0012,
# Decision 10). Points of one basin agree to about 1e-12 per unit weight, and
# the basin losses of #280 start at 5e-5.
_WARM_START_NLL_TOL = 1e-8


# ---------------------------------------------------------------------------
# Configuration and result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class OptimizerConfig:
    """Settings for the optimisation run.

    Parameters
    ----------
    solver:
        ``"auglag"`` (default), ``"slsqp"``, or ``"trust-constr"``.  Auglag is
        the PHR augmented Lagrangian (matches R ``mlt`` / ``alabama::auglag``
        and gives the best parity with the reference implementation).  SLSQP
        and trust-constr remain opt-in alternatives — SLSQP is faster on
        easy problems, trust-constr handles ill-conditioned ones better.
    max_iter:
        Maximum number of iterations per SciPy attempt, including the SLSQP
        refinement (see ``polish``).
    tol:
        Convergence tolerance.  Mapped to ``ftol`` (SLSQP) or ``gtol``
        and ``xtol`` (trust-constr). Default ``1e-12``. It does not set
        trust-constr's initial barrier, which is ``1e-6`` on ``F`` whenever
        the exact Hessian is used (ADR 0012). All backends minimise
        ``F = NLL / sum(weights)``
        (``NLL / n`` without weights), with gradient and Hessian on that scale.
        SLSQP's ``ftol`` now applies to ``F``, rather than the historical
        ``n * F``; the same value can therefore stop at a less accurate point.
    max_restarts:
        Number of failure retries, analogous to ``maxtry`` in R's ``mlt()``.
        They run only when no exploration start (see ``search_budget``) yields
        a verified candidate. Only verified first-order convergence ends the
        retries early; raw success alone does not. Each retry perturbs the
        package start (the data-driven start where it is used) and projects
        it back to the feasible region.
    use_gradient:
        If ``True`` (default), the analytical gradient from
        :func:`~mltpy.likelihood.negative_log_likelihood` is passed to scipy.
        Set to ``False`` only for debugging.
    verbose:
        If ``True``, print a warning on each failed attempt.
    random_state:
        If an ``int``, seeds the RNG that draws the exploration starts and
        perturbs failure-retry starts, so repeated fits with the same config
        and data are bit-identical.
        If a :class:`numpy.random.Generator`, it is used directly.
        If ``None``, a fresh seed is drawn for each fit and recorded in
        :attr:`OptimizationResult.random_seed` for replay on the same platform.
        If ``"auto"`` (default), truncated fits (see ``search_budget``) use
        the fixed seed ``0``, so they are reproducible by default; every
        other fit draws a fresh seed, as with ``None``.
    auglag_options:
        :class:`~mltpy._auglag.AugLagOptions` controlling the PHR outer loop.
        Only consulted when ``solver="auglag"``; ignored otherwise.  ``None``
        (default) uses calibrated fit defaults: ``rho_init=0.1`` (``1`` for
        exponential interaction support rows), ``outer_tol=feas_tol=1e-10``,
        ``theta_tol=1e-12`` and inner ``gtol=1e-12``. Standalone
        :class:`AugLagOptions` defaults and explicitly supplied options retain
        their meanings. The inner solver is L-BFGS-B; alabama 2025.1.0 uses BFGS.
    lower:
        If not ``None``, fixes ``θ[0] = lower`` as an equality constraint
        (pins the lower-boundary Bernstein coefficient).  Honoured by every
        solver: passes through to :func:`~mltpy.constraints.build_constraints`
        for SLSQP/trust-constr and
        :func:`~mltpy.constraints.build_constraint_matrices` for auglag.
        θ[0] is then a *fixed coefficient* (ADR 0010): it is not estimated,
        so it has zero covariance, a ``[nan, nan]`` interval and no degree
        of freedom. With ``lower`` equal to a fixed basis coefficient θ[k],
        the coefficients between them are fixed too (see ``fixed_params``;
        ADR 0010, Decision 9). An :class:`~mltpy.basis.InteractionBasis`
        fit raises :class:`NotImplementedError` before fitting, on every
        solver, as for ``fixed_params``: pinning entries of ``vec_C(Θ)``
        needs its own design decision.
    upper:
        If not ``None``, fixes ``θ[n_params−1] = upper`` analogously, and
        makes it a fixed coefficient; ``lower = upper`` fixes every basis
        coefficient (Decision 9). Not supported with an
        :class:`~mltpy.basis.InteractionBasis` (see ``lower``).
    polish:
        If ``True`` (default), polish every auglag attempt, inside the
        attempt, by Newton's method on its active set (ADR 0008): the
        equality rows (``lower`` / ``upper``, ``fixed_params``) and the
        inequality rows within ``1e-6`` of their boundary are held exactly,
        and Newton runs in their null space with the Lagrangian Hessian. It
        stops when the next Newton step is negligible, not on a gradient
        tolerance. Only a converged polish is offered, and it competes with
        auglag's point under the restart ranking: a better verification
        class wins; within a class its original NLL may exceed auglag's by
        the first-order cost of moving auglag's active rows exactly onto
        their boundaries. The attempt's candidate, its raw point or its
        accepted polish, is what the failure-retry stop test, the restart
        ranking and :attr:`OptimizationResult.search` judge, so an attempt
        that only the polish verifies ends the failure retries.
        trust-constr fits with observation-wise exponential support rows
        (a covariate shift block, scaled support rows or an
        :class:`~mltpy.basis.InteractionBasis`) get the same polish
        inside each attempt whose point is finite and feasible, whatever
        the raw status, under the same candidate rule (ADR 0012).
        For SLSQP, the other trust-constr fits, and a support-row attempt
        whose polish proposes no accepted candidate, refine a raw success
        with a fresh SLSQP solve within the attempt's remaining ``max_iter``
        budget. Accept only a finite, feasible result with non-increasing
        original NLL. Iterations include rejected refinements; messages
        retain both solver stages on acceptance. Fits with more than 1000
        constraint rows skip the dense refinement. On trust-constr fits
        without support rows, an attempt this refinement skips (a raw
        failure such as ``maxiter``, no budget left, or more than 1000
        rows) gets the active-set polish instead, under the same candidate
        rule; an attempt it refines is not polished (ADR 0012, Decision 6).
        On a Laplace fit with a positive-weight exact row, every usable
        attempt of every solver, SLSQP included, gets a kink-aware polish,
        after any refinement. It can hold exact rows at ``h = 0``, where the
        ``|h|`` term has a kink, with a bounded multiplier for each (ADR
        0008, amendment of 2026-12-08).
    fixed_params:
        Optional ``{index: value}`` mapping that pins arbitrary entries of
        the full parameter vector ``[theta_b | beta | gamma]`` at the given
        values during optimisation.  Useful for profile likelihood, score
        tests, and nested-model fits.

        * ``solver="auglag"`` (issue #85) — each entry is appended as an
          equality row ``e_i · θ = value`` on the ``C_eq``/``d_eq`` block,
          stacked under any ``lower``/``upper`` rows, and the active-set
          polish (ADR 0008) holds it exactly (to auglag's KKT tolerance
          with ``polish=False``).  The equality row is reported
          on ``OptimizationResult.constraint_C_eq`` for diagnostics.
        * ``solver="slsqp"`` / ``"trust-constr"`` (issue #86) — the pinned
          indices are *eliminated* from the optimisation problem entirely:
          scipy sees the smaller free-subvector objective and constraint
          matrix sliced to the free columns.  The pin therefore holds to
          machine precision regardless of solver tolerance.  ``constraint_C_eq``
          is ``None`` on this path (no equality row exists).
        * :class:`~mltpy.basis.InteractionBasis` is not yet supported on
          any solver, nor are ``lower`` / ``upper`` —
          generalising to ``vec_C(Θ)`` indices needs an explicit ADR
          decision and raises :class:`NotImplementedError`.

        Each pinned entry is a *fixed coefficient* (ADR 0010) on every
        solver: the fitted model's ``vcov()`` conditions on it (zero row and
        column, ``standard_errors()`` 0), ``confint()`` gives ``[nan, nan]``
        for it, ``wald_test()`` refuses a row on fixed coefficients only, and
        ``n_free_params_``, ``aic()`` and ``bic()`` do not count it. A
        constraint row whose non-zeros all fall on fixed coefficients is a
        constant: it is checked at the fixed values and dropped from the
        problem on every solver (ADR 0010, Decision 7).

        A free basis coefficient between two fixed basis coefficients of
        equal value ``c`` (from ``fixed_params``, ``lower`` or ``upper``) is
        a fixed coefficient too: monotonicity forces it onto ``c``, so it is
        pinned there on every solver and treated as fixed in inference,
        without a warning (ADR 0010, Decision 9). This config is not
        modified.

        On an exponential fit with linear support rows
        (``h(lower|x_i) ≥ −offset_i``, ADR 0005; unscaled, or scaled with
        neither a shift block nor an offset) and at least one pin, a
        coefficient that the pins, monotonicity and the support rows force
        onto one value is fixed as well (ADR 0010, Decision 10). Its
        *feasible range*, the minimum and maximum of θ_j over those rows
        with the pins held, is found by HiGHS LP, two per free basis or
        shift coefficient. A range at most ``1e-8·max(1, |c|)`` wide pins
        the coefficient to ``c``: the nearest fixed basis neighbour to its
        right for a basis coefficient, the range's midpoint for β. For
        example, ``fixed_params={1: 0.0}`` forces θ[0] = 0 on an
        unconditional fit, and ``lower=0.0`` with covariates of both signs
        and no offset forces β = 0. The pin set then depends on the data,
        not only on this config.

        Scaled support rows ``θ_b[0]·exp(0.5·x_s,i·γ) + x_d,i·β ≥
        −offset_i`` (a shift block or an offset) are nonlinear; their linear
        relaxation in ``(θ_b[0], β, θ_b[0]·γ)`` for θ_b[0] ≤ 0 gives ranges
        that enclose the true ones, and the same rule forces coefficients
        on them (ADR 0010, Decision 12). There γ can be forced too, to the
        midpoint of its range, but only once θ[0] is fixed below 0. For
        example, with offset 0.2 and covariates (shift and scale) whose
        convex hull holds 0 in its interior, ``fixed_params={0: -0.2}``
        forces β = 0 and γ = 0.

        Indices outside ``[0, total_params)`` raise :class:`ValueError`.
    search_budget:
        Number of exploration starts, ``K ≥ 1``, all of which always run;
        there is no early stopping. Start 1 is the deterministic package
        start: the linear start, or the data-driven start on a truncated fit
        whose positive-weight responses are all exact (see Notes). With the
        linear start, starts ``k = 2, …, K`` are seeded perturbations at radii
        ``0.1, 0.1, 1, 1`` (repeating). With the data-driven start, start 2
        is the linear start and starts ``k = 3, …, K`` are perturbations of
        the data-driven start at radii ``0.1, 0.1, 1, 1`` (repeating).
        Perturbations apply to every free entry of θ and are projected onto
        every constraint. They draw from a child stream
        spawned from the seed, so failure retries are those of ``K = 1``. A
        start that no draw can make feasible within 100 draws is reported as
        not run; it is never replaced and never a candidate. Verified
        candidates win, then the lowest original NLL;
        :attr:`OptimizationResult.search` reports the search.
        ``1`` reproduces the single-start fit exactly. ``"auto"`` (default)
        is ``5`` for truncated fits and ``1`` otherwise. A fit is truncated
        when some row with positive weight has a finite truncation bound.
    solver_fallback:
        If ``True`` (default), an auglag fit with a walled row falls back to
        trust-constr when auglag's whole search (exploration starts and
        failure retries) yields no verified candidate (ADR 0016). A walled row
        is a positive-weight interval-censored or left-censored row of an
        exponential fit on the shift basis (not an
        :class:`~mltpy.basis.OrdinalBasis`): its likelihood is ``−inf`` or
        undefined just past the support rows, where auglag's inner solver can
        stall at its start. The fallback is the fit ``solver="trust-constr"``
        would run with this config, and its point competes with auglag's
        under the restart ranking. :attr:`OptimizationResult.solver` names
        the solver of the returned point. ``False`` measures auglag alone.
        Other solvers and fits ignore it.

    Notes
    -----
    **Truncated fits search by default** (ADR 0007). The truncation
    normaliser ``−log(F(h(b)) − F(h(a)))`` breaks the convexity that
    log-concave shift likelihoods otherwise have, and truncated fits have
    certified competing local minima. Their default is therefore a best-of-5
    search with a fixed seed. It is about five times as costly as one start,
    and it may return a different, better verified θ than earlier releases.
    No finite search proves a global optimum. When the verified candidates
    hold two or more distinct objective values, ``fit()`` emits
    :class:`~mltpy.model.CompetingSolutionsWarning`. Set
    ``search_budget=1`` for the single-start fit.

    **Truncated fits with exact responses start from the data.** Where the
    start decides the basin, mltpy follows R (ADR 0013): the package start of
    a truncated fit whose positive-weight responses are all exact is R's
    data-driven start ``mlt:::.mlt_start``, a least-squares fit of
    ``[B(y) | X]`` to ``F⁻¹(P̂(y)) − offset``, with ``P̂`` the weighted
    empirical CDF of the responses, under the monotone rows tightened by
    ``√eps`` and with a ``1e-8`` ridge. The pins are then set, and the start
    is projected onto every constraint, exponential support rows included;
    if no response has a finite quantile or the projection is infeasible,
    the linear start is used. R moves fixed coefficients into the offset
    instead, so with ``fixed_params`` the two starts differ. The linear
    start stays in the search as start 2. Every other fit, censored
    truncated fits included, starts from the linear start.
    """

    solver: Literal["auglag", "slsqp", "trust-constr"] = "auglag"
    max_iter: int = 1000
    tol: float = 1e-12
    max_restarts: int = 3
    use_gradient: bool = True
    verbose: bool = False
    random_state: int | np.random.Generator | Literal["auto"] | None = "auto"
    auglag_options: AugLagOptions | None = None
    lower: float | None = None
    upper: float | None = None
    polish: bool = True
    fixed_params: dict[int, float] | None = None
    search_budget: int | Literal["auto"] = "auto"
    solver_fallback: bool = True


StartStatus = Literal["verified", "unverified", "unusable", "failed", "not run"]


@dataclass(frozen=True, eq=False)
class SearchDiagnostics:
    """What the exploration starts of one fit found.

    Parameters
    ----------
    budget:
        Search budget ``K``: the number of exploration starts.
    radii:
        Perturbation radius of each start; ``0.0`` for the package start and,
        when that is the data-driven start, for the linear start (start 2).
    starts:
        Each start in the full ``theta`` layout, ``None`` when it was not run.
    statuses:
        Each start's outcome: ``"verified"`` (passes the first-order gate),
        ``"unverified"`` (finite original NLL and feasible, not verified),
        ``"unusable"`` (nonfinite original NLL or infeasible), ``"failed"``
        (the backend raised ``LinAlgError``) or ``"not run"`` (no feasible
        draw).
    objectives:
        Each start's original negative log-likelihood, ``nan`` unless
        ``"verified"`` or ``"unverified"``. Each describes the start's
        candidate, the point the restart ranking judged: for auglag its raw
        point or its accepted active-set polish (ADR 0008), for SLSQP and
        trust-constr the point after any refinement.
    starts_attempted:
        Starts that ran, ``budget − starts_not_run``.
    starts_not_run:
        Starts without a feasible draw.
    verified_candidates:
        Starts whose result is verified.
    distinct_verified_objectives:
        Number of distinct verified objective values (see Notes).
    runner_up_gap:
        Second-lowest minus lowest verified original NLL, in the units of
        :attr:`OptimizationResult.log_likelihood`; ``None`` with fewer than two
        verified candidates. Divide by the total weight for the mean-weight
        scale ``F``.

    Notes
    -----
    Let ``v_(1) ≤ v_(2) ≤ …`` be the verified original NLLs and ``W`` the total
    weight (``n`` without weights). The best-known solution is ``v_(1)``: the
    lowest verified NLL of this finite search, not a global optimum.
    ``runner_up_gap = v_(2) − v_(1)``, unrounded. Values are grouped in sorted
    order, and ``v_(k)`` opens a new group when it exceeds the first value of
    the current group by more than ``1e-4·W`` (``1e-4`` nats per unit weight
    on ``F``). ``distinct_verified_objectives`` is the number of groups.
    Same-basin differences at the ``1e-6`` stationarity gate stay well below
    that threshold, so two groups indicate competing local minima or weakly
    identified directions.

    Failure retries (``max_restarts``) are recovery attempts, not exploration
    starts, and are reported only by :attr:`OptimizationResult.n_restarts`.

    Examples
    --------
    >>> import numpy as np
    >>> from mltpy import OptimizerConfig
    >>> from mltpy.basis import BernsteinBasis
    >>> from mltpy.optimizer import optimize
    >>> y = np.random.default_rng(0).uniform(0.05, 0.95, 50)
    >>> config = OptimizerConfig(search_budget=5, random_state=1)
    >>> result = optimize(BernsteinBasis(4, (0.0, 1.0)), y, config=config)
    >>> result.search.radii
    (0.0, 0.1, 0.1, 1.0, 1.0)
    >>> result.search.starts_attempted, result.search.starts_not_run
    (5, 0)
    """

    budget: int
    radii: tuple[float, ...]
    starts: tuple[NDArray[np.float64] | None, ...]
    statuses: tuple[StartStatus, ...]
    objectives: tuple[float, ...]
    starts_attempted: int
    starts_not_run: int
    verified_candidates: int
    distinct_verified_objectives: int
    runner_up_gap: float | None


# Exploration radii for starts 2, 3, …: the audit protocol's calibrated set
# (#184 decision 3), repeated for budgets above five.
_SEARCH_RADII = (0.1, 0.1, 1.0, 1.0)
# Draws per exploration start before it is reported as not run (audit protocol).
_MAX_START_DRAWS = 100
# Normalised row violation a projected start may keep from rounding; far below
# the gate's 1e-8 primal tolerance.
_START_FEASIBILITY_TOL = 1e-12
# Verified objectives closer than this, per unit weight, are one value.
_DISTINCT_OBJECTIVE_TOL = 1e-4
# Default search budget of a truncated fit (#184 decision 3, ADR 0007).
_TRUNCATED_SEARCH_BUDGET = 5
# Seed of a truncated fit under ``random_state="auto"`` (#184 decision 8). Fixed
# before any evidence was consulted; it is not tuned to a witness (ADR 0007).
_DEFAULT_SEARCH_SEED = 0
# Ridge and monotone margin of R's data-driven start ``.mlt_start`` (mlt
# 1.8-4): ``diag(Dmat) + 1e-8`` and ``ci + sqrt(.Machine$double.eps)``.
_DATA_DRIVEN_RIDGE = 1e-8
_DATA_DRIVEN_MARGIN = float(np.sqrt(np.finfo(np.float64).eps))


@dataclass
class _Search:
    """The exploration starts of one fit and what each one produced.

    ``perturbed`` holds ``(radius, start)`` for starts ``2, …, K``, with
    ``start=None`` for a start that was not run. ``_restart_loop`` fills
    ``records`` with ``(radius, start, status, original NLL)`` per start,
    the package start first.
    """

    perturbed: list[tuple[float, NDArray[np.float64] | None]] = field(
        default_factory=list
    )
    weight_sum: float = 1.0
    records: list[tuple[float, NDArray[np.float64] | None, StartStatus, float]] = field(
        default_factory=list
    )

    def diagnostics(self) -> SearchDiagnostics:
        """Summarise ``records``; see :class:`SearchDiagnostics`."""
        radii = tuple(r[0] for r in self.records)
        statuses = tuple(r[2] for r in self.records)
        objectives = tuple(r[3] for r in self.records)
        verified = sorted(v for v, s in zip(objectives, statuses) if s == "verified")
        groups = 0
        group_start = np.inf
        for value in verified:
            if groups == 0 or value - group_start > (
                _DISTINCT_OBJECTIVE_TOL * self.weight_sum
            ):
                groups += 1
                group_start = value
        not_run = statuses.count("not run")
        return SearchDiagnostics(
            budget=len(self.records),
            radii=radii,
            starts=tuple(r[1] for r in self.records),
            statuses=statuses,
            objectives=objectives,
            starts_attempted=len(self.records) - not_run,
            starts_not_run=not_run,
            verified_candidates=len(verified),
            distinct_verified_objectives=groups,
            runner_up_gap=verified[1] - verified[0] if len(verified) > 1 else None,
        )


def _search_radius(k: int) -> float:
    """Radius of exploration start ``k + 1`` (``k ≥ 1``; start 1 is unperturbed)."""
    return _SEARCH_RADII[(k - 1) % len(_SEARCH_RADII)]


def _exploration_rng(rng: np.random.Generator, budget: int) -> np.random.Generator:
    """The generator that draws exploration starts ``2, …, K``.

    For ``K > 1`` it is a child spawned from ``rng``. Spawning leaves the
    stream of ``rng`` untouched, so the failure retries draw exactly the
    perturbations they draw at ``K = 1``: a search never loses a retry that
    the single-start fit would make (#209). ``K = 1`` spawns nothing.
    ``Generator.spawn`` needs NumPy ≥ 1.25, which Python ≥ 3.12 implies.
    """
    return rng.spawn(1)[0] if budget > 1 else rng


def _draw_starts(
    center: NDArray[np.float64],
    budget: int,
    rng: np.random.Generator,
    project: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    feasible: Callable[[NDArray[np.float64]], bool],
) -> list[tuple[float, NDArray[np.float64] | None]]:
    """Draw exploration starts ``2, …, K`` around ``center``.

    Start ``k + 1`` is ``project(center + r_k·z)`` with ``z ~ N(0, I)`` over
    the whole vector, the first draw that ``feasible`` accepts, or ``None``
    after :data:`_MAX_START_DRAWS` rejected draws. ``budget = 1`` draws
    nothing, so the RNG reaches the failure retries untouched.
    """
    starts: list[tuple[float, NDArray[np.float64] | None]] = []
    for k in range(1, budget):
        radius = _search_radius(k)
        found: NDArray[np.float64] | None = None
        for _ in range(_MAX_START_DRAWS):
            candidate = project(center + radius * rng.normal(size=center.size))
            if feasible(candidate):
                found = candidate
                break
        starts.append((radius, found))
    return starts


def _project_shift_start(
    theta: NDArray[np.float64],
    n_params: int,
    pins: dict[int, float],
    cm: ConstraintMatrices,
) -> NDArray[np.float64]:
    """Map a perturbed shift-path θ onto the pins, monotonicity and support.

    Notes
    -----
    1. Every pin is set exactly.
    2. ``θ_b`` is sorted and each entry ``i`` clipped to ``[L_i, U_i]``, where
       ``L_i`` is the largest pin at or before ``i`` in ``θ_b`` and ``U_i`` the
       smallest at or after it. The sorted values and both envelopes are
       non-decreasing, and ``clip`` is monotone in each argument, so the result
       satisfies ``D θ_b ≥ 0``. A pinned entry has ``L_i = U_i =`` its pin
       because the validated pins are non-decreasing.
    3. Without a pin in ``θ_b``, the whole of ``θ_b`` is raised by the
       smallest ``δ ≥ 0`` that satisfies every support row. Adding ``δ`` to
       all of ``θ_b`` leaves the monotonicity rows (row sums 0) unchanged and
       raises a row ``r`` by ``δ·c_r``, where ``c_r`` is its coefficient sum
       over ``θ_b``. That is exact for the support rows, which are linear in
       ``θ_b``: ``θ_b[0] + x_i·β ≥ −offset_i``, ``θ_b[0] ≥ b`` and the scaled
       ``θ_b[0]·exp(0.5·x_s,i·γ) + x_i·β ≥ −offset_i`` (``c_r = exp(…) > 0``).
       So ``δ = max(0, max_{c_r > 0} −slack_r / c_r)``. With a pin in
       ``θ_b`` no shift is applied, and the caller's feasibility check
       decides.
    """
    t = theta.copy()
    for index, value in pins.items():
        t[index] = value
    lower = np.full(n_params, -np.inf)
    upper = np.full(n_params, np.inf)
    b_pins = sorted((i, v) for i, v in pins.items() if i < n_params)
    for index, value in b_pins:
        lower[index:] = np.maximum(lower[index:], value)
        upper[: index + 1] = np.minimum(upper[: index + 1], value)
    t[:n_params] = np.clip(np.sort(t[:n_params]), lower, upper)
    if b_pins:
        return t
    needs = [np.zeros(1)]
    c_lin = cm.A_ineq[:, :n_params].sum(axis=1)
    slack = cm.A_ineq @ t - cm.b_ineq
    needs.append(-slack[c_lin > 0] / c_lin[c_lin > 0])
    if cm.nonlinear_ineq is not None:
        g, J = cm.nonlinear_ineq(t)
        c_nl = J[:, :n_params].sum(axis=1)
        needs.append(-g[c_nl > 0] / c_nl[c_nl > 0])
    t[:n_params] += float(np.max(np.concatenate(needs)))
    return t


@dataclass
class OptimizationResult:
    """Result of a :func:`optimize` call.

    Parameters
    ----------
    theta:
        Optimised parameter vector ``[theta_basis | beta]``.
    log_likelihood:
        Log-likelihood value at the optimum (i.e. ``−nll``).
    converged:
        Whether the returned point passes the solver-independent smooth
        first-order gate, regardless of raw backend success. At a point of a
        Laplace fit with a movable, positive-weight exact row at ``h = 0``, a
        kink of the likelihood, the kink certificate takes the place of the
        smooth gate (ADR 0018).
    n_iter:
        Number of iterations used by the final (best) solver run; 0 when every
        coefficient is fixed and no solver ran.
    n_restarts:
        Number of failure retries run after the exploration starts (0 when an
        exploration start was verified).
    solver_message:
        The backend's message for the selected attempt.  When a polish
        replaced θ it names both stages.  An auglag message that does not
        report convergence also names inner-solver failures and, when the
        returned iterate is not the last one, which iterate it is.
    n_outer_iter:
        Number of PHR outer iterations the auglag solver used.  ``None``
        for SLSQP / trust-constr fits (those solvers have no outer loop).
        Appears in ``repr()`` so users can see at a glance how many
        Lagrange-multiplier updates the fit required.
    kkt_residual:
        auglag KKT residual at the returned θ (after any polish) — the
        ``max(‖h(θ)‖∞, ‖min(g(θ), μ/ρ)‖∞, ‖∇L_A(θ)‖∞)`` value on the
        mean-weight objective ``F``, with the multipliers ``(λ, μ)`` and
        penalty ``ρ`` in force when θ was computed.  A polished θ is scored
        as the next outer iteration would score it.
        ``None`` for SLSQP / trust-constr fits.
        Useful when ``converged=False`` to judge how close the run got
        before exhausting its outer-iteration budget.
    rho_final:
        Penalty parameter ρ on the ``F`` scale in force when the returned
        θ was computed. ``None`` for SLSQP / trust-constr fits.
    mu_ineq:
        Inequality multiplier estimates (≥ 0) at the returned θ, restored to
        the original NLL scale, shape ``(m_ineq,)``, from the auglag solver:
        the PHR update ``max(0, μ − ρ g(θ))``, i.e. the multipliers whose
        stationarity ``kkt_residual`` reports, aligned with
        ``constraint_A_ineq``.  For shift models ``m_ineq = order`` plus the
        exponential support rows, less any row on fixed coefficients only;
        for interaction models ``m_ineq = order * q`` plus support rows.
        ``None`` for SLSQP / trust-constr.
    lambda_eq:
        Equality multiplier estimates ``λ − ρ h(θ)`` at the returned θ on the
        original NLL scale, shape ``(m_eq,)``, from the auglag solver: one per
        ``lower`` / ``upper`` / ``fixed_params`` pin.  ``None`` for SLSQP /
        trust-constr fits.
    constraint_A_ineq:
        Inequality constraint matrix used during optimisation, shape
        ``(m_ineq, total_params)``: the rows the gate judges, without rows
        that touch only fixed coefficients (ADR 0010, Decision 7). Set for
        auglag fits; ``None`` for SLSQP / trust-constr.  Consumed by
        ``model.fit()`` to stash
        ``_A_ineq_`` for downstream inference (e.g. penalty-augmented
        Hessian in ``vcov(regularize='active')``).
    constraint_C_eq:
        Equality constraint matrix used during optimisation, shape
        ``(m_eq, total_params)``.  Non-``None`` for auglag fits whenever any
        equality row is imposed — by ``lower`` / ``upper`` (boundary pins) or
        by ``fixed_params`` (arbitrary-index pins, issue #85), stacked in
        that order.  ``None`` when no equality constraints were imposed or
        when the solver is not auglag.
    random_seed:
        Integer seed used for restart perturbations, including a freshly drawn
        seed when ``config.random_state=None``. Pass it as
        ``OptimizerConfig(random_state=result.random_seed)`` with the same data
        and other settings to replay the fit on the same platform. ``None`` when
        a :class:`numpy.random.Generator` was supplied; its state is not recorded.
    raw_success:
        Backend success of the selected attempt before polishing and independent
        verification. ``solver_message`` retains its raw reason. ``None`` when
        every coefficient is fixed and no solver ran.
    raw_status:
        SciPy termination code of the selected attempt before polishing. ``None`` for
        auglag.
    verification:
        Final certificate: verdict (``verified``, ``rejected``, ``inconclusive``),
        reason, raw/normalised row residuals and, once the multipliers are
        fitted, multipliers and residuals at all three activity thresholds.
        ``verified`` needs the residual gates and a constraint qualification
        at every threshold, recorded as ``constraint_qualification``:
        ``"LICQ"`` (full-rank active Jacobian) or, where that fails,
        ``"MFCQ"`` (independent equality and pin rows and an LP margin
        ``t* ≥ 1e-3``, with ``t_star`` per threshold; ADR 0015). It is
        ``None`` on a rank-deficient point where MFCQ fails too.
        ``certificate`` is ``"kink"`` where the kink certificate gave the
        verdict (ADR 0018), and is absent elsewhere. Each threshold then also
        records ``kink_rows``, the observations it held at ``h = 0``, and
        ``kink_weights``, their multipliers in ``[−1, 1]``. This checks
        the library likelihood; independent model calibration lives in the
        test suite.
    search:
        :class:`SearchDiagnostics` for the exploration starts: the start set,
        each start's outcome and original NLL, and the gap between the
        best-known solution and the runner-up. Together with ``random_seed``
        it replays the search. After a solver fallback these are still the
        configured solver's (auglag's) starts.
    solver:
        The solver that produced ``theta``: ``config.solver``, or
        ``"trust-constr"`` when the solver fallback of ADR 0016 supplied the
        returned point. The solver-specific fields above (``n_iter``,
        ``n_restarts``, ``raw_status``, the auglag multipliers, …) are that
        solver's. ``None`` when every coefficient is fixed and no solver ran.
    fallback_search:
        :class:`SearchDiagnostics` of the trust-constr fallback's starts
        (ADR 0016) when it ran, whichever solver's point was returned;
        ``None`` when it did not run.
    """

    theta: NDArray[np.float64]
    log_likelihood: float
    converged: bool
    n_iter: int
    n_restarts: int
    solver_message: str
    n_outer_iter: int | None = None
    kkt_residual: float | None = None
    rho_final: float | None = None
    mu_ineq: NDArray[np.float64] | None = None
    lambda_eq: NDArray[np.float64] | None = None
    constraint_A_ineq: NDArray[np.float64] | None = None
    constraint_C_eq: NDArray[np.float64] | None = None
    random_seed: int | None = None
    raw_success: bool | None = None
    raw_status: int | None = None
    verification: Verification | None = field(default=None, repr=False)
    search: SearchDiagnostics | None = field(default=None, repr=False)
    solver: Literal["auglag", "slsqp", "trust-constr"] | None = None
    fallback_search: SearchDiagnostics | None = field(default=None, repr=False)


def _verify_point(
    theta: NDArray[np.float64],
    objective: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    cm: ConstraintMatrices,
    anchor: NDArray[np.float64],
    weight_sum: float,
    *,
    kink: KinkGate | None = None,
    smooth_class: bool = True,
) -> Verification:
    """Verify a candidate in the original model coordinates and likelihood.

    ``smooth_class=False`` marks an objective that may not be smooth on its
    feasible set (exponential ordinal cutpoints); such a fit keeps the gate's
    rank veto (ADR 0015, Decision 4).

    ``kink`` is given on a Laplace kink fit (ADR 0018). A feasible point there
    is judged in this order:

    1. A movable exact row whose sign is unresolved at roundoff although its
       ``|h|`` exceeds 1e-8 makes the point ``inconclusive``. The smooth gate
       needs that sign, and so does the kink certificate.
    2. A point that passes the smooth gate, with every sign resolved, is
       ``verified``.
    3. Any other point with a movable exact row at ``|h| <= 1e-6`` gets the
       kink certificate's verdict (:func:`~mltpy._convergence.verify_kink`).
    4. Every other point keeps the smooth gate's verdict.
    """
    at: KinkPoint | None = None
    try:
        value, grad = objective(theta)
        if kink is not None:
            at = kink_point(kink.rows, theta)
        unresolved = at is not None and bool(np.any(at.unresolved))
        evidence = verify(
            theta,
            value,
            grad / weight_sum,
            cm,
            anchor,
            mfcq=smooth_class and not unresolved,
        )
    except (InfeasibleParameterError, FloatingPointError, LinAlgError) as exc:
        return {
            "verdict": "rejected",
            "reason": f"original NLL/gradient failed: {exc}",
        }
    if (
        kink is None
        or at is None
        or not evidence.get("primal_violation", np.inf) <= 1e-8
    ):
        return evidence
    if at.unresolved_off_kink:
        return {
            **evidence,
            "verdict": "inconclusive",
            "reason": (
                "unverified: unresolved roundoff at a Laplace exact row; the "
                "sign of its h is unknown although |h| > 1e-8, so neither the "
                "smooth gate nor the kink certificate applies"
            ),
        }
    if evidence["verdict"] == "verified" and not unresolved:
        return evidence
    if not at.has_kink_row:
        return evidence
    try:
        smooth = kink.smooth_gradient(theta)
    except (InfeasibleParameterError, FloatingPointError, LinAlgError) as exc:
        return {
            **evidence,
            "verdict": "inconclusive",
            "reason": f"kink certificate: smooth gradient failed: {exc}",
        }
    return verify_kink(theta, smooth, at, cm, anchor)


class _NoUsableCandidate(RuntimeError):
    """A search ended without a usable candidate (see :func:`_restart_loop`).

    A ``RuntimeError``, as before, so callers that catch the explicit failure
    still do; the subclass lets the solver fallback of ADR 0016 catch it
    without catching any other ``RuntimeError``.
    """


def _candidate_rank(nll: float, evidence: Verification) -> tuple[int, float]:
    """Order verified, finite feasible, then unusable candidates by original NLL."""
    if not np.isfinite(nll) or not evidence.get("primal_violation", np.inf) <= 1e-8:
        return (2, np.inf)
    return (0 if evidence["verdict"] == "verified" else 1, nll)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _project_to_feasible(theta_b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project an arbitrary vector to the monotone-non-decreasing cone.

    Uses the simplest valid projection: ``np.sort``.  The result satisfies
    ``D @ theta_b >= 0`` (the :class:`~mltpy.constraints.MonotonicityConstraint`).

    Parameters
    ----------
    theta_b : NDArray[np.float64]
        Bernstein coefficient vector of length p (may be non-monotone).

    Returns
    -------
    NDArray[np.float64]
        NDArray of length p, sorted ascending.
    """
    return np.sort(theta_b)


def _make_objective(
    basis: BernsteinBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    censoring: CensoringType,
    use_gradient: bool,
    base_distribution: BaseDistribution = "normal",
    *,
    dist: DistOps | None = None,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    penalty: float = _INFEASIBLE_NLL,
    design: _CensoredDesign | None = None,
) -> Callable[[NDArray[np.float64]], Any]:
    """Return a closure suitable for ``scipy.optimize.minimize``.

    Valid values are centered at the first valid evaluation. When
    ``use_gradient=True`` the closure returns ``(nll - anchor, grad)`` and
    ``jac=True`` should be passed to scipy.  When False it returns a scalar
    and ``jac=None`` should be used.

    :class:`~mltpy.likelihood.InfeasibleParameterError` from an infeasible
    ``theta`` (h' ≤ 0) is caught and replaced by ``penalty`` so that the
    optimiser can back off rather than crash.  Any other exception — including
    plain ``ValueError`` for unsupported ``base_distribution`` or shape
    mismatches — propagates out so that genuine bugs are not silenced.

    Parameters
    ----------
    basis : BernsteinBasis
        Polynomial basis defining the response transformation.
    y : NDArray[np.float64] | CensoredData
        Response observations.
    X : NDArray[np.float64] | None
        Covariate matrix, if any.
    censoring : CensoringType
        Type of censoring for the response variables.
    use_gradient : bool
        If True, return analytical gradients along with the negative log-likelihood.
    base_distribution : BaseDistribution, default="normal"
        The base distribution to estimate transformations against.
    dist : DistOps | None, default=None
        Optional pre-resolved distribution wrapper. When provided,
        objective evaluations reuse it instead of re-dispatching from
        ``base_distribution`` on every call.
    weights : NDArray[np.float64] | None, default=None
        Per-observation weights (already validated by the caller).
    offset : NDArray[np.float64] | None, default=None
        Per-observation offsets added to ``h`` before distribution calls
        (already validated by the caller).
    penalty : float, default=_INFEASIBLE_NLL
        Finite recovery signal returned for an infeasible ``theta``, in the
        centered objective's units. It is never a selectable likelihood.
    design : _CensoredDesign | None, default=None
        The fit's prepared rows of exactly these inputs (#220); ``None``
        prepares them on every evaluation.

    Returns
    -------
    Callable[[NDArray[np.float64]], Any]
        Objective function mapping a parameter vector ``theta`` to a scalar
        centered negative log-likelihood (and optionally its gradient vector).
    """
    resolved_dist = _get_dist(base_distribution) if dist is None else dist
    n_params = basis.order + 1
    # Forward-difference matrix D: monotonicity is D @ theta_b >= 0.  Identical
    # to MonotonicityConstraint(n_params).as_matrix(); built inline to avoid a
    # cross-module coupling in the hot path.  Shape (n_params-1, n_params);
    # empty when n_params < 2 (order=0 — monotonicity is vacuous).
    _D = np.diff(np.eye(n_params), axis=0) if n_params >= 2 else None
    center = _objective_center()

    if use_gradient:

        def obj(theta: NDArray[np.float64]) -> Any:
            try:
                value, grad = cast(
                    tuple[float, NDArray[np.float64]],
                    _negative_log_likelihood_from_dist(
                        theta,
                        basis,
                        y,
                        X,
                        censoring,
                        gradient=True,
                        dist=resolved_dist,
                        weights=weights,
                        offset=offset,
                        scaling=scaling,
                        design=design,
                    ),
                )
                return center(float(value)), grad
            except InfeasibleParameterError:
                # Subgradient of the quadratic monotonicity-violation penalty
                # P(theta_b) = 0.5 · ||max(0, -(D @ theta_b))||².
                # Gives SLSQP a descent direction toward the monotone cone
                # instead of the stationary-point signal a zero gradient
                # conveys.  Magnitude is left unscaled (natural units: adjacent
                # theta_b differences) — pairing the penalty value with a huge
                # gradient would misrepresent the local slope.  Beta block stays zero
                # because beta does not enter the monotonicity constraint.
                grad = np.zeros_like(theta)
                if _D is not None:
                    g = _D @ theta[:n_params]
                    grad[:n_params] = _D.T @ np.minimum(g, 0.0)
                return penalty, grad
    else:

        def obj(theta: NDArray[np.float64]) -> Any:
            try:
                return center(
                    cast(
                        float,
                        _negative_log_likelihood_from_dist(
                            theta,
                            basis,
                            y,
                            X,
                            censoring,
                            gradient=False,
                            dist=resolved_dist,
                            weights=weights,
                            offset=offset,
                            scaling=scaling,
                            design=design,
                        ),
                    )
                )
            except InfeasibleParameterError:
                return penalty

    return obj


def _make_true_nll(
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    censoring: CensoringType,
    dist: DistOps,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
    design: _CensoredDesign | None = None,
) -> Callable[[NDArray[np.float64]], float]:
    """Unpenalised negative log-likelihood ``θ ↦ NLL(θ)`` for one fit.

    Unlike the solver objective, it does not absorb
    :class:`~mltpy.likelihood.InfeasibleParameterError` into a penalty: an
    infeasible θ raises. Used to verify candidates in :func:`_restart_loop`,
    check the Hessian's domain, and score the fallback / polished θ, so that
    a reported log-likelihood is always a real one. ``design`` holds the
    fit's prepared rows of these inputs (#220).
    """

    def true_nll(theta: NDArray[np.float64]) -> float:
        return float(
            cast(
                float,
                _negative_log_likelihood_from_dist(
                    theta,
                    basis,
                    y,
                    X,
                    censoring,
                    gradient=False,
                    dist=dist,
                    weights=weights,
                    offset=offset,
                    scaling=scaling,
                    design=design,
                ),
            )
        )

    return true_nll


def _solver_weights(
    weights: NDArray[np.float64] | None,
    n: int,
) -> tuple[NDArray[np.float64], float]:
    """Unit-sum solver weights and original total W (n without weights).

    All objective values, gradients, Hessians and penalty anchors use these
    weights. Candidate scoring and statistical inference retain the caller's
    weights, so normalisation changes stopping units without changing the model.
    """
    if weights is None:
        return np.full(n, 1.0 / n), float(n)
    scale = float(np.sum(weights))
    return weights / scale, scale


def _scipy_options(
    config: OptimizerConfig, *, sparse_jacobian: bool = False
) -> dict[str, Any]:
    """Build the dictionary of configuration options passed directly to
    `scipy.optimize.minimize`.

    Parameters
    ----------
    config : OptimizerConfig
        Object containing settings for the optimization run.
    sparse_jacobian : bool
        Use sparse trust-constr factorization for observation-wise support rows.

    Returns
    -------
    dict[str, Any]
        A dictionary with optimization solver-specific kwargs.
    """
    if config.solver == "slsqp":
        return {"maxiter": config.max_iter, "ftol": config.tol}
    options: dict[str, Any] = {
        "maxiter": config.max_iter,
        "gtol": config.tol,
        "xtol": config.tol,
    }
    if sparse_jacobian:
        options.update(sparse_jacobian=True, factorization_method="AugmentedSystem")
    return options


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


def _refinement_skips(result: Any, constraints: Any, config: OptimizerConfig) -> bool:
    """Whether :func:`_scipy_polish` leaves this attempt unrefined.

    The SLSQP refinement skips an attempt when ``config.polish`` is off, on
    a raw failure (such as ``maxiter``), when no ``max_iter`` budget is
    left, and above 1000 constraint rows. This is the single source for
    that rule: on trust-constr fits without support rows the active-set
    polish runs on exactly these attempts (ADR 0012, Decision 6), so the
    two cannot drift apart.
    """
    if not (config.polish and result.success):
        return True
    if config.max_iter - int(result.nit) <= 0:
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
    config: OptimizerConfig,
    jac: bool | None,
    verification_fn: Callable[[NDArray[np.float64]], Verification],
) -> Any:
    """SLSQP refinement within the original attempt's remaining budget.

    Returns ``result`` unrefined wherever :func:`_refinement_skips` holds.
    """
    if _refinement_skips(result, constraints, config):
        return result
    remaining = config.max_iter - int(result.nit)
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
            options={"ftol": config.tol, "maxiter": remaining},
        )
        result.nit += int(polished.nit)
        polished.nit = result.nit
        after = true_nll(polished.x)
        rank = _candidate_rank(after, verification_fn(polished.x))
        if rank[0] == 2 or rank > _candidate_rank(before, verification_fn(result.x)):
            return result
        polished.message = (
            f"{config.solver}: {result.message}; SLSQP polish: {polished.message}"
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
    the caller falls back to the SLSQP refinement (ADR 0012, amended): from a
    point whose rows all sit well off their boundary the local Newton polish
    can stall where a fresh SLSQP solve still converges. On trust-constr
    fits without support rows the callers run it only on the attempts
    :func:`_refinement_skips` names (Decision 6), where that fallback
    returns the raw point.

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


def _shift_polish_problem(
    basis: BernsteinBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    censoring: CensoringType,
    dist: DistOps,
    weights: NDArray[np.float64],
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
    cm: ConstraintMatrices,
    kink: LaplaceKinkRows | None = None,
    design: _CensoredDesign | None = None,
) -> PolishProblem:
    """ADR 0008's polish problem for a shift fit, in full-θ coordinates.

    The objective is ``F`` itself on the unit-sum solver ``weights``: it
    raises outside the likelihood's domain instead of returning the solver's
    penalty, and is not centred. ``∇²F`` is the analytic Hessian. The rows
    are those of ``cm``: linear inequalities, equality rows (``lower`` /
    ``upper`` and ``fixed_params`` pins) and the scaled support rows as the
    nonlinear block.

    With ``kink`` (a Laplace kink fit, ADR 0008 amendment of 2026-12-08) the
    problem is the kink-aware one: its objective and Hessian are the smooth
    part ``F_s`` (every positive-weight exact row's ``|h|`` dropped, ADR 0017
    Decision 5), and the kink candidates are its kink block. ``design``
    holds the fit's prepared rows of these inputs, with ``weights`` (#220).
    """
    if kink is not None:
        dist = _LAPLACE_SMOOTH_OPS

    def fun(t: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        value, grad = cast(
            tuple[float, NDArray[np.float64]],
            _negative_log_likelihood_from_dist(
                t,
                basis,
                y,
                X,
                censoring,
                gradient=True,
                dist=dist,
                weights=weights,
                offset=offset,
                scaling=scaling,
                design=design,
            ),
        )
        return float(value), np.asarray(grad, dtype=np.float64)

    def hess(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return _hessian_from_dist(
            t,
            basis,
            y,
            X,
            censoring,
            dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            design=design,
        )

    return PolishProblem(
        fun=fun,
        hess=hess,
        A=cm.A_ineq,
        b=cm.b_ineq,
        C=cm.C_eq,
        d=cm.d_eq,
        nonlinear=cm.nonlinear_ineq,
        kink=kink,
    )


def _fit_auglag_options(
    config: OptimizerConfig, *, rho_init: float = 0.1
) -> AugLagOptions:
    """Fit defaults on F; standalone and explicit auglag options keep theirs."""
    if config.auglag_options is not None:
        return config.auglag_options
    return AugLagOptions(
        rho_init=rho_init,
        outer_tol=1e-10,
        feas_tol=1e-10,
        theta_tol=1e-12,
        # A relative-function exit loses support/multiplier accuracy after centering.
        inner_options={"gtol": 1e-12, "ftol": 0.0, "maxiter": 500},
    )


def _initial_theta(
    n_params: int,
    X: NDArray[np.float64] | None,
    lower: float | None = None,
    upper: float | None = None,
    q_s: int = 0,
    support_floor: float = 0.0,
) -> NDArray[np.float64]:
    """Default starting point: linearly spaced basis coefficients and zero
    beta components.

    Parameters
    ----------
    n_params : int
        Number of Bernstein basis coefficients (p).
    X : NDArray[np.float64] | None
        Covariate matrix, shape `(n, q)`. If covariates exist, their initial weights
        will be zero-initialized and concatenated with the starting theta vector.
    lower : float | None, default=None
        When provided alongside ``upper``, the basis coefficients are seeded
        from ``np.linspace(lower, upper, n_params)`` so the start already
        satisfies both boundary-equality constraints (``θ[0] = lower``,
        ``θ[n_params-1] = upper``).  When only one side is pinned, the start
        is shifted so that side matches but the spacing is unchanged.
    upper : float | None, default=None
        See ``lower``.
    q_s : int, default=0
        Number of scaling columns; their γ entries start at zero.
    support_floor : float, default=0.0
        Exponential support floor ``c = max(0, max_i(−offset_i))`` from
        :func:`_support_floor`.  When ``c > 0``, ``lower`` is not pinned and
        ``theta_b[0] < c``, the basis coefficients are lifted so
        ``theta_b[0] = c`` while staying strictly increasing (see Notes).

    Returns
    -------
    NDArray[np.float64]
        Initial concatenated parameter vector of shape `(p + q,)`.
        Always non-decreasing by construction, so the monotonicity constraint
        is satisfied at the first trial.  When ``lower`` / ``upper`` are
        provided the starting point also satisfies the boundary equality
        constraints, sparing the augmented-Lagrangian penalty an unnecessary
        initial gradient swing.

    Notes
    -----
    The support lift is a parallel shift, ``theta_b + (c − theta_b[0])``,
    which keeps the spacing of the default start (the same lift as
    :func:`_perturb_and_project` and the interaction path's column lift).
    With ``upper`` pinned it is ``linspace(c, max(c, upper), p)`` instead, so
    the pin holds whenever ``c ≤ upper``; for ``c > upper`` no feasible
    increasing start exists and the start is flat at ``c``.

    A lift by ``np.maximum(theta_b, c)`` would set the leading coefficients
    equal.  With order ``M = p − 1`` and ``ỹ = (y − a)/(b − a)``,
    ``h'(y) = M/(b − a) · Σ_{k<M} Δθ_k B_{k,M−1}(ỹ)``; zero leading
    ``Δθ_k`` make it vanish to high order at the lower support end, so
    ``∂ log h'(y_i)/∂θ_b`` is huge for small ``y_i`` (‖∇ℓ‖ ~8e7 on the #115
    fixture against ~5e2 here); SLSQP's first quasi-Newton step, taken with
    ``B = I``, then lands far outside the useful region (issue #165).
    """
    if lower is not None and upper is not None:
        theta_b = np.linspace(float(lower), float(upper), n_params)
    elif lower is not None:
        theta_b = np.linspace(0.0, 1.0, n_params) + (float(lower) - 0.0)
    elif upper is not None:
        theta_b = np.linspace(0.0, 1.0, n_params) + (float(upper) - 1.0)
    else:
        theta_b = np.linspace(0.0, 1.0, n_params)
    # ``support_floor > 0`` keeps every non-exponential fit (floor 0) on its
    # unlifted start, including an ``upper`` pin below 1 (θ_b[0] < 0).
    if lower is None and support_floor > 0.0 and theta_b[0] < support_floor:
        if upper is None:
            theta_b = theta_b + (support_floor - theta_b[0])
        else:
            theta_b = np.linspace(
                support_floor, max(support_floor, float(upper)), n_params
            )
    parts: list[NDArray[np.float64]] = [theta_b]
    if X is not None:
        parts.append(np.zeros(X.shape[1]))
    if q_s > 0:
        # γ = 0 ⇒ exp(X_s · γ) = 1, so the scaled likelihood collapses to the
        # shift likelihood at the start — the optimiser walks γ away from zero
        # only if the data carry heteroskedastic signal (ADR 0002, Decision 3).
        parts.append(np.zeros(q_s))
    if len(parts) == 1:
        return theta_b
    return cast(NDArray[np.float64], np.concatenate(parts))


def _uses_data_driven_start(
    y: NDArray[np.float64] | CensoredData,
    weights: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
) -> bool:
    """Whether the package start is the data-driven start (ADR 0013, Decision 1).

    It is for a truncated fit (:func:`_is_truncated_fit`) whose positive-weight
    responses are all exact. Zero-weight rows do not count. Scaled fits keep
    the linear start; truncation with scaling is rejected before this point
    anyway.
    """
    if scaling is not None or not isinstance(y, CensoredData):
        return False
    if not _is_truncated_fit(y, weights):
        return False
    positive = np.ones(y.n, dtype=bool) if weights is None else weights > 0
    return bool(np.isfinite(y.exact[positive]).all())


def _weighted_ecdf(
    values: NDArray[np.float64], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    """R's ``mlt:::.wecdf`` evaluated at ``values``: each value's weight share.

    ``P_i = Σ_{j: v_j ≤ v_i} w_j / Σ_j w_j``. The denominator is the last
    cumulative sum, as R's ``sum(wmatch)`` is, so the largest value gets
    exactly 1 (#234); ``weights.sum()`` would sum in another order.
    """
    unique, inverse = np.unique(values, return_inverse=True)
    cumulative = np.cumsum(np.bincount(inverse, weights=weights, minlength=unique.size))
    return cast(NDArray[np.float64], cumulative[inverse] / cumulative[-1])


def _data_driven_start(
    basis: BernsteinBasis,
    y: CensoredData,
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    dist: DistOps,
) -> NDArray[np.float64] | None:
    """R's data-driven start ``mlt:::.mlt_start`` before pins and support rows.

    Parameters
    ----------
    basis:
        The response basis, ``p = order + 1`` coefficients.
    y:
        Responses; only rows with a finite exact value are used, and the
        caller guarantees that every positive-weight row is one of them
        (:func:`_uses_data_driven_start`). Truncation bounds are ignored, as
        R's ``pstart`` ignores them.
    X:
        Shift covariates ``(n, q)``, or ``None``.
    weights, offset:
        Original (not unit-sum) weights and the offset, or ``None``.
    dist:
        The base distribution.

    Returns
    -------
    NDArray[np.float64] | None
        ``[θ_b | β]``, or ``None`` when no row has a finite quantile (all
        responses tied, or one response) or the least squares fails; the
        caller then keeps the linear start.

    Notes
    -----
    With ``P`` the weighted ECDF of the exact responses
    (:func:`_weighted_ecdf`), ``Z_i = F⁻¹(min(0, log P_i)) − offset_i``
    (:meth:`~mltpy.likelihood.DistOps.ppf_log_p`), rows with a nonfinite
    ``Z_i`` dropped, and ``M = [B(y) | X]``, the start solves R's QP

    ``min ‖√w (M θ − Z)‖² + 1e-8 ‖θ‖²  s.t.  θ_{b,k} − θ_{b,k−1} ≥ √eps.``

    The substitution ``θ = T δ``, with ``θ_b = cumsum(δ_b)`` and ``β = δ_β``,
    is a bijection that turns the monotone rows into the bounds
    ``δ_{b,k} ≥ √eps`` (``k ≥ 1``), so the QP is the bounded least squares

    ``min ‖[√w M T; 1e-4 T] δ − [√w Z; 0]‖²``,

    solved exactly by BVLS. The ridge gives the design full column rank, so
    the minimiser is unique. R's quadprog retry loop (an extra ``1e-3`` ridge,
    up to five times) and its ``coneproj`` fallback are not ported (ADR 0013).
    """
    n = y.n
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
    rows = np.flatnonzero(np.isfinite(y.exact))
    if rows.size == 0 or not np.sum(w[rows]) > 0.0:
        return None
    response = y.exact[rows]
    with np.errstate(divide="ignore"):
        log_p = np.minimum(0.0, np.log(_weighted_ecdf(response, w[rows])))
    Z = dist.ppf_log_p(log_p) - off[rows]
    keep = np.isfinite(Z)
    if not keep.any():
        return None
    design = basis.evaluate(response[keep])
    if X is not None:
        design = np.hstack([design, np.asarray(X, dtype=np.float64)[rows[keep]]])
    p = basis.order + 1
    k = design.shape[1]
    T = np.eye(k)
    T[:p, :p] = np.tril(np.ones((p, p)))
    root_w = np.sqrt(w[rows[keep]])
    A = np.vstack([(design * root_w[:, None]) @ T, np.sqrt(_DATA_DRIVEN_RIDGE) * T])
    b = np.concatenate([Z[keep] * root_w, np.zeros(k)])
    lb = np.full(k, -np.inf)
    lb[1:p] = _DATA_DRIVEN_MARGIN
    fit = lsq_linear(A, b, bounds=(lb, np.inf), method="bvls", tol=1e-14)
    theta = T @ fit.x
    if fit.status <= 0 or not np.isfinite(theta).all():
        return None
    return cast(NDArray[np.float64], theta)


def _validate_search_budget(budget: object) -> None:
    """Require ``"auto"`` or an integer search budget ``K ≥ 1``.

    Raises
    ------
    TypeError
        If ``budget`` is neither ``"auto"`` nor an integer (``bool`` included).
    ValueError
        If ``budget < 1``.
    """
    if isinstance(budget, str) and budget == "auto":
        return
    if isinstance(budget, bool) or not isinstance(budget, int | np.integer):
        raise TypeError(
            "OptimizerConfig.search_budget must be an integer number of "
            f'exploration starts or "auto"; got {type(budget).__name__} '
            f"{budget!r}."
        )
    if budget < 1:
        raise ValueError(
            "OptimizerConfig.search_budget must be at least 1 (the package "
            f"start); got {budget}."
        )


def _validate_solver_fallback(value: object) -> None:
    """Require a ``bool`` for ``OptimizerConfig.solver_fallback``.

    Raises
    ------
    TypeError
        If ``value`` is not a ``bool`` (``numpy.bool_`` included).
    """
    if not isinstance(value, bool | np.bool_):
        raise TypeError(
            "OptimizerConfig.solver_fallback must be a bool (True or False); "
            f"got {type(value).__name__} {value!r}."
        )


def _walled_fit(
    basis: object,
    y: NDArray[np.float64] | CensoredData,
    weights: NDArray[np.float64] | None,
    base_distribution: str,
) -> bool:
    """Whether a shift-path fit has a walled row (ADR 0016, Decision 2).

    A walled row is a positive-weight both-finite interval-censored or
    left-censored row of an exponential fit. Its likelihood is ``−inf``
    (``log F(h_u)`` with ``F(h) = 0`` for ``h ≤ 0``, R's ``pexp``) or
    undefined once ``h(u|x) ≤ 0``, which can lie just past the support rows
    ``h(a|x_i) ≥ −offset_i``; exact and right-censored rows extend smoothly
    there. :class:`~mltpy.basis.OrdinalBasis` fits are excluded.
    """
    if base_distribution != "exponential" or isinstance(basis, OrdinalBasis):
        return False
    if not isinstance(y, CensoredData):
        return False
    walled = y.is_interval_censored_mask | y.is_left_censored_mask
    if weights is not None:
        walled &= np.asarray(weights) > 0.0
    return bool(walled.any())


def _validate_random_state(random_state: object) -> None:
    """Reject strings other than ``"auto"`` for ``random_state``.

    Raises
    ------
    TypeError
        If ``random_state`` is a string other than ``"auto"``.
    """
    if isinstance(random_state, str) and random_state != "auto":
        raise TypeError(
            "OptimizerConfig.random_state must be an int, a numpy Generator, "
            f'None or "auto"; got str {random_state!r}.'
        )


def _is_truncated_fit(
    y: NDArray[np.float64] | CensoredData, weights: NDArray[np.float64] | None
) -> bool:
    """Whether some positive-weight row of ``y`` has a finite truncation bound.

    Only such rows add the normaliser ``−log(F(h(b)) − F(h(a)))`` to the
    objective; infinite bounds and zero-weight rows contribute nothing, so
    without one the fit keeps the convexity of the untruncated likelihood.
    """
    if not isinstance(y, CensoredData):
        return False
    finite = np.zeros(y.n, dtype=bool)
    for bound in (y.trunc_lower, y.trunc_upper):
        if bound is not None:
            finite |= np.isfinite(bound)
    if weights is not None:
        finite &= weights > 0
    return bool(finite.any())


def _resolve_search(
    config: OptimizerConfig, truncated: bool
) -> tuple[OptimizerConfig, int | None]:
    """Replace ``"auto"`` and ``None`` in ``config``; return it and the seed.

    ``search_budget="auto"`` becomes ``5`` for a truncated fit and ``1``
    otherwise. ``random_state="auto"`` becomes :data:`_DEFAULT_SEARCH_SEED`
    for a truncated fit and ``None`` otherwise; ``None`` then becomes a
    freshly drawn seed. The returned seed is ``None`` only for a Generator.
    """
    budget = config.search_budget
    if isinstance(budget, str):
        budget = _TRUNCATED_SEARCH_BUDGET if truncated else 1
    seed = config.random_state
    if isinstance(seed, str):
        seed = _DEFAULT_SEARCH_SEED if truncated else None
    if seed is None:
        seed = cast(int, np.random.SeedSequence().entropy)
    config = replace(config, search_budget=int(budget), random_state=seed)
    return config, None if isinstance(seed, np.random.Generator) else seed


def _resolved_budget(config: OptimizerConfig) -> int:
    """The search budget of a config that :func:`_resolve_search` resolved.

    Raises
    ------
    RuntimeError
        If ``search_budget`` is still ``"auto"`` (an internal ordering error).
    """
    if isinstance(config.search_budget, str):
        raise RuntimeError(
            'search_budget="auto" reached the search unresolved; expected an '
            "integer from _resolve_search."
        )
    return int(config.search_budget)


def _search_rng(config: OptimizerConfig) -> np.random.Generator:
    """The search RNG of a config that :func:`_resolve_search` resolved.

    Raises
    ------
    RuntimeError
        If ``random_state`` is still ``"auto"`` (an internal ordering error).
    """
    state = config.random_state
    if isinstance(state, np.random.Generator):
        return state
    if isinstance(state, str):
        raise RuntimeError(
            'random_state="auto" reached the search unresolved; expected a '
            "seed from _resolve_search."
        )
    return np.random.default_rng(state)


def _validate_parameter_pins(
    config: OptimizerConfig, n_params: int, total_params: int
) -> None:
    """Reject conflicting equality pins before constructing a solver problem."""
    pins = dict(config.fixed_params or {})
    bad = sorted(i for i in pins if not (0 <= i < total_params))
    if bad:
        raise ValueError(
            f"fixed_params indices must lie in [0, {total_params}); "
            f"got out-of-range indices {bad}."
        )
    for i, fixed_value in pins.items():
        if not np.isfinite(fixed_value):
            raise ValueError(f"fixed_params[{i}] must be finite, got {fixed_value}.")
    for i, name, value in (
        (0, "lower", config.lower),
        (n_params - 1, "upper", config.upper),
    ):
        if value is not None:
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}.")
            if i in pins and pins[i] != value:
                raise ValueError(
                    f"fixed_params[{i}] must equal {name}={value}, got {pins[i]}."
                )
            pins[i] = value
    basis_indices = sorted(i for i in pins if i < n_params)
    for left, right in zip(basis_indices, basis_indices[1:]):
        if pins[left] > pins[right]:
            raise ValueError(
                "lower, upper and fixed_params must preserve monotonicity: "
                f"expected theta[{left}] <= theta[{right}], "
                f"got {pins[left]} > {pins[right]}."
            )


def _user_pins(config: OptimizerConfig, n_params: int) -> dict[int, float]:
    """The pins the user wrote: ``fixed_params``, ``lower`` and ``upper``.

    ``lower`` pins θ[0] and ``upper`` θ[n_params − 1]; with a validated
    configuration a ``fixed_params`` entry there has the same value.
    """
    pins = {int(i): float(v) for i, v in (config.fixed_params or {}).items()}
    if config.lower is not None:
        pins[0] = float(config.lower)
    if config.upper is not None:
        pins[n_params - 1] = float(config.upper)
    return pins


def _squeezed_coefficients(pins: dict[int, float], n_params: int) -> dict[int, float]:
    """The free basis coefficients that monotonicity forces onto a pin value.

    Monotonicity orders the basis coefficients,
    :math:`\\theta_0 \\le \\dots \\le \\theta_{p-1}`, on every non-interaction
    fit.  A free basis coefficient :math:`\\theta_k` between two consecutive
    fixed basis coefficients of equal value (:math:`l < k < r`,
    :math:`c_l = c_r = c`) satisfies :math:`c \\le \\theta_k \\le c`, so
    :math:`\\theta_k = c` on the whole feasible set (ADR 0010, Decision 9).
    Left as inequality rows, its two monotonicity rows restrict to
    :math:`e_k` and :math:`-e_k` on the free coordinates, a rank-deficient
    active Jacobian that the gate reports ``inconclusive`` (issue #245).

    Parameters
    ----------
    pins:
        ``{index: value}`` of the user's pins, monotone on the basis block
        (:func:`_validate_parameter_pins`).
    n_params:
        Number of basis coefficients, ``basis.order + 1``.

    Returns
    -------
    dict[int, float]
        The squeezed coefficients, none of them in ``pins``; empty when no two
        consecutive fixed basis coefficients with a free one between them are
        equal.
    """
    basis_pins = sorted(i for i in pins if i < n_params)
    squeezed: dict[int, float] = {}
    for left, right in zip(basis_pins, basis_pins[1:], strict=False):
        if right - left > 1 and pins[left] == pins[right]:
            squeezed.update(dict.fromkeys(range(left + 1, right), pins[left]))
    return squeezed


# ADR 0010 Decision 10: a coefficient whose feasible range is at most this
# wide, relative to max(1, |c|), is forced onto c.
_FORCED_RANGE_TOL = 1e-8
# The library's own LP tolerances, as for the gate's MFCQ LP (ADR 0015).
_RANGE_LP_OPTIONS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}

_LinearRows = tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True, eq=False)
class _ScaledRows:
    """The range-LP data of a fit with nonlinear scaled support rows.

    ADR 0010, Decision 12. The scaled exponential support rows
    ``θ0·fᵢ + x_d,i·β ≥ −offsetᵢ``, ``fᵢ = exp(0.5·x_s,i·γ)`` (ADR 0005), are
    nonlinear in γ, so :func:`_feasible_ranges` builds their linear
    relaxation for the pins at hand (:func:`_scaled_ranges`).

    Attributes
    ----------
    monotone:
        ``(A, b)``: the padded monotonicity rows ``A θ ≥ b``, as
        :func:`optimize` builds them, before any pin is applied.
    support:
        The nonlinear support block (its design, scaling design and offset).
    """

    monotone: _LinearRows
    support: ScaledSupportConstraint


_RangeRows = _LinearRows | _ScaledRows


def _range_rows(
    n_params: int,
    total_params: int,
    *,
    nonneg_lower: bool,
    X: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    q_s: int,
    X_scale: NDArray[np.float64] | None,
) -> _RangeRows | None:
    """The rows of the feasible-range LP of a fit with exponential support rows.

    These are the rows of ADR 0010, Decisions 10–12, as :func:`optimize`
    builds them, before any pin is applied.

    Parameters
    ----------
    n_params, total_params:
        Basis and full parameter counts.
    nonneg_lower:
        ``True`` for the exponential base, the only one with support rows.
    X, offset, q_s, X_scale:
        As for :func:`~mltpy.constraints.build_constraint_matrices`.

    Returns
    -------
    tuple, _ScaledRows or None
        ``(A, b)``, the padded monotonicity rows stacked over the linear
        support rows ``h(a|x_i) ≥ −offset_i``, when those rows are linear
        (Decision 10); :class:`_ScaledRows` when they are nonlinear in γ
        (ADR 0005, Decision 2; ADR 0010, Decision 12); ``None`` for a base
        other than exponential.
    """
    if not nonneg_lower:
        return None
    cm = build_constraint_matrices(
        n_params,
        total_params=total_params,
        nonneg_lower=True,
        X=X,
        offset=offset,
        q_s=q_s,
        X_scale=X_scale,
    )
    if cm.nonlinear_ineq is not None:
        return _ScaledRows((cm.A_ineq, cm.b_ineq), cm.nonlinear_ineq)
    if cm.A_ineq.shape[0] <= max(n_params - 1, 0):
        return None
    return cm.A_ineq, cm.b_ineq


def _linear_support_rows(
    n_params: int,
    total_params: int,
    *,
    nonneg_lower: bool,
    X: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    q_s: int,
    X_scale: NDArray[np.float64] | None,
) -> _LinearRows | None:
    """The linear rows ``A θ ≥ b`` of a fit with linear exponential support rows.

    :func:`_range_rows` where its rows are linear (ADR 0010, Decisions 10
    and 11); ``None`` for a base other than exponential and for scaled
    support rows that are nonlinear in γ (ADR 0005, Decision 2).
    """
    rows = _range_rows(
        n_params,
        total_params,
        nonneg_lower=nonneg_lower,
        X=X,
        offset=offset,
        q_s=q_s,
        X_scale=X_scale,
    )
    return rows if isinstance(rows, tuple) else None


# A linear programme ``A_ub x ≤ b_ub`` over the free columns, with the map
# from parameter index to column; ``None`` when a constant row is broken.
_RangeLP = tuple[NDArray[np.float64], NDArray[np.float64], dict[int, int]]


def _range_lp(
    A: NDArray[np.float64], b: NDArray[np.float64], pins: dict[int, float]
) -> _RangeLP | None:
    """``A z ≥ b`` with the pins substituted, as HiGHS's ``A_ub z ≤ b_ub``.

    Rows that are zero on every free coordinate are constant and are left
    out; identical rows are merged. Both steps leave the feasible set
    unchanged. ``None`` when a constant row is broken, so that no point is
    feasible (the builders raise ``ConstantRowError`` for it, ADR 0010,
    Decision 7). Pin indices are columns of ``A``.
    """
    total = A.shape[1]
    fixed = np.zeros(total, dtype=bool)
    theta_c = np.zeros(total, dtype=np.float64)
    if pins:
        fixed[list(pins)] = True
        theta_c[list(pins)] = list(pins.values())
    A_free = A[:, ~fixed]
    rhs = b - A @ theta_c
    varying = np.any(A_free != 0.0, axis=1)
    if np.any(rhs[~varying] > 0.0):
        return None
    reduced = np.unique(np.column_stack([A_free[varying], rhs[varying]]), axis=0)
    column = {int(k): i for i, k in enumerate(np.flatnonzero(~fixed))}
    return -reduced[:, :-1], -reduced[:, -1], column


def _lp_end(lp: _RangeLP | None, j: int, sense: float) -> float | None:
    """``min`` (``sense = 1``) or ``max`` (``sense = −1``) of column ``j``.

    ``−sense·inf`` where the LP is unbounded, where column ``j`` touches no
    row, or where HiGHS fails; ``None`` where the LP is infeasible.
    """
    if lp is None:
        return None
    A_lp, b_lp, column = lp
    i = column[j]
    if not A_lp[:, i].any():
        return -sense * np.inf
    cost = np.zeros(A_lp.shape[1], dtype=np.float64)
    cost[i] = sense
    res = linprog(
        cost,
        A_ub=A_lp,
        b_ub=b_lp,
        bounds=(None, None),
        method="highs",
        options=_RANGE_LP_OPTIONS,
    )
    if res.status == 0:
        return sense * float(res.fun)
    if res.status == 2:
        return None
    return -sense * np.inf


def _feasible_ranges(
    pins: dict[int, float], rows: _RangeRows, indices: list[int]
) -> dict[int, tuple[float, float]]:
    """Feasible range of each free coefficient in ``indices`` (ADR 0010).

    The *feasible range* of θ_j is ``[min θ_j, max θ_j]`` over the feasible
    set with the fixed coefficients held, ``θ_F = c_F``.

    With linear rows ``A θ ≥ b`` (Decision 10), each end is a linear
    programme over the free coordinates ``x``:

        min / max  x_j   s.t.   A_free x ≥ b − A_F c_F,

    solved by HiGHS. Rows that are zero on every free coordinate are
    constant and are left out; identical rows are merged. Both steps leave
    the feasible set unchanged. Scaled support rows, which are nonlinear,
    give ends that enclose the range instead (Decision 12,
    :func:`_scaled_ranges`).

    Parameters
    ----------
    pins:
        ``{index: value}`` of the fixed coefficients.
    rows:
        ``(A, b)`` or :class:`_ScaledRows` from :func:`_range_rows`.
    indices:
        Free coefficients whose range is wanted.

    Returns
    -------
    dict[int, tuple[float, float]]
        ``{j: (lo, hi)}``. An end is ``−inf`` / ``inf`` where the LP is
        unbounded, and also where it is not solved to optimality
        (infeasible pins, or a HiGHS failure): an understated range is never
        wrong, since nothing is forced on it and a profile is not clipped.
        A coefficient that no row touches, such as a γ of linear rows, has
        ``(−inf, inf)``.
    """
    if isinstance(rows, _ScaledRows):
        return _scaled_ranges(pins, rows, indices)
    A, b = rows
    lp = _range_lp(A, b, pins)
    out: dict[int, tuple[float, float]] = {}
    for j in indices:
        lo, hi = _lp_end(lp, j, 1.0), _lp_end(lp, j, -1.0)
        out[j] = (-np.inf if lo is None else lo, np.inf if hi is None else hi)
    return out


def _scaled_ranges(
    pins: dict[int, float], rows: _ScaledRows, indices: list[int]
) -> dict[int, tuple[float, float]]:
    """Ranges that enclose the feasible ranges under scaled support rows.

    ADR 0010, Decision 12. Split γ into its fixed components γ_F and free
    components γ_R, and let ``κᵢ = exp(0.5·x_s,i,F·γ_F)`` (1 when no γ is
    fixed).

    * With every γ fixed (R empty) the rows ``κᵢ·θ0 + x_d,i·β ≥ −offsetᵢ``
      are exactly linear, and Decision 10 applies to them as written.
    * Otherwise, for θ0 ≤ 0, ``e^u ≥ 1 + u`` gives
      ``θ0·fᵢ ≤ κᵢ·θ0 + 0.5·κᵢ·x_s,i,R·δ`` with ``δ = θ0·γ_R``. Every
      feasible point with θ0 ≤ 0 is then a point of the *relaxed rows*

          κᵢ·θ0 + 0.5·κᵢ·x_s,i,R·δ + x_d,i·β ≥ −offsetᵢ,   θ0 ≤ 0,

      with δ ∈ ℝ^{|R|} free, which enter the LP with monotonicity and the
      pins. Ranges over the relaxed set enclose the true ones, and the
      relaxation is exact at γ_R = 0.

      - The lower end of a basis coefficient θ_k is min(L₋, L₊): L₋ is
        min θ_k over the relaxed rows, L₊ over monotonicity, the pins and
        θ0 ≥ 0. An infeasible LP contributes +∞; if both are infeasible the
        end is unknown (−∞).
      - Upper ends of basis coefficients come from monotonicity and the
        pins alone: a support row has the positive factor κᵢ·fᵢ on θ0 and
        no entry on θ1, …, θ_{p−1}, so it never bounds them above.
      - β's range comes from the relaxed rows only when every feasible
        point has θ0 ≤ 0, i.e. when max θ0 over monotonicity and the pins
        is ≤ 0.
      - γ_R's range is ``[δ_hi/a, δ_lo/a]`` componentwise, and only when θ0
        is fixed at a < 0 (then δ = a·γ_R exactly). At a = 0 the rows do
        not involve γ, and with θ0 free δ/θ0 is unbounded, so the range is
        unknown in both cases.

    Every other end is unknown, ``(−inf, inf)``. Parameters and return value
    as for :func:`_feasible_ranges`.
    """
    g = rows.support
    p, q_d = g.n_params, g.q_d
    total = g.n_total
    A_mono, b_mono = rows.monotone
    gamma = [p + q_d + k for k in range(g.q_s)]
    fixed_g = [k for k in range(g.q_s) if gamma[k] in pins]
    free_g = [k for k in range(g.q_s) if gamma[k] not in pins]
    gamma_f = np.array([pins[gamma[k]] for k in fixed_g], dtype=np.float64)
    kappa = np.exp(0.5 * (g.X_scale[:, fixed_g] @ gamma_f))
    support = np.zeros((g.n_rows, total), dtype=np.float64)
    support[:, 0] = kappa
    support[:, p : p + q_d] = g.X
    if not free_g:
        A = np.vstack([A_mono, support])
        b = np.concatenate([b_mono, -g.offset])
        return _feasible_ranges(pins, (A, b), indices)

    m = len(free_g)
    e0 = np.zeros((1, total + m), dtype=np.float64)
    e0[0, 0] = 1.0
    A_pad = np.hstack([A_mono, np.zeros((A_mono.shape[0], m))])
    delta = 0.5 * kappa[:, None] * g.X_scale[:, free_g]
    relaxed = _range_lp(
        np.vstack([A_pad, np.hstack([support, delta]), -e0]),
        np.concatenate([b_mono, -g.offset, [0.0]]),
        pins,
    )
    plus = _range_lp(np.vstack([A_pad, e0]), np.concatenate([b_mono, [0.0]]), pins)
    mono = _range_lp(A_pad, b_mono, pins)
    theta0_max = pins[0] if 0 in pins else _lp_end(mono, 0, -1.0)
    nonpositive = theta0_max is not None and theta0_max <= 0.0
    a = pins.get(0)

    def relaxed_range(column: int) -> tuple[float, float]:
        lo, hi = _lp_end(relaxed, column, 1.0), _lp_end(relaxed, column, -1.0)
        if lo is None or hi is None:
            return -np.inf, np.inf
        return lo, hi

    unknown = (-np.inf, np.inf)
    out: dict[int, tuple[float, float]] = {}
    for j in indices:
        if j < p:
            ends = [
                v
                for v in (_lp_end(relaxed, j, 1.0), _lp_end(plus, j, 1.0))
                if v is not None
            ]
            hi = _lp_end(mono, j, -1.0)
            out[j] = (min(ends) if ends else -np.inf, np.inf if hi is None else hi)
        elif j < p + q_d:
            out[j] = relaxed_range(j) if nonpositive else unknown
        elif a is not None and a < 0.0:
            d_lo, d_hi = relaxed_range(total + free_g.index(j - p - q_d))
            out[j] = (d_hi / a, d_lo / a)
        else:
            out[j] = unknown
    return out


def _forced_pass(
    pins: dict[int, float], rows: _RangeRows, n_params: int
) -> dict[int, float]:
    """One pass of Decision 10's width rule over every free coefficient."""
    total = rows.support.n_total if isinstance(rows, _ScaledRows) else rows[0].shape[1]
    ranges = _feasible_ranges(pins, rows, [j for j in range(total) if j not in pins])
    forced: dict[int, float] = {}
    for j, (lo, hi) in ranges.items():
        if not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        if j < n_params:
            right = [i for i in pins if j < i < n_params]
            if not right:
                continue
            c = float(pins[min(right)])
        else:
            # + 0.0 turns the −0.0 of a forced γ = 0/a into 0.0.
            c = 0.5 * (lo + hi) + 0.0
        if hi - lo <= _FORCED_RANGE_TOL * max(1.0, abs(c)):
            forced[j] = c
    return forced


def _forced_coefficients(
    pins: dict[int, float], rows: _RangeRows, n_params: int
) -> dict[int, float]:
    """The free coefficients the pins and support rows force onto one value.

    ADR 0010, Decisions 10 and 12: a free coefficient whose feasible range
    (:func:`_feasible_ranges`) ``[lo, hi]`` satisfies
    ``hi − lo ≤ 1e-8 · max(1, |c|)`` is a fixed coefficient, pinned to c.

    * A basis coefficient θ_j is bounded above only through monotonicity,
      since a support row has a positive entry on θ_0 and none on
      θ_1, …, θ_{p−1}. So ``hi`` is its nearest fixed basis neighbour to
      the right, ``c = c_r``, and c is exactly a pin value.
    * Any other coefficient takes the midpoint ``c = (lo + hi) / 2``: a
      shift coefficient β, and, on scaled support rows with θ0 fixed at
      a < 0, a scaling coefficient γ_k, whose midpoint is ``d_k/a`` with
      ``d_k`` the midpoint of δ_k's range. A row it makes constant is then
      checked against the gate's feasibility tolerance (``forced=`` of the
      constraint builders), not exactly.

    On scaled support rows a first pass that forces θ0 is followed by one
    more with θ0 (and every coefficient forced so far) pinned, since only
    then does γ get a range (Decision 12). A γ of linear rows is never
    forced: no linear row has a non-zero entry on it.

    Parameters
    ----------
    pins:
        ``{index: value}`` of the user's and squeezed pins.
    rows:
        ``(A, b)`` or :class:`_ScaledRows` from :func:`_range_rows`.
    n_params:
        Number of basis coefficients.

    Returns
    -------
    dict[int, float]
        The forced coefficients, none of them in ``pins``; empty without a
        pin (monotonicity leaves the top basis coefficient free above, so
        nothing can be forced and no LP runs).
    """
    if not pins:
        return {}
    forced = _forced_pass(pins, rows, n_params)
    if isinstance(rows, _ScaledRows) and 0 in forced:
        later = _forced_pass({**pins, **forced}, rows, n_params)
        forced.update(later)
    return forced


def _parameter_pins(
    config: OptimizerConfig, n_params: int, rows: _RangeRows | None = None
) -> dict[int, float]:
    """The coefficients :func:`optimize` pins on a non-interaction basis.

    These are the *fixed coefficients* of ADR 0010: ``fixed_params``, then
    ``lower`` on θ[0] and ``upper`` on θ[n_params − 1], then every free basis
    coefficient that monotonicity squeezes between two of them of equal value
    (Decision 9, :func:`_squeezed_coefficients`), then, on a fit with
    exponential support rows, every coefficient that the pins and those rows
    force onto one value (Decisions 10 and 12, :func:`_forced_coefficients`).
    Inference conditions on them (zero covariance, no interval, no degree of
    freedom). The interaction path pins nothing.

    Parameters
    ----------
    config:
        Optimiser configuration, validated by :func:`_validate_parameter_pins`
        when :func:`optimize` uses it, so a ``fixed_params`` entry on index 0
        or ``n_params − 1`` equals ``lower`` / ``upper``. It is not modified.
    n_params:
        Number of basis coefficients, ``basis.order + 1``.
    rows:
        The fit's range rows (:func:`_range_rows`), or ``None`` (default)
        when it has no exponential support rows; then no coefficient is
        forced and the result depends on ``config`` alone.

    Returns
    -------
    dict[int, float]
        ``{index: value}`` into the full ``[θ_b | β | γ]`` vector; empty when
        nothing is pinned.
    """
    pins = _user_pins(config, n_params)
    pins.update(_squeezed_coefficients(pins, n_params))
    if rows is not None:
        pins.update(_forced_coefficients(pins, rows, n_params))
    return pins


def _fixed_params_split(
    fixed_params: dict[int, float],
    total_params: int,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """Split a validated ``fixed_params`` mapping into index/value arrays.

    Used by the SLSQP / trust-constr branch of :func:`optimize` to reduce the
    problem to its free subvector (issue #86).  The auglag path keeps the
    equality-row treatment introduced in #85; inference conditions on the
    pins through the fitted model's fixed indices on both paths (ADR 0010).

    Parameters
    ----------
    fixed_params:
        ``{index: value}`` pin mapping.  Caller is expected to gate on falsy
        values (``if config.fixed_params:``) so an empty dict never reaches
        this function. Validated by :func:`optimize` before dispatch.
    total_params:
        Length of the full parameter vector ``[theta_b | beta | gamma]``.

    Returns
    -------
    tuple
        ``(free_idx, fixed_idx, fixed_vals)``:

        * ``free_idx`` — sorted ``np.intp`` indices NOT pinned.
        * ``fixed_idx`` — sorted ``np.intp`` indices that ARE pinned.
        * ``fixed_vals`` — pin values in the same order as ``fixed_idx``.

    """
    fixed_idx = np.array(sorted(fixed_params.keys()), dtype=np.intp)
    fixed_vals = np.array([float(fixed_params[i]) for i in fixed_idx], dtype=np.float64)
    free_mask = np.ones(total_params, dtype=bool)
    free_mask[fixed_idx] = False
    free_idx = np.flatnonzero(free_mask).astype(np.intp)
    return free_idx, fixed_idx, fixed_vals


def _perturb_and_project(
    theta: NDArray[np.float64],
    n_params: int,
    rng: np.random.Generator,
    scale: float = 0.1,
    nonneg_lower: bool = False,
    support_floor: float = 0.0,
) -> NDArray[np.float64]:
    """Perturb the current parameter vector randomly and re-project to a feasible state.

    This function adds random Gaussian noise to the Bernstein coefficients (theta_b),
    in order to break out of poor local minima, while leaving the beta
    components (if any) unchanged. The perturbed vector is then projected to
    preserve the monotonic non-decreasing constraints.

    Parameters
    ----------
    theta : NDArray[np.float64]
        The current complete parameter vector `[theta_b | beta]`.
    n_params : int
        The length of the `theta_b` sub-vector.
    rng : np.random.Generator
        Initialized NumPy random number generator for normal sampling.
    scale : float, default=0.1
        Scale (standard deviation) of the normal noise added.
    nonneg_lower : bool, default=False
        If True, shift the projected coefficients in parallel so
        ``theta_b[0] >= support_floor`` (needed when
        ``base_distribution="exponential"``).
    support_floor : float, default=0.0
        Lower bound for ``theta_b[0]`` under ``nonneg_lower``:
        ``max(0, max_i(−offset_i))`` from :func:`_support_floor`.  With
        ``β = 0`` (the default start) it makes every exponential support row
        ``theta_b[0] + x_i·β ≥ −offset_i`` feasible (issue #160).

    Returns
    -------
    NDArray[np.float64]
        A valid, non-decreasing parameter vector of identical shape.
    """
    theta_b = theta[:n_params] + rng.normal(0.0, scale, size=n_params)
    theta_b = _project_to_feasible(theta_b)
    if nonneg_lower and theta_b[0] < support_floor:
        theta_b = theta_b - theta_b[0] + support_floor
    if len(theta) > n_params:
        return cast(NDArray[np.float64], np.concatenate([theta_b, theta[n_params:]]))
    return theta_b


def _support_floor(nonneg_lower: bool, offset: NDArray[np.float64] | None) -> float:
    """Lower bound ``c = max(0, max_i(−offset_i))`` for a feasible ``theta_b[0]``.

    Parameters
    ----------
    nonneg_lower : bool
        Whether the exponential support rows are active.
    offset : NDArray[np.float64] | None
        Per-observation offset, or ``None``.

    Returns
    -------
    float
        ``0.0`` unless ``nonneg_lower`` and a non-empty ``offset`` with some
        ``offset_i < 0`` are given.

    Notes
    -----
    The shift-path support rows read ``theta_b[0] + x_i·β ≥ −offset_i``
    (ADR 0005 Decision 1, issue #160).  At ``β = 0`` — the default start —
    every row holds once ``theta_b[0] ≥ c``; the ``max(0, ·)`` keeps the
    pre-#160 lift to ``theta_b[0] ≥ 0``, so ``offset=None`` is unchanged.
    The interaction path computes the same ``c`` for its column lift.
    """
    if not nonneg_lower or offset is None:
        return 0.0
    off = np.asarray(offset, dtype=np.float64)
    if off.size == 0:
        return 0.0
    return max(0.0, float(np.max(-off)))


def _restart_loop(
    theta_init: NDArray[np.float64],
    config: OptimizerConfig,
    perturb_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    run_fn: Callable[[NDArray[np.float64]], Any],
    success_fn: Callable[[Any], bool],
    nll_fn: Callable[[Any], float],
    *,
    verification_fn: Callable[[Any], Verification],
    label: str = "optimizer.py",
    message_fn: Callable[[Any], str] | None = None,
    search: _Search | None = None,
) -> tuple[Any, float, int]:
    """Run the exploration starts, then failure retries if none verifies.

    Every exploration start runs: ``theta_init`` first, then the feasible
    starts in ``search.perturbed`` (a ``None`` start is recorded as not run).
    No start ends exploration early. Only when no exploration start is
    verified do at most ``max_restarts`` failure retries perturb ``theta_init``
    with ``perturb_fn``; the first verified retry ends them. Candidates from
    all runs are ranked by :func:`_candidate_rank`: verified, then finite and
    feasible, each by original NLL; ties keep the earlier run. ``success_fn``
    (the raw backend status) is retained for diagnostics only.

    ``nll_fn`` must evaluate the unpenalised likelihood; ``verification_fn``
    checks the full returned point against the common anchor and all rows.
    Numerical failures and unusable candidates are skipped. If none survives,
    raise rather than presenting an invalid fallback as a fitted solution.

    Returns ``(best_result, original_nll, n_restarts_used)``, where
    ``n_restarts_used`` counts failure retries. Backend result objects and
    their raw statuses are left unchanged. Per-start outcomes go to
    ``search.records``. With no perturbed starts (``K = 1``) this is the
    single-start loop: attempt 0, then retries until one verifies.
    """
    if search is None:
        search = _Search()
    search.records.clear()
    budget = 1 + len(search.perturbed)
    best_result: Any = None
    best_rank = (2, np.inf)
    last_failure = "no finite, feasible candidate"

    def attempt(
        theta_try: NDArray[np.float64], name: str, of: str
    ) -> tuple[StartStatus, float]:
        nonlocal best_result, best_rank, last_failure
        try:
            result = run_fn(theta_try)
        except LinAlgError as exc:
            last_failure = repr(exc)
            if config.verbose:
                warnings.warn(
                    f"{label}: {name} hit {exc!r}; retrying",
                    RuntimeWarning,
                    stacklevel=3,
                )
            return "failed", np.nan

        nll = np.nan
        try:
            nll = float(nll_fn(result))
            evidence = verification_fn(result)
            rank = _candidate_rank(nll, evidence)
            last_failure = str(evidence["reason"])
        except (InfeasibleParameterError, FloatingPointError, LinAlgError) as exc:
            rank = (2, np.inf)
            last_failure = str(exc)
        if rank[0] == 2:
            if config.verbose:
                warnings.warn(
                    f"{label}: {name} has nonfinite original NLL "
                    f"or failed final feasibility; discarding it ({last_failure})",
                    RuntimeWarning,
                    stacklevel=3,
                )
            return "unusable", np.nan

        if rank < best_rank:
            best_rank, best_result = rank, result
        if rank[0] == 0:
            return "verified", nll
        if config.verbose and message_fn is not None:
            warnings.warn(
                f"{label}: {name}/{of} "
                f"did not converge — {message_fn(result)} "
                f"(raw success={success_fn(result)}; {last_failure})",
                RuntimeWarning,
                stacklevel=3,
            )
        return "unverified", nll

    # With K = 1 the start and retries keep their historical names.
    single = budget == 1
    total = str(config.max_restarts + 1 if single else budget)
    start = theta_init.copy()
    status, nll = attempt(start, "attempt 1" if single else "start 1", total)
    search.records.append((0.0, start, status, nll))
    for k, (radius, perturbed) in enumerate(search.perturbed, start=2):
        if perturbed is None:
            search.records.append((radius, None, "not run", np.nan))
            continue
        status, nll = attempt(perturbed.copy(), f"start {k}", total)
        search.records.append((radius, perturbed.copy(), status, nll))

    n_restarts_used = 0
    if best_rank[0] != 0:
        retries_total = str(config.max_restarts + 1 if single else config.max_restarts)
        for retry in range(1, config.max_restarts + 1):
            n_restarts_used = retry
            name = f"attempt {retry + 1}" if single else f"failure retry {retry}"
            status, _ = attempt(perturb_fn(theta_init), name, retries_total)
            if status == "verified":
                break

    if best_result is None:
        attempted = budget - sum(r[2] == "not run" for r in search.records)
        not_run = budget - attempted
        skipped = f" ({not_run} exploration starts not run)" if not_run else ""
        raise _NoUsableCandidate(
            f"{label}: no finite, feasible candidate after "
            f"{attempted + n_restarts_used} optimisation attempts{skipped}. "
            f"Last failure: {last_failure}"
        )
    return best_result, float(best_rank[1]), n_restarts_used


_ALL_FIXED_MESSAGE = (
    "every coefficient is fixed: the pinned point is evaluated without a solver run"
)


def _evaluate_all_fixed(
    pins: dict[int, float],
    total_params: int,
    original: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    weight_sum: float,
) -> OptimizationResult:
    """The result of a fit whose pins cover every coefficient (#243).

    Nothing is estimated, so, as R ``mlt(fixed=)`` does, the pinned point is
    evaluated: θ is the pins exactly, on every solver and every pin source,
    with no iterative solve, no exploration start and no failure retry. The
    gate certifies it on full θ with the pins as equality rows; every
    constraint row touches only fixed coefficients, so it was checked and
    dropped before this point (ADR 0010, Decision 7).

    Raises
    ------
    RuntimeError
        If the pinned point is not a usable candidate: its original NLL is
        not finite (for example a flat ``h`` with exact observations), or it
        fails final feasibility.
    """
    theta = np.empty(total_params, dtype=np.float64)
    theta[list(pins)] = list(pins.values())
    try:
        nll = float(original(theta)[0])
        evidence = verification_fn(theta)
        rank = _candidate_rank(nll, evidence)
        reason = str(evidence["reason"])
    except _SCORING_ERRORS as exc:
        rank, reason = (2, np.inf), str(exc)
    if rank[0] == 2:
        raise RuntimeError(
            f"optimizer.py: {_ALL_FIXED_MESSAGE}, and it has no finite "
            f"original likelihood or fails final feasibility. Last failure: "
            f"{reason}"
        )
    status: StartStatus = "verified" if rank[0] == 0 else "unverified"
    search = _Search(weight_sum=weight_sum)
    search.records.append((0.0, theta.copy(), status, nll))
    return OptimizationResult(
        theta=theta,
        log_likelihood=-nll,
        converged=status == "verified",
        n_iter=0,
        n_restarts=0,
        solver_message=_ALL_FIXED_MESSAGE,
        verification=evidence,
        search=search.diagnostics(),
    )


def _solver_fallback(
    auglag: OptimizationResult | None,
    auglag_error: _NoUsableCandidate | None,
    auglag_search: SearchDiagnostics,
    run_fallback: Callable[[], OptimizationResult],
) -> OptimizationResult:
    """Run the trust-constr fallback of ADR 0016 and select the returned point.

    ``auglag`` is auglag's finalised, unverified result, or ``None`` when its
    search had no usable candidate (``auglag_error``). The fallback's result
    competes with it under :func:`_candidate_rank`: a better rank wins, and a
    tie keeps auglag's point. The winner's diagnostics are returned with
    ``search`` set to auglag's search, ``fallback_search`` to the fallback's,
    ``solver`` to the winner and a ``solver_message`` naming both solvers.

    Raises
    ------
    RuntimeError
        If neither auglag nor the fallback has a usable candidate; chained
        from the fallback's failure.
    """
    try:
        fallback = run_fallback()
    except _NoUsableCandidate as exc:
        if auglag is None:
            raise RuntimeError(
                "optimizer.py: no usable candidate from auglag or from its "
                f"trust-constr fallback (ADR 0016). auglag: {auglag_error} "
                f"trust-constr: {exc}"
            ) from exc
        auglag.solver_message = (
            f"{auglag.solver_message} The trust-constr fallback (ADR 0016) found "
            f"no usable candidate: {exc}"
        )
        return auglag

    if auglag is None:
        why = f"no usable candidate: {auglag_error}"
    else:
        evidence = auglag.verification or {}
        why = f"{evidence.get('verdict')}: {auglag.solver_message}"
        rank_auglag = _candidate_rank(-auglag.log_likelihood, evidence)
        rank_fallback = _candidate_rank(
            -fallback.log_likelihood, fallback.verification or {}
        )
        if not rank_fallback < rank_auglag:
            auglag.fallback_search = fallback.search
            auglag.solver_message = (
                f"{auglag.solver_message} The trust-constr fallback (ADR 0016) "
                f"did not do better: {fallback.solver_message}"
            )
            return auglag
    fallback.fallback_search = fallback.search
    fallback.search = auglag_search
    fallback.solver = "trust-constr"
    fallback.solver_message = (
        f"auglag found no verified candidate ({why}); trust-constr fallback "
        f"(ADR 0016): {fallback.solver_message}"
    )
    return fallback


def optimize(
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None = None,
    censoring: CensoringType = CensoringType.NONE,
    config: OptimizerConfig | None = None,
    base_distribution: BaseDistribution = "normal",
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> OptimizationResult:
    """Fit Bernstein transformation model parameters by maximising log-likelihood.

    Parameters
    ----------
    basis:
        :class:`~mltpy.basis.BernsteinBasis` instance defining the response
        transformation.
    y:
        Observations — plain ``NDArray`` for exact data, or
        :class:`~mltpy.variables.CensoredData` for censored data.
    X:
        Optional covariate matrix, shape (n, q).  If given, the last
        ``q`` entries of the returned ``theta`` are regression coefficients.
    censoring:
        Censoring type; passed through to the likelihood.
    config:
        Optimisation settings.  Defaults to :class:`OptimizerConfig` with
        all defaults.
    base_distribution:
        Base distribution ``F`` of ``h(Y | x)``; default ``"normal"``.
    weights:
        Optional finite, non-negative per-observation weights, shape ``(n,)``,
        with at least one positive entry. Solvers use unit-sum weights;
        reported likelihood and statistical inference retain the original scale.
    offset:
        Optional per-observation offset, shape ``(n,)``.  Added to ``h``
        before distribution calls on every likelihood evaluation.
    scaling:
        Optional scaling design, shape ``(n, q_s)``, for the factor
        ``exp(0.5·x_s·γ)`` on ``h_0(y)`` (ADR 0002).

    Returns
    -------
    :class:`OptimizationResult`
        Contains the optimised parameters, convergence status, and diagnostics.
        Verified candidates take priority, then original likelihood. If none
        verifies, the lowest-NLL finite, feasible attempt is returned with
        ``converged=False``; ``model.fit()`` emits a convergence warning.
        When ``lower``, ``upper`` and ``fixed_params`` together pin every
        coefficient, no solver runs: ``theta`` is the pins, certified by the
        gate, with ``n_iter = 0``, one search record and no backend
        diagnostics, on every solver (ADR 0010, Decision 8).

    Raises
    ------
    TypeError
        If ``config.search_budget`` is neither an integer nor ``"auto"``, or
        ``config.random_state`` is a string other than ``"auto"``.
    ValueError
        If ``y`` has no observations (checked first, on every solver and
        basis path), censored rows contradict ``censoring``, weights are
        invalid, ``config.search_budget < 1``, or boundary and
        fixed-parameter pins are nonfinite, out of range or inconsistent with
        each other or monotonicity; or, as
        :class:`~mltpy.constraints.ConstantRowError`, if the pins violate a
        constraint row they fix entirely, such as ``lower`` below the
        exponential support floor. All are raised before solver setup.
    RuntimeError
        If no attempt has finite original likelihood and passes final
        feasibility; with every coefficient pinned, if the pinned point does
        not.
    NotImplementedError
        For an :class:`~mltpy.basis.InteractionBasis` when ``y`` is a
        :class:`~mltpy.variables.CensoredData` with censored rows or
        truncation bounds (the interaction likelihood is exact-data only),
        when ``scaling`` is combined with
        ``base_distribution="exponential"``, or when ``config.fixed_params``,
        ``config.lower`` or ``config.upper`` is set; and on any basis when
        ``scaling`` is combined with truncation bounds.

    Notes
    -----
    On the shift basis ``scaling`` combined with
    ``base_distribution="exponential"`` fits on every solver.  The support
    rule ``θ_b[0]·exp(0.5·x_s,i·γ) + x_i·β ≥ −offset_i`` collapses to the
    linear row ``θ_b[0] ≥ 0`` without a shift block and with a zero offset
    (issue #114); otherwise it is non-linear in ``γ`` (ADR 0005 Decision 2):
    auglag carries it as its nonlinear inequality block (issue #115), SLSQP
    as an ``ineq`` dict and trust-constr as a ``NonlinearConstraint`` with
    the analytic Jacobian and Hessian (issue #116).
    """
    return _optimize(
        basis,
        y,
        X,
        censoring,
        config,
        base_distribution,
        weights,
        offset,
        scaling,
    )


def _optimize(
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None = None,
    censoring: CensoringType = CensoringType.NONE,
    config: OptimizerConfig | None = None,
    base_distribution: BaseDistribution = "normal",
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    theta_start: NDArray[np.float64] | None = None,
) -> OptimizationResult:
    """:func:`_optimize_held` inside the per-call Bernstein design holder.

    :func:`optimize` goes through here, so a direct optimizer call holds its
    design too; ``fit`` and ``confint`` open the holder first, and this
    reuses it (#219).
    """
    with _bernstein_design_holder():
        return _optimize_held(
            basis,
            y,
            X,
            censoring,
            config,
            base_distribution,
            weights,
            offset,
            scaling,
            theta_start=theta_start,
        )


def _optimize_held(
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None = None,
    censoring: CensoringType = CensoringType.NONE,
    config: OptimizerConfig | None = None,
    base_distribution: BaseDistribution = "normal",
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    theta_start: NDArray[np.float64] | None = None,
) -> OptimizationResult:
    """:func:`optimize` with an optional first-attempt start (shift basis only).

    ``theta_start`` replaces the package start of attempt 0, with
    ``fixed_params`` entries overwritten by their pins; exploration starts
    and failure retries perturb it, and no linear start is added (ADR 0013).
    A start that violates a constraint row once pinned is replaced by its
    pin-aware projection (:func:`_project_shift_start`, as for exploration
    starts); a feasible one is used unchanged (#242). The same holds for the
    linear start, which ignores ``fixed_params`` (#246). The verification
    anchor stays the default start, so certificates do not depend on where a
    fit started. Profile-likelihood refits use this to warm-start from the
    MLE. On trust-constr, which does not keep a start with active rows, the
    polished start competes with attempt 0's point (ADR 0012, Decision 10).

    Raises
    ------
    ValueError
        If ``theta_start`` does not have ``total_params`` finite entries.
    NotImplementedError
        If ``theta_start``, ``config.fixed_params``, ``config.lower`` or
        ``config.upper`` is given with an
        :class:`~mltpy.basis.InteractionBasis`.
    """
    # Fail fast for unsupported base distributions before entering scipy.
    dist = _get_dist(base_distribution)
    n = int(y.n) if isinstance(y, CensoredData) else len(y)
    _validate_nonempty(n)
    weights, offset = _validate_weights_offset(weights, offset, n)
    _validate_likelihood_input(basis, y, X, weights, scaling, censoring)
    if config is None:
        config = OptimizerConfig()
    _validate_search_budget(config.search_budget)
    _validate_random_state(config.random_state)
    _validate_solver_fallback(config.solver_fallback)
    # ADR 0007: a truncated fit searches K = 5 starts with a fixed seed.
    config, random_seed = _resolve_search(config, _is_truncated_fit(y, weights))

    if isinstance(basis, InteractionBasis):
        if scaling is not None and base_distribution == "exponential":
            # ADR 0003, Decision 5 — the exponential link's support row
            # becomes non-linear in γ per interacting column; carried over
            # from ADR 0002 Decision 3.
            raise NotImplementedError(
                "scaling= is not supported with base_distribution='exponential' "
                "(see docs/adr/0003-scaling-with-interaction.md, Decision 5)."
            )
        if config.fixed_params:
            # Issue #85 — fixed_params currently lives only on the shift /
            # auglag path.  Generalising to vec_C(Θ) indices needs an
            # explicit decision (column-vs-row layout, Kronecker padding),
            # so we defer until that ADR lands.
            raise NotImplementedError(
                "fixed_params= is not supported with InteractionBasis "
                "(auglag shift-basis path only in this release)."
            )
        if config.lower is not None or config.upper is not None:
            # Issue #244 — lower / upper pin θ[0] and θ[-1] of the shift
            # layout; on vec_C(Θ) those are single entries of Θ's boundary
            # rows, so they share the deferral of fixed_params (issue #85)
            # instead of being silently ignored.
            given = [
                f"{name}={value!r}"
                for name, value in (("lower", config.lower), ("upper", config.upper))
                if value is not None
            ]
            raise NotImplementedError(
                "lower= and upper= are not supported with InteractionBasis "
                f"(expected None for both, got {', '.join(given)}); pinning "
                "coefficients of vec_C(Θ) needs its own design decision."
            )
        if theta_start is not None:
            raise NotImplementedError(
                "theta_start is not supported with InteractionBasis."
            )
        result = _optimize_interaction(
            basis=basis,
            y=y,
            X=X,
            config=config,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            nonneg_lower=base_distribution == "exponential",
        )
        result.random_seed = random_seed
        result.solver = config.solver
        return result

    # ADR 0005 Decision 2 — under scaling the exponential support rule
    # h(a|x_i) ≥ 0 reads θ_b[0]·f_i + x_i·β ≥ −offset_i with
    # f_i = exp(0.5·x_s,i·γ).  Without a shift block and with a zero offset
    # it collapses to the linear row θ_b[0] ≥ 0 (issue #114); every other
    # case is the nonlinear block, which every solver carries: auglag as
    # ``nonlinear_ineq`` (issue #115), SLSQP / trust-constr natively
    # (issue #116).
    q_s = scaling.shape[1] if scaling is not None else 0
    n_params = basis.order + 1
    total_params = n_params + (X.shape[1] if X is not None else 0) + q_s
    _validate_parameter_pins(config, n_params, total_params)
    # ADR 0010 Decision 9: a squeezed coefficient is fixed. It joins the
    # local config's ``fixed_params``, so every solver path pins it, as it
    # pins the user's; the caller's config is untouched.
    squeezed = _squeezed_coefficients(_user_pins(config, n_params), n_params)
    if squeezed:
        config = replace(
            config,
            fixed_params=dict(
                sorted({**(config.fixed_params or {}), **squeezed}.items())
            ),
        )
    nonneg_lower = base_distribution == "exponential"
    # ADR 0010 Decisions 10 and 12: on a fit with exponential support rows
    # (linear, or the relaxation of the scaled rows) and a pin, a coefficient
    # they force onto one value is fixed too. It joins the local config like
    # a squeezed one; the fallback refit gets the config without it and
    # derives the same set.
    unforced_config = config
    forced: dict[int, float] = {}
    if config.fixed_params or config.lower is not None or config.upper is not None:
        support_rows = _range_rows(
            n_params,
            total_params,
            nonneg_lower=nonneg_lower,
            X=X,
            offset=offset,
            q_s=q_s,
            X_scale=scaling,
        )
        if support_rows is not None:
            pinned = _parameter_pins(config, n_params)
            forced = {
                k: v
                for k, v in _parameter_pins(config, n_params, support_rows).items()
                if k not in pinned
            }
    if forced:
        config = replace(
            config,
            fixed_params=dict(
                sorted({**(config.fixed_params or {}), **forced}.items())
            ),
        )

    rng = _search_rng(config)

    # Exponential support rows read θ_b[0] + x_i·β ≥ −offset_i (issue #160).
    # At the default β = 0 they all hold once θ_b[0] ≥ c = max(0,
    # max_i(−offset_i)); the start is lifted there in parallel, keeping θ_b
    # strictly increasing (issue #165), unless θ_b[0] is pinned by ``lower``.
    support_floor = _support_floor(nonneg_lower, offset)
    theta_init = _initial_theta(
        n_params,
        X,
        lower=config.lower,
        upper=config.upper,
        q_s=q_s,
        support_floor=support_floor,
    )

    anchor = theta_init.copy()
    if theta_start is not None:
        start = np.asarray(theta_start, dtype=np.float64)
        if start.shape != (total_params,) or not np.isfinite(start).all():
            raise ValueError(
                f"theta_start must hold {total_params} finite values; got "
                f"shape {start.shape}."
            )
        theta_init = start.copy()
    pins = _parameter_pins(config, n_params)
    # ADR 0010 Decision 7: rows that touch only fixed coefficients are
    # validated here, before solver setup, and dropped; the gate judges the
    # reduced row set, as every solver path solves it.
    cm = build_constraint_matrices(
        n_params,
        lower=None
        if config.fixed_params and 0 in config.fixed_params
        else config.lower,
        upper=None
        if config.fixed_params and n_params - 1 in config.fixed_params
        else config.upper,
        total_params=total_params,
        nonneg_lower=nonneg_lower,
        X=X if nonneg_lower else None,
        offset=offset if nonneg_lower else None,
        q_s=q_s,
        X_scale=scaling if nonneg_lower else None,
        fixed=pins,
        forced=forced,
    )
    if config.fixed_params:
        indices = list(config.fixed_params)
        cm = replace(
            cm,
            C_eq=np.vstack([cm.C_eq, np.eye(total_params)[indices]]),
            d_eq=np.r_[cm.d_eq, list(config.fixed_params.values())],
        )
        anchor[indices] = list(config.fixed_params.values())

    # #220: the censoring groups' masks and row slices do not depend on θ;
    # they are prepared once here and reach every evaluation of this fit only
    # through its closures, so nothing holds them once it returns.
    design = _CensoredDesign.build(y, censoring, X, weights, offset, scaling)

    def original(t: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        return cast(
            tuple[float, NDArray[np.float64]],
            _negative_log_likelihood_from_dist(
                t,
                basis,
                y,
                X,
                censoring,
                True,
                dist,
                weights=weights,
                offset=offset,
                scaling=scaling,
                design=design,
            ),
        )

    def feasible_start(t: NDArray[np.float64]) -> NDArray[np.float64]:
        """``t`` if it satisfies every row once pinned, else its projection.

        #242: a start whose pins break a row, such as a profile refit's warm
        start with θ_j pinned past a neighbour, can leave the likelihood's
        domain; trust-constr then drops its exact Hessian for SciPy's BFGS.
        Such a start goes through the projection exploration starts use. A
        feasible start is returned unchanged.
        """
        pinned = t.copy()
        if pins:
            pinned[list(pins)] = list(pins.values())
        if primal_violation(pinned, cm, anchor) <= _START_FEASIBILITY_TOL:
            return t
        return _project_shift_start(t, n_params, pins, cm)

    # #242 for a given start, #246 for the linear start, which ignores
    # ``fixed_params``: a start the pins make infeasible is projected. The
    # verification anchor stays the unprojected linear start.
    theta_init = feasible_start(theta_init)

    def project(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return _project_shift_start(t, n_params, pins, cm)

    def start_feasible(t: NDArray[np.float64]) -> bool:
        return primal_violation(t, cm, anchor) <= _START_FEASIBILITY_TOL

    # ADR 0013: a truncated fit with exact responses starts from R's
    # data-driven start, pinned and projected; the linear start is kept as
    # exploration start 2. A caller-supplied start replaces both.
    linear_start: NDArray[np.float64] | None = None
    if theta_start is None and _uses_data_driven_start(y, weights, scaling):
        data_driven = _data_driven_start(
            basis,
            cast(CensoredData, y),
            X,
            weights,
            offset,
            dist,
        )
        if data_driven is not None:
            data_driven = project(data_driven)
            if np.isfinite(data_driven).all() and start_feasible(data_driven):
                linear_start = theta_init.copy()
                linear_start[list(pins)] = list(pins.values())
                theta_init = data_driven

    # ADR 0018: the gate judges the points of a Laplace kink fit with the
    # kink certificate where the smooth gate does not apply, whatever
    # ``config.polish`` is. ADR 0008, amendment of 2026-12-08: the fit's polish
    # is the kink-aware one on the same candidates and smooth part.
    kink_rows: LaplaceKinkRows | None = None
    kink_gate: KinkGate | None = None
    if base_distribution == "laplace":
        obj_weights, _ = _solver_weights(weights, n)
        kink_rows = laplace_kink_rows(basis, y, X, obj_weights, offset, scaling, pins)
        if kink_rows is not None:
            smooth_part = _shift_polish_problem(
                basis,
                y,
                X,
                censoring,
                dist,
                obj_weights,
                offset,
                scaling,
                cm,
                kink_rows,
                design=design.reweighted(obj_weights),
            ).fun
            kink_gate = KinkGate(kink_rows, lambda t: smooth_part(t)[1])

    def verification(t: NDArray[np.float64]) -> Verification:
        return _verify_point(
            t,
            original,
            cm,
            anchor,
            float(n if weights is None else weights.sum()),
            kink=kink_gate,
            # Exponential ordinal cutpoints have no support row keeping them
            # off the h = 0 kink (ADR 0015, Decision 4).
            smooth_class=not (
                base_distribution == "exponential" and isinstance(basis, OrdinalBasis)
            ),
        )

    if len(pins) == total_params:
        # #243: nothing is free. SciPy must not see the empty free subvector
        # of the fixed_params reduction (it aborted the process in LAPACK),
        # and no solver has anything to do.
        result = _evaluate_all_fixed(
            pins,
            total_params,
            original,
            verification,
            float(n if weights is None else weights.sum()),
        )
        result.random_seed = random_seed
        return result

    center = theta_init.copy()
    center[list(pins)] = list(pins.values())
    budget = _resolved_budget(config)
    explore_rng = _exploration_rng(rng, budget)
    perturbed: list[tuple[float, NDArray[np.float64] | None]]
    if linear_start is None:
        perturbed = _draw_starts(center, budget, explore_rng, project, start_feasible)
    else:
        # ADR 0013, Decision 4: the data-driven start, the linear start, then
        # perturbations of the data-driven start from the start of the radius
        # cycle. The child stream is spawned as before, so failure retries
        # draw what they draw at K = 1.
        perturbed = [(0.0, linear_start)][: budget - 1] + _draw_starts(
            center, budget - 1, explore_rng, project, start_feasible
        )
    search = _Search(
        perturbed=perturbed,
        weight_sum=float(n if weights is None else weights.sum()),
    )
    # Every usable attempt of every solver gets the kink-aware polish.
    kink = kink_rows if config.polish else None

    if config.solver == "auglag":
        # ADR 0016: a walled fit whose auglag search verifies nothing, or
        # yields no usable candidate, falls back to trust-constr.
        fallback = config.solver_fallback and _walled_fit(
            basis, y, weights, base_distribution
        )

        def trust_constr_fit() -> OptimizationResult:
            # The fit solver="trust-constr" runs with this resolved config:
            # same start, K, seed and failure retries (Decision 3).
            return _optimize(
                basis,
                y,
                X,
                censoring,
                replace(unforced_config, solver="trust-constr", solver_fallback=False),
                base_distribution,
                weights,
                offset,
                scaling,
                theta_start=theta_start,
            )

        try:
            result = _optimize_auglag(
                basis=basis,
                y=y,
                X=X,
                censoring=censoring,
                config=config,
                dist=dist,
                base_distribution=base_distribution,
                weights=weights,
                offset=offset,
                n_params=n_params,
                total_params=total_params,
                nonneg_lower=nonneg_lower,
                support_floor=support_floor,
                rng=rng,
                theta_init=theta_init,
                scaling=scaling,
                verification_fn=verification,
                search=search,
                forced=frozenset(forced),
                kink=kink,
                design=design,
            )
        except _NoUsableCandidate as exc:
            if not fallback:
                raise
            return _solver_fallback(
                None,
                exc,
                search.diagnostics(),
                trust_constr_fit,
            )
        result.random_seed = random_seed
        result.verification = verification(result.theta)
        result.converged = result.verification["verdict"] == "verified"
        result.search = search.diagnostics()
        result.solver = "auglag"
        if not fallback or result.converged:
            return result
        return _solver_fallback(
            result,
            None,
            result.search,
            trust_constr_fit,
        )
    else:
        result = _optimize_scipy(
            basis=basis,
            y=y,
            X=X,
            censoring=censoring,
            config=config,
            dist=dist,
            base_distribution=base_distribution,
            weights=weights,
            offset=offset,
            n_params=n_params,
            total_params=total_params,
            nonneg_lower=nonneg_lower,
            support_floor=support_floor,
            rng=rng,
            theta_init=theta_init,
            scaling=scaling,
            verification_fn=verification,
            cm=cm,
            search=search,
            retry_start=feasible_start,
            forced=frozenset(forced),
            kink=kink,
            warm_start=theta_start is not None,
            design=design,
        )

    result.random_seed = random_seed
    result.verification = verification(result.theta)
    result.converged = result.verification["verdict"] == "verified"
    result.search = search.diagnostics()
    result.solver = config.solver
    return result


def _optimize_scipy(
    *,
    basis: BernsteinBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    censoring: CensoringType,
    config: OptimizerConfig,
    dist: DistOps,
    base_distribution: BaseDistribution,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    n_params: int,
    total_params: int,
    nonneg_lower: bool,
    support_floor: float,
    rng: np.random.Generator,
    theta_init: NDArray[np.float64],
    scaling: NDArray[np.float64] | None = None,
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    cm: ConstraintMatrices,
    search: _Search | None = None,
    retry_start: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    forced: frozenset[int] = frozenset(),
    kink: LaplaceKinkRows | None = None,
    warm_start: bool = False,
    design: _CensoredDesign | None = None,
) -> OptimizationResult:
    """SLSQP / trust-constr optimisation path for the shift basis.

    Sibling of :func:`_optimize_auglag` and :func:`_optimize_interaction`:
    builds the linear constraints, applies the issue-#86 ``fixed_params``
    reduction (pinned indices eliminated from the free subvector), and drives
    the shared :func:`_restart_loop`.  The inner solver is scipy's ``minimize``
    with ``method=config.solver``.  ``retry_start`` maps a failure-retry
    start whose re-applied pins break a row onto a feasible one (#242).
    ``cm`` holds the rows the gate judges in full-θ coordinates, with the
    ``fixed_params`` pins as equality rows; trust-constr's active-set polish
    (ADR 0012) solves on them. ``forced`` names the pins that are forced
    coefficients (ADR 0010, Decision 10), whose constant rows are checked
    against the gate's tolerance. ``kink`` holds the kink candidates of a
    Laplace kink fit: every usable attempt then gets the SLSQP refinement
    where it runs, and the kink-aware active-set polish from its result
    (ADR 0008, amendment of 2026-12-08, Decision 4). ``warm_start`` marks
    ``theta_init`` as the caller's: on trust-constr it then competes with
    attempt 0's point (:func:`_warm_start_competes`; ADR 0012, Decision 10).
    ``design`` holds the fit's prepared rows with the caller's ``weights``;
    the solver-weight evaluations use it reweighted (#220).
    """
    # This path only ever runs for the two scipy solvers; narrow the type so
    # the overloaded ``build_constraints`` matches (auglag is dispatched away
    # before we get here).
    solver = cast("Literal['slsqp', 'trust-constr']", config.solver)
    # Exponential has support [0, ∞); enforce h(a|x_i) >= 0 with the offset
    # included (ADR 0005 Decision 1, issue #160).  Without covariates this
    # reduces to theta_b[0] >= max_i(-offset_i); with covariates we add one
    # linear inequality per training row: theta_b[0] + X_i @ beta >= -offset_i.
    # Under scaling with no shift block and a zero offset it is
    # theta_b[0] >= 0 (issue #114); otherwise the rows
    # theta_b[0]·exp(0.5·x_s,i·γ) + X_i @ beta >= -offset_i are non-linear in
    # γ and enter natively — an SLSQP ``ineq`` dict or a trust-constr
    # ``NonlinearConstraint`` with the analytic Jacobian (issue #116).
    constraints = build_constraints(
        n_params,
        # A boundary eliminated by fixed_params would leave a zero equality row.
        lower=None
        if config.fixed_params and 0 in config.fixed_params
        else config.lower,
        upper=(
            None
            if config.fixed_params and n_params - 1 in config.fixed_params
            else config.upper
        ),
        solver=solver,
        total_params=total_params,
        nonneg_lower=nonneg_lower,
        X=X if nonneg_lower else None,
        offset=offset if nonneg_lower else None,
        q_s=scaling.shape[1] if scaling is not None else 0,
        X_scale=scaling if nonneg_lower else None,
        # ADR 0010 Decision 7: the row set the gate judges (_optimize).
        fixed=_parameter_pins(config, n_params),
        forced=forced,
    )

    true_nll = _make_true_nll(
        basis, y, X, censoring, dist, weights, offset, scaling, design=design
    )

    # fixed_params (issue #86) — reduction approach for the scipy paths.
    # Rather than appending equality constraints (the auglag treatment, #85),
    # the pinned indices are eliminated from the optimisation problem
    # altogether: scipy sees a smaller objective on theta_free and a
    # constraint matrix sliced to the free columns, with the constant
    # contribution of the pinned values absorbed into the right-hand side.
    # The pin then holds to machine precision regardless of solver tolerance,
    # and SLSQP avoids its known mixed-equality+inequality weakness.
    free_idx: NDArray[np.intp] | None = None
    fixed_idx: NDArray[np.intp] | None = None
    fixed_vals: NDArray[np.float64] | None = None
    if config.fixed_params:
        free_idx, fixed_idx, fixed_vals = _fixed_params_split(
            config.fixed_params, total_params
        )
        theta_init[fixed_idx] = fixed_vals

    # Only solver callbacks use F; candidate scoring retains the original NLL.
    n = int(y.n) if isinstance(y, CensoredData) else len(y)
    obj_weights, weight_sum = _solver_weights(weights, n)
    obj_design = None if design is None else design.reweighted(obj_weights)
    obj_true_nll = _make_true_nll(
        basis, y, X, censoring, dist, obj_weights, offset, scaling, design=obj_design
    )

    obj = _make_objective(
        basis,
        y,
        X,
        censoring,
        config.use_gradient,
        base_distribution=base_distribution,
        dist=dist,
        weights=obj_weights,
        offset=offset,
        scaling=scaling,
        design=obj_design,
    )
    jac = True if config.use_gradient else None
    # Observation-wise exponential support rows (linear shift rows or the
    # scaled nonlinear block) select sparse trust-constr (#210) and, ahead
    # of the SLSQP refinement, the active-set polish (ADR 0012).
    sparse_jacobian = (
        solver == "trust-constr"
        and nonneg_lower
        and (
            (X is not None and X.shape[1] > 0)
            or any(isinstance(c, NonlinearConstraint) for c in constraints)
        )
    )
    options = _scipy_options(config, sparse_jacobian=sparse_jacobian)

    obj_used: Callable[[NDArray[np.float64]], Any] = obj
    constraints_used: Any = constraints
    if free_idx is not None and fixed_idx is not None and fixed_vals is not None:
        _free_idx = free_idx
        _fixed_idx = fixed_idx
        _fixed_vals = fixed_vals

        def _reconstruct(theta_free: NDArray[np.float64]) -> NDArray[np.float64]:
            full = np.empty(total_params, dtype=np.float64)
            full[_free_idx] = theta_free
            full[_fixed_idx] = _fixed_vals
            return full

        if config.use_gradient:

            def obj_used(
                tf: NDArray[np.float64], _o: Any = obj, _fi: Any = _free_idx
            ) -> Any:
                res = _o(_reconstruct(tf))
                if isinstance(res, tuple):
                    nll, grad = res
                    return nll, np.asarray(grad)[_fi]
                return res
        else:

            def obj_used(tf: NDArray[np.float64], _o: Any = obj) -> Any:
                return _o(_reconstruct(tf))

        if config.solver == "slsqp":

            def _wrap_dict(d: dict[str, Any]) -> dict[str, Any]:
                f, j, t = d["fun"], d["jac"], d["type"]
                return {
                    "type": t,
                    "fun": lambda tf, _f=f: _f(_reconstruct(tf)),
                    "jac": lambda tf, _j=j: np.asarray(_j(_reconstruct(tf)))[
                        ..., _free_idx
                    ],
                }

            constraints_used = [_wrap_dict(d) for d in constraints]
        else:  # trust-constr

            def _slice_lc(
                lc: LinearConstraint | NonlinearConstraint,
            ) -> LinearConstraint | NonlinearConstraint:
                if isinstance(lc, NonlinearConstraint):
                    # Scaled exponential support rows (issue #116): evaluate
                    # on the full θ, keep the free columns of the Jacobian
                    # and the free block of the Hessian term.
                    f, j, hs = lc.fun, lc.jac, lc.hess
                    free_block = np.ix_(_free_idx, _free_idx)
                    return NonlinearConstraint(
                        lambda tf, _f=f: _f(_reconstruct(tf)),
                        lc.lb,
                        lc.ub,
                        jac=lambda tf, _j=j: np.asarray(_j(_reconstruct(tf)))[
                            :, _free_idx
                        ],
                        hess=lambda tf, v, _h=hs: np.asarray(_h(_reconstruct(tf), v))[
                            free_block
                        ],
                    )
                A = np.atleast_2d(np.asarray(lc.A, dtype=np.float64))
                shift = A[:, _fixed_idx] @ _fixed_vals  # shape (m,)
                lb_arr = (
                    np.broadcast_to(
                        np.asarray(lc.lb, dtype=np.float64), shift.shape
                    ).astype(np.float64)
                    - shift
                )
                ub_arr = (
                    np.broadcast_to(
                        np.asarray(lc.ub, dtype=np.float64), shift.shape
                    ).astype(np.float64)
                    - shift
                )
                return LinearConstraint(A[:, _free_idx], lb=lb_arr, ub=ub_arr)

            constraints_used = [_slice_lc(lc) for lc in constraints]

    if sparse_jacobian:
        # Convert after pin reduction so SciPy never builds a dense slack block.
        for constraint in constraints_used:
            if isinstance(constraint, LinearConstraint):
                constraint.A = csr_matrix(constraint.A)
            else:
                dense_jac = constraint.jac
                constraint.jac = lambda t, _j=dense_jac: csr_matrix(_j(t))

    def _perturb(t: NDArray[np.float64]) -> NDArray[np.float64]:
        theta_try_full = _perturb_and_project(
            t,
            n_params,
            rng,
            nonneg_lower=nonneg_lower,
            support_floor=support_floor,
        )
        if fixed_idx is not None:
            # Perturbation projects theta_b onto the monotone cone, which may
            # shift pinned entries.  Re-applying the pins here keeps the reduced
            # theta_try aligned with the constraint slicing (lb/ub were shifted
            # by ``A[:, fixed_idx] @ fixed_vals``).
            theta_try_full[fixed_idx] = fixed_vals
            if retry_start is not None:
                # #242: the re-applied pins can break D θ_b ≥ 0 again.
                theta_try_full = retry_start(theta_try_full)
        return theta_try_full

    def _run(theta_try_full: NDArray[np.float64]) -> Any:
        theta_try = theta_try_full[free_idx] if free_idx is not None else theta_try_full
        hess_try, options_try = hess_used, options
        if hess_try is not None:
            try:
                obj_true_nll(theta_try_full)
            except InfeasibleParameterError:
                # The finite penalty lets BFGS recover from an undefined NLL;
                # its analytic Hessian is undefined at this start too.
                hess_try, options_try = (
                    None,
                    _scipy_options(config, sparse_jacobian=sparse_jacobian),
                )
        result = _minimize(
            obj_used,
            theta_try,
            method=config.solver,
            jac=jac,
            hess=hess_try,
            constraints=constraints_used,
            options=options_try,
        )
        plain_polish = polish_problem is not None and (
            sparse_jacobian or _refinement_skips(result, constraints_used, config)
        )
        if kink_problem is not None:
            # Decision 4: the SLSQP refinement where it runs, then the
            # kink-aware polish from its point, on every usable attempt. Where
            # the plain polish would not run, only a candidate holding a kink
            # row is offered.
            return _polish_scipy_attempt(
                _scipy_polish(
                    result,
                    obj_used,
                    lambda t: true_nll(_full_theta(t)),
                    constraints_used,
                    config,
                    jac,
                    lambda t: verification_fn(_full_theta(t)),
                ),
                kink_problem,
                solver=solver,
                true_nll=true_nll,
                verification_fn=verification_fn,
                weight_sum=weight_sum,
                to_full=_full_theta,
                to_free=_free_theta,
                require_kink_rows=not plain_polish,
            )
        refined = result
        if plain_polish and polish_problem is not None:
            # ADR 0012: support-row trust-constr attempts get the active-set
            # polish first, on full θ with the pins as equality rows. Without
            # support rows it runs only where the SLSQP refinement would not
            # refine the attempt (Decision 6).
            refined = _polish_scipy_attempt(
                result,
                polish_problem,
                solver=solver,
                true_nll=true_nll,
                verification_fn=verification_fn,
                weight_sum=weight_sum,
                to_full=_full_theta,
                to_free=_free_theta,
            )
        if refined is not result:
            return refined
        # Every other attempt, and one whose polish proposed no accepted
        # candidate (ADR 0012, amended), gets the SLSQP refinement; on an
        # attempt the polish ran on without support rows it returns the raw
        # point.
        return _scipy_polish(
            result,
            obj_used,
            lambda t: true_nll(_full_theta(t)),
            constraints_used,
            config,
            jac,
            lambda t: verification_fn(_full_theta(t)),
        )

    def _run_warm(theta_try_full: NDArray[np.float64]) -> Any:
        result = _run(theta_try_full)
        if not np.array_equal(theta_try_full, theta_init):
            return result  # a failure retry, not the caller's start
        return _warm_start_competes(
            result,
            theta_try_full,
            polish_problem if kink_problem is None else kink_problem,
            true_nll=true_nll,
            verification_fn=verification_fn,
            weight_sum=weight_sum,
            to_full=_full_theta,
            to_free=_free_theta,
        )

    def _full_theta(x: NDArray[np.float64]) -> NDArray[np.float64]:
        # Reduction path returns the optimum on the free subvector; lift it
        # back to the full layout (fixed entries restored to their pinned
        # values) so downstream consumers see the unchanged
        # ``[theta_b | beta | gamma]`` representation regardless of whether
        # fixed_params was used.
        if free_idx is None or fixed_idx is None or fixed_vals is None:
            return np.asarray(x, dtype=np.float64)
        full = np.empty(total_params, dtype=np.float64)
        full[free_idx] = x
        full[fixed_idx] = fixed_vals
        return full

    def _free_theta(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        # Inverse of ``_full_theta`` on the free coordinates.
        return theta if free_idx is None else theta[free_idx]

    # ADR 0012: every trust-constr fit may polish (Decisions 2 and 6).
    polish_problem = (
        _shift_polish_problem(
            basis,
            y,
            X,
            censoring,
            dist,
            obj_weights,
            offset,
            scaling,
            cm,
            design=obj_design,
        )
        if solver == "trust-constr" and config.polish
        else None
    )
    # ADR 0008, amendment of 2026-12-08, Decision 4: on a Laplace kink fit the
    # kink-aware polish replaces it, on SLSQP and trust-constr alike.
    kink_problem = (
        None
        if kink is None
        else _shift_polish_problem(
            basis,
            y,
            X,
            censoring,
            dist,
            obj_weights,
            offset,
            scaling,
            cm,
            kink,
            design=obj_design,
        )
    )

    # The inputs were validated once for the fit, so the Hessian skips the
    # public entry point's validation and reads the prepared rows.
    def hess(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        H = _hessian_from_dist(
            _full_theta(theta),
            basis,
            y,
            X,
            censoring,
            dist,
            weights=obj_weights,
            offset=offset,
            scaling=scaling,
            design=obj_design,
        )
        return H if free_idx is None else H[np.ix_(free_idx, free_idx)]

    hess_used: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None
    # shortcut: BFGS for exponential intervals until support-kink steps are safe.
    if solver == "trust-constr" and not (
        nonneg_lower and censoring is CensoringType.INTERVAL
    ):
        hess_used = hess
        # Exact curvature can meet gtol before SciPy's default barrier (0.1)
        # decays, leaving a barrier-biased estimate despite reporting success
        # (#166). A negligible barrier leaves the slacks uncentred, and from a
        # strictly feasible start the iterate can end outside F's domain with
        # status 4 (#237). So the barrier is fixed, not ``tol`` (ADR 0012).
        options["initial_barrier_parameter"] = _TRUST_CONSTR_BARRIER

    best_scipy_result, best_nll, n_restarts_used = _restart_loop(
        theta_init,
        config,
        _perturb,
        _run_warm if warm_start and solver == "trust-constr" else _run,
        lambda r: bool(r.success),
        lambda r: true_nll(_full_theta(r.x)),
        verification_fn=lambda r: verification_fn(_full_theta(r.x)),
        message_fn=lambda r: str(r.message),
        search=search,
    )

    return OptimizationResult(
        theta=_full_theta(best_scipy_result.x),
        log_likelihood=float(-best_nll),
        converged=bool(best_scipy_result.success),
        raw_success=bool(
            getattr(best_scipy_result, "raw_success", best_scipy_result.success)
        ),
        raw_status=getattr(
            best_scipy_result, "raw_status", getattr(best_scipy_result, "status", None)
        ),
        n_iter=int(getattr(best_scipy_result, "nit", 0)),
        n_restarts=n_restarts_used,
        solver_message=str(best_scipy_result.message),
    )


def _optimize_interaction(
    *,
    basis: InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    config: OptimizerConfig,
    dist: DistOps,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None = None,
    nonneg_lower: bool = False,
) -> OptimizationResult:
    """Optimisation path for InteractionBasis (stratified / fully-interacting CTM).

    Dispatches on ``config.solver`` and uses the Kronecker monotonicity
    constraint ``(D ⊗ I_q) @ vec(Θ) ≥ 0`` (built once via
    :func:`~mltpy.constraints.build_constraint_matrices_interaction`) in the
    form each solver expects.  X is required — it cannot be ``None`` for an
    interaction model.

    When ``scaling is not None`` the parameter vector is
    ``[vec_C(Θ) | γ]`` (ADR 0003): the γ block is initialised to zeros, the
    Kronecker constraint is padded with ``q_s`` zero columns, and perturb-
    and-project restarts touch only the ``vec(Θ)`` block.

    When ``nonneg_lower`` is ``True`` (``base_distribution="exponential"``)
    the constraint set also carries one support row per training observation,
    ``h(a|x_i) = (a(a) ⊗ b(x_i))ᵀ vec(Θ) + offset_i ≥ 0`` (ADR 0005,
    Decision 1).  The start point and every restart are lifted so that each
    column's ``h(a)`` value is at least ``c = max(0, max_i(−offset_i))``; with
    a partition-of-unity x-basis that makes every support row feasible.
    """
    if X is None:
        raise ValueError(
            "InteractionBasis.fit() requires X (covariate matrix). "
            "Pass the stratum labels as X."
        )
    x_arr = basis._coerce_x(X)

    q_s = scaling.shape[1] if scaling is not None else 0
    cm = build_constraint_matrices_interaction(
        basis,
        q_s=q_s,
        nonneg_lower=nonneg_lower,
        X=x_arr if nonneg_lower else None,
        offset=offset if nonneg_lower else None,
    )

    p = basis.n_y_params
    q = basis.n_x_params
    pq = p * q

    # Exponential support (ADR 0005): every column's lower-end value
    # a(a)ᵀ Θ[:, j] must reach c = max(0, max_i(−offset_i)).  The x-basis is
    # a non-negative partition of unity, so h(a|x_i) + offset_i ≥ c +
    # offset_i ≥ 0 for every row.  ``basis_at_lower`` = a(a), which is e_0
    # for a Bernstein y-basis.
    basis_at_lower = basis.y_basis.evaluate(
        np.full(1, basis.support[0], dtype=np.float64)
    )[0]
    support_floor = _support_floor(nonneg_lower, offset)

    def lift_to_support(Theta: NDArray[np.float64]) -> NDArray[np.float64]:
        if not nonneg_lower:
            return Theta
        # Adding δ to a whole column raises h(a) for that column by
        # δ·Σ_k a_k(a) = δ for a partition-of-unity y-basis, and keeps the
        # column non-decreasing.
        deficit = np.maximum(support_floor - basis_at_lower @ Theta, 0.0)  # (q,)
        return cast(NDArray[np.float64], Theta + deficit[None, :])

    Theta_init = lift_to_support(np.outer(np.linspace(0.0, 1.0, p), np.ones(q)))
    theta_init = np.concatenate([Theta_init.ravel(), np.zeros(q_s, dtype=np.float64)])

    rng = _search_rng(config)

    # The dense Kronecker designs a(y)⊗b(x) and a'(y)⊗b(x) do not depend on θ:
    # build them once and share them across every objective, gradient,
    # polish-Hessian evaluation of this fit (issue #147).
    # Only the closures below hold ``kron``, so it is released when this
    # function returns; it is never stored on the result or the model.
    kron = _InteractionDesign.build(basis, y, x_arr, weights)

    def true_nll(theta: NDArray[np.float64]) -> float:
        # Unpenalised, like ``_make_true_nll``: an infeasible θ raises.
        return _interaction_nll(
            kron, theta, dist, weights=weights, offset=offset, scaling=scaling
        )

    n = int(y.n) if isinstance(y, CensoredData) else len(y)
    obj_weights, obj_scale = _solver_weights(weights, n)
    center = _objective_center()

    def obj(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        try:
            value, grad = _interaction_nll_and_grad(
                kron,
                theta,
                dist,
                weights=obj_weights,
                offset=offset,
                scaling=scaling,
            )
            return center(float(value)), grad
        except InfeasibleParameterError:
            # Same contract as the shift path's ``_make_objective``: a finite
            # penalty plus the subgradient of the column-wise monotonicity
            # violation P(θ) = 0.5·‖min(0, A_ineq @ θ − b_ineq)‖², with
            # A_ineq = (D ⊗ I_q) padded by q_s zero γ columns.  Returning
            # ``(inf, 0)`` here stalled L-BFGS-B's line search on the first
            # trial step that left the cone, and auglag then reported the
            # unmoved start point as converged (issue #134).  When θ is inside
            # the cone (h' = 0 at a data point without a negative difference)
            # the subgradient is zero and the finite value alone makes the
            # line search backtrack. Valid values are centered separately;
            # invalid trials never set that reference.
            viol = np.minimum(cm.A_ineq @ theta - cm.b_ineq, 0.0)
            return _INFEASIBLE_NLL, cm.A_ineq.T @ viol

    def perturb(theta_seed: NDArray[np.float64]) -> NDArray[np.float64]:
        # Perturb-and-project only the vec(Θ) block; leave γ untouched.
        Theta_try = theta_seed[:pq].reshape(p, q) + rng.normal(0.0, 0.1, size=(p, q))
        for j in range(q):
            Theta_try[:, j] = np.maximum.accumulate(Theta_try[:, j])
        Theta_try = lift_to_support(Theta_try)
        return np.concatenate([Theta_try.ravel(), theta_seed[pq:]])

    def hess(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        return _hessian_interaction(
            kron, theta, dist, weights=obj_weights, offset=offset, scaling=scaling
        )

    def polish_fun(t: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        # F itself, raising outside the domain (no penalty, no centering).
        value, grad = _interaction_nll_and_grad(
            kron, t, dist, weights=obj_weights, offset=offset, scaling=scaling
        )
        return float(value), np.asarray(grad, dtype=np.float64)

    # ADR 0008's polish problem: auglag polishes every attempt, trust-constr
    # every attempt of a support-row design and, without support rows, the
    # attempts the SLSQP refinement does not refine (ADR 0012, Decision 6).
    # The Hessian is the closed-form observed information (#118).
    polish_problem = PolishProblem(
        fun=polish_fun, hess=hess, A=cm.A_ineq, b=cm.b_ineq, C=cm.C_eq, d=cm.d_eq
    )
    # ADR 0008, amendment of 2026-12-08: on a Laplace kink fit every solver
    # polishes every usable attempt with the kink-aware polish, whose
    # objective is the smooth part F_s (ADR 0017, Decision 5). The gate's kink
    # certificate uses the same candidates and smooth part, whatever
    # ``config.polish`` is (ADR 0018).
    kink = (
        laplace_kink_rows(basis, y, X, obj_weights, offset, scaling, {})
        if dist.kind == "laplace"
        else None
    )
    kink_problem: PolishProblem | None = None
    kink_gate: KinkGate | None = None
    if kink is not None:

        def smooth_fun(t: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            value, grad = _interaction_nll_and_grad(
                kron,
                t,
                _LAPLACE_SMOOTH_OPS,
                weights=obj_weights,
                offset=offset,
                scaling=scaling,
            )
            return float(value), np.asarray(grad, dtype=np.float64)

        def smooth_hess(t: NDArray[np.float64]) -> NDArray[np.float64]:
            return _hessian_interaction(
                kron,
                t,
                _LAPLACE_SMOOTH_OPS,
                weights=obj_weights,
                offset=offset,
                scaling=scaling,
            )

        kink_gate = KinkGate(kink, lambda t: smooth_fun(t)[1])
        if config.polish:
            kink_problem = PolishProblem(
                fun=smooth_fun,
                hess=smooth_hess,
                A=cm.A_ineq,
                b=cm.b_ineq,
                C=cm.C_eq,
                d=cm.d_eq,
                kink=kink,
            )

    def original(t: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        return _interaction_nll_and_grad(
            kron,
            t,
            dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
        )

    def project(t: NDArray[np.float64]) -> NDArray[np.float64]:
        # Column-wise running maximum restores (D ⊗ I_q) vec(Θ) ≥ 0 and the
        # support lift keeps it; γ (if any) is unconstrained.
        Theta_try = np.maximum.accumulate(t[:pq].reshape(p, q), axis=0)
        return np.concatenate([lift_to_support(Theta_try).ravel(), t[pq:]])

    search = _Search(
        perturbed=_draw_starts(
            theta_init,
            _resolved_budget(config),
            _exploration_rng(rng, _resolved_budget(config)),
            project,
            lambda t: primal_violation(t, cm, theta_init) <= _START_FEASIBILITY_TOL,
        ),
        weight_sum=obj_scale,
    )

    def verification(t: NDArray[np.float64]) -> Verification:
        return _verify_point(
            t,
            original,
            cm,
            theta_init,
            obj_scale,
            kink=kink_gate,
        )

    if config.solver == "auglag":
        result = _interaction_auglag(
            obj=obj,
            true_nll=true_nll,
            polish_problem=polish_problem if kink_problem is None else kink_problem,
            theta_init=theta_init,
            cm=cm,
            config=config,
            perturb=perturb,
            obj_scale=obj_scale,
            nonneg_lower=nonneg_lower,
            verification_fn=verification,
            search=search,
        )

    else:
        result = _interaction_scipy(
            obj=obj,
            true_nll=true_nll,
            polish_problem=polish_problem,
            theta_init=theta_init,
            cm=cm,
            config=config,
            perturb=perturb,
            obj_scale=obj_scale,
            nonneg_lower=nonneg_lower,
            verification_fn=verification,
            search=search,
            # ADR 0012, Decision 5: ψ' = 0 off and on the kink gives Newton
            # no curvature in h, so Laplace fits keep BFGS.
            exact_hessian=dist.name != "laplace",
            kink_problem=kink_problem,
        )

    result.verification = verification(result.theta)
    result.converged = result.verification["verdict"] == "verified"
    result.search = search.diagnostics()
    return result


def _interaction_auglag(
    *,
    obj: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    true_nll: Callable[[NDArray[np.float64]], float],
    polish_problem: PolishProblem,
    theta_init: NDArray[np.float64],
    cm: Any,
    config: OptimizerConfig,
    perturb: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    obj_scale: float,
    nonneg_lower: bool = False,
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    search: _Search | None = None,
) -> OptimizationResult:
    """PHR augmented-Lagrangian path for the interaction basis.

    ``polish_problem`` (``F`` and ``∇F``, raising outside the domain, ``∇²F``
    and the rows of ``cm``) defines the active-set polish (ADR 0008), which
    runs inside each attempt (#228). ``obj``, ``true_nll`` and the polish
    problem all evaluate on the same fit-scoped designs built in
    :func:`_optimize_interaction`.
    """
    auglag_opts = _fit_auglag_options(config, rho_init=1.0 if nonneg_lower else 0.1)

    def reevaluate(t: NDArray[np.float64], res: AugLagResult) -> AugLagResult:
        return auglag_reevaluate(
            obj,
            t,
            res,
            A_ineq=cm.A_ineq,
            b_ineq=cm.b_ineq,
            C_eq=cm.C_eq,
            d_eq=cm.d_eq,
            options=auglag_opts,
        )

    def run(t: NDArray[np.float64]) -> AugLagResult:
        result = auglag_minimize(
            obj,
            t,
            A_ineq=cm.A_ineq,
            b_ineq=cm.b_ineq,
            C_eq=cm.C_eq,
            d_eq=cm.d_eq,
            options=auglag_opts,
        )
        if not config.polish:
            return result
        return _polish_auglag(
            result, polish_problem, reevaluate, true_nll, verification_fn, obj_scale
        )

    best_result, ia_final_nll, n_restarts_used = _restart_loop(
        theta_init,
        config,
        perturb,
        run,
        lambda r: bool(r.converged),
        lambda r: true_nll(r.theta),
        verification_fn=lambda r: verification_fn(r.theta),
        label="optimizer.py (interaction)",
        search=search,
    )
    ia_final_theta = best_result.theta

    ia_c_eq: NDArray[np.float64] | None = cm.C_eq if cm.C_eq.shape[0] > 0 else None
    return OptimizationResult(
        theta=ia_final_theta,
        log_likelihood=float(-ia_final_nll),
        converged=best_result.converged,
        raw_success=best_result.converged,
        n_iter=best_result.n_inner_iter,
        n_restarts=n_restarts_used,
        solver_message=best_result.message,
        n_outer_iter=best_result.n_outer_iter,
        kkt_residual=best_result.kkt_residual,
        rho_final=best_result.rho_final,
        mu_ineq=best_result.mu_ineq * obj_scale,
        lambda_eq=best_result.lambda_eq * obj_scale,
        constraint_A_ineq=cm.A_ineq,
        constraint_C_eq=ia_c_eq,
    )


def _interaction_scipy(
    *,
    obj: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    true_nll: Callable[[NDArray[np.float64]], float],
    polish_problem: PolishProblem,
    theta_init: NDArray[np.float64],
    cm: Any,
    config: OptimizerConfig,
    perturb: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    obj_scale: float,
    nonneg_lower: bool = False,
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    search: _Search | None = None,
    exact_hessian: bool = False,
    kink_problem: PolishProblem | None = None,
) -> OptimizationResult:
    """SLSQP / trust-constr path for the interaction basis.

    Both methods consume the same ``A_ineq θ ≥ b_ineq`` rows that
    :func:`~mltpy.constraints.build_constraint_matrices_interaction` builds
    (Kronecker monotonicity, plus the exponential support rows whose
    right-hand side is ``−offset``) — SLSQP via a ``type='ineq'`` dict and
    trust-constr via a :class:`scipy.optimize.LinearConstraint`.

    With ``exact_hessian`` (every base but Laplace), trust-constr attempts on
    designs without support rows pass ``polish_problem.hess``, the closed-form
    observed information on F's mean-weight scale, and start at the fixed
    barrier ``_TRUST_CONSTR_BARRIER`` (ADR 0012, Decision 5). An attempt
    whose start NLL is undefined keeps BFGS with SciPy's default options.

    trust-constr attempts on designs with exponential support rows get the
    active-set polish (``polish_problem``, ADR 0012) first, and the SLSQP
    refinement only when the polish proposes no accepted candidate. On
    designs without support rows the polish runs only on the attempts the
    SLSQP refinement does not refine (:func:`_refinement_skips`: a raw
    failure, no ``max_iter`` budget left, more than 1000 rows; Decision 6).
    ``obj_scale`` is the total weight ``W`` of the polish's allowance.

    ``kink_problem`` is the kink-aware polish problem of a Laplace kink fit.
    Every usable attempt then gets the SLSQP refinement where it runs and
    the kink-aware polish from its result, on both solvers (ADR 0008,
    amendment of 2026-12-08, Decision 4).
    """
    A_ineq = cm.A_ineq
    b_ineq = cm.b_ineq
    # Exponential support rows select sparse trust-constr (#210) and, ahead
    # of the SLSQP refinement, the active-set polish (ADR 0012).
    sparse_jacobian = config.solver == "trust-constr" and nonneg_lower

    constraints: Any = []
    if A_ineq.shape[0]:
        if config.solver == "slsqp":
            constraints = [
                {
                    "type": "ineq",
                    "fun": lambda theta, _A=A_ineq, _b=b_ineq: _A @ theta - _b,
                    "jac": lambda theta, _A=A_ineq: _A,
                }
            ]
        else:  # trust-constr
            constraints = [
                LinearConstraint(
                    csr_matrix(A_ineq) if sparse_jacobian else A_ineq,
                    lb=b_ineq,
                    ub=np.inf,
                )
            ]

    options = _scipy_options(config, sparse_jacobian=sparse_jacobian)
    # As on the shift path, the fixed barrier goes only with trust-constr's
    # exact Hessian (ADR 0012). Support-row designs keep BFGS and SciPy's
    # default barrier: an exact Hessian makes the Newton iterates leave the
    # support, and with BFGS a small barrier leaves the support rows
    # infeasible (#204: NLL 183.5 instead of 3.2 on the audit's offset case).
    # SciPy's default barrier leaves them barrier-biased instead, which the
    # active-set polish removes. Laplace keeps BFGS too (Decision 5).
    hess: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None
    if config.solver == "trust-constr" and exact_hessian and not nonneg_lower:
        hess = polish_problem.hess
        options["initial_barrier_parameter"] = _TRUST_CONSTR_BARRIER

    def run(theta: NDArray[np.float64]) -> Any:
        hess_try, options_try = hess, options
        if hess_try is not None:
            try:
                true_nll(theta)
            except InfeasibleParameterError:
                # The finite penalty lets BFGS recover from an undefined NLL;
                # the closed-form Hessian is undefined at this start too.
                hess_try, options_try = (
                    None,
                    _scipy_options(config, sparse_jacobian=sparse_jacobian),
                )
        result = _minimize(
            obj,
            theta,
            method=config.solver,
            jac=True,
            hess=hess_try,
            constraints=constraints,
            options=options_try,
        )
        plain_polish = (
            config.solver == "trust-constr"
            and config.polish
            and (sparse_jacobian or _refinement_skips(result, constraints, config))
        )
        if kink_problem is not None:
            return _polish_scipy_attempt(
                _scipy_polish(
                    result, obj, true_nll, constraints, config, True, verification_fn
                ),
                kink_problem,
                solver=config.solver,
                true_nll=true_nll,
                verification_fn=verification_fn,
                weight_sum=obj_scale,
                require_kink_rows=not plain_polish,
            )
        if plain_polish:
            # Support-row attempts polish first; without support rows the
            # polish runs only where the refinement would not (Decision 6).
            refined = _polish_scipy_attempt(
                result,
                polish_problem,
                solver=config.solver,
                true_nll=true_nll,
                verification_fn=verification_fn,
                weight_sum=obj_scale,
            )
            if refined is not result:
                return refined
        # Every other attempt, and one whose polish proposed no accepted
        # candidate (ADR 0012, amended), gets the SLSQP refinement; on an
        # attempt the polish ran on without support rows it returns the raw
        # point.
        return _scipy_polish(
            result, obj, true_nll, constraints, config, True, verification_fn
        )

    best_scipy_result, best_nll, n_restarts_used = _restart_loop(
        theta_init,
        config,
        perturb,
        run,
        lambda r: bool(r.success),
        lambda r: true_nll(r.x),
        verification_fn=lambda r: verification_fn(r.x),
        label="optimizer.py (interaction)",
        search=search,
    )

    return OptimizationResult(
        theta=best_scipy_result.x,
        log_likelihood=float(-best_nll),
        converged=bool(best_scipy_result.success),
        raw_success=bool(
            getattr(best_scipy_result, "raw_success", best_scipy_result.success)
        ),
        raw_status=getattr(
            best_scipy_result, "raw_status", getattr(best_scipy_result, "status", None)
        ),
        n_iter=int(getattr(best_scipy_result, "nit", 0)),
        n_restarts=n_restarts_used,
        solver_message=str(best_scipy_result.message),
    )


def _polish_auglag(
    result: AugLagResult,
    problem: PolishProblem,
    reevaluate: Callable[[NDArray[np.float64], AugLagResult], AugLagResult],
    true_nll: Callable[[NDArray[np.float64]], float],
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    weight_sum: float,
) -> AugLagResult:
    """Polish one auglag attempt's point on its active set (ADR 0008).

    Every attempt is polished before the restart loop judges it (#228), so
    the stop test, the ranking and the search records all see the attempt's
    candidate: its raw point or its accepted polish.

    Only a polish whose Newton iteration converged proposes a candidate: its
    last full Newton step was negligible and its multiplier signs hold. An
    iteration-limit or line-search exit can still pass the first-order gate
    in a nearly flat valley far from any minimiser, so it is never offered.
    The polished θ is then a new candidate (:func:`_accept_auglag_polish`).
    Its original NLL may exceed auglag's by the first-order price of moving
    auglag's working rows exactly onto their boundaries, plus round-off of
    ``_POLISH_NLL_TOL`` per unit weight. Both terms are differences, so the
    allowance does not depend on an objective constant (ADR 0006). If the
    polish fails numerically, auglag's point is kept unchanged. A nonfinite
    raw θ is unusable and gives the polish no start, so it is kept as is.
    """
    if not np.all(np.isfinite(result.theta)):
        return result
    try:
        polished = active_set_polish(problem, result.theta)
    except (InfeasibleParameterError, LinAlgError):
        return result
    if not polished.converged:
        return result
    # The polish's multipliers refer to the same rows as auglag's (inequality
    # rows, then the nonlinear block; equality rows), so the diagnostics at
    # the polished θ are evaluated with them in force rather than with
    # auglag's estimates from its own, less stationary, end point.
    seeded = result
    if result.mu_ineq.size >= polished.working.size and (
        result.lambda_eq.size == polished.multipliers_eq.size
    ):
        mu = np.zeros_like(result.mu_ineq)
        mu[polished.working] = polished.multipliers_ineq
        seeded = replace(result, mu_ineq=mu, lambda_eq=polished.multipliers_eq.copy())

    def reevaluate_polished(
        theta: NDArray[np.float64], _: AugLagResult
    ) -> AugLagResult:
        return reevaluate(theta, seeded)

    return _accept_auglag_polish(
        result,
        polished.theta,
        reevaluate_polished,
        true_nll,
        verification_fn,
        nll_allowance=weight_sum * (polished.price + _POLISH_NLL_TOL),
        stage=_polish_stage(polished),
    )


def _accept_auglag_polish(
    result: AugLagResult,
    theta_polished: NDArray[np.float64],
    reevaluate: Callable[[NDArray[np.float64], AugLagResult], AugLagResult],
    true_nll: Callable[[NDArray[np.float64]], float],
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    *,
    nll_allowance: float = 0.0,
    stage: str = "active-set polish",
) -> AugLagResult:
    """Treat an accepted polish as a new candidate with its own diagnostics.

    Candidates are ranked as in :func:`_candidate_rank`: a polished θ in a
    better class (verified over finite and feasible) replaces auglag's, and an
    unusable or worse-class one never does. Within one class the polished θ
    replaces auglag's when its original NLL is at most ``nll_allowance``
    higher. The KKT residual and multiplier estimates are recomputed at the
    polished θ (``reevaluate``), and the message records both stages.  The raw
    status stays the auglag status; the verification gate judges the polished θ.

    A raw θ that cannot be scored is unusable, as :func:`_restart_loop` ranks
    it, so a usable polished θ replaces it. Since #228 every attempt is
    polished, so such a raw θ can reach this comparison.
    """
    if np.array_equal(theta_polished, result.theta):
        return result
    try:
        before = _candidate_rank(true_nll(result.theta), verification_fn(result.theta))
    except _SCORING_ERRORS:
        before = (2, np.inf)
    if not _polish_competes(
        before, theta_polished, true_nll, verification_fn, nll_allowance
    ):
        return result
    step = float(np.max(np.abs(theta_polished - result.theta)))
    out = reevaluate(theta_polished, result)
    return replace(
        out,
        message=(
            f"auglag: {result.message}; {stage} moved θ by {step:.2e} "
            f"(max abs); KKT residual at the polished θ {out.kkt_residual:.2e}."
        ),
    )


def _increment_auglag(
    obj: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    cm: ConstraintMatrices,
    support_nl: ScaledSupportConstraint | None,
    n_params: int,
    total_params: int,
    options: AugLagOptions,
    *,
    intercept_lower: float = -np.inf,
    pinned: dict[int, float] | None = None,
) -> tuple[
    Callable[[NDArray[np.float64]], AugLagResult],
    Callable[[NDArray[np.float64], AugLagResult], AugLagResult],
]:
    """auglag runner for the scaled exponential paths (issues #115, #161).

    Solves in the increment coordinates

        δ = T θ,   δ_0 = θ_b[0],   δ_k = θ_b[k] − θ_b[k−1]  (k = 1, …, p−1),

    identity on ``[β | γ]``, where the monotonicity rows ``D θ_b ≥ 0`` are the
    bounds ``δ_k ≥ 0``, enforced inside every inner L-BFGS-B solve
    (box-constrained AL, :func:`~mltpy._auglag.auglag_minimize` Notes).

    Parameters
    ----------
    obj:
        NLL objective in θ, returning ``(nll, ∇nll)``.
    cm:
        Constraint matrices in θ (monotonicity rows, equality rows, and on
        the scale-only path the collapsed support row) with
        ``nonlinear_ineq = support_nl``.
    support_nl:
        The scaled support block ``θ ↦ (g(θ), J(θ))`` (shift block or
        non-zero offset, #115), or ``None`` on the scale-only path (#114),
        where the support rule is the single linear row ``θ_b[0] ≥ b``.
    n_params:
        Number of Bernstein coefficients ``p``.
    total_params:
        Length of ``θ = [θ_b | β | γ]``.
    options:
        auglag options.
    intercept_lower:
        Lower bound on ``δ_0 = θ_b[0]``: the right-hand side ``b`` of the
        collapsed support row on the scale-only path (#114), ``−inf`` (no
        bound) when the support rows are the nonlinear block.  Mutually
        exclusive with ``support_nl``: each path has exactly one support form.
    pinned:
        ``{index: value}`` of the fixed coefficients (``None``: none). Each
        one on an identity coordinate, ``δ_0 = θ_b[0]``, β or γ, is boxed
        at its value, ``value ≤ δ_i ≤ value``, in every inner solve; its
        equality row stays in ``cm`` (ADR 0010, Decision 12, implementation
        record). A pinned ``θ_b[k]``, k ≥ 1, is a sum of increments and stays
        an equality row only.

    Returns
    -------
    run : Callable
        ``θ₀ ↦ AugLagResult`` with ``theta`` mapped back to θ.  Multipliers
        refer to the same constraint functions (``A_ineq`` rows, then the
        support rows; equality rows; ``nu_lower[k]`` is the bound
        ``δ_k ≥ 0``, i.e. monotonicity row ``k − 1`` of the full set, and
        ``nu_lower[0]`` the bound ``θ_b[0] ≥ intercept_lower``; on a boxed
        pin ``nu_lower[i] − nu_upper[i]`` is the force of its equality row),
        so they need no transformation.  A row that ``cm`` dropped as
        constant (ADR 0010, Decision 7) keeps its bound, which the pins
        imply; the caller maps bound multipliers only onto the rows that
        remain.
    reevaluate : Callable
        ``(θ, result) ↦ AugLagResult``: ``result``'s diagnostics recomputed
        at a new θ in the same increment coordinates
        (:func:`~mltpy._auglag.auglag_reevaluate`), with ``theta`` set to θ.

    Raises
    ------
    ValueError
        If both ``support_nl`` and a finite ``intercept_lower`` are given.

    Notes
    -----
    Under the exponential link's smooth extension ``log f(h) = −h`` (and
    ``log S(h) = −h``) the NLL is unbounded below where ``h → −∞``.  The PHR
    penalty on the support rows ``g_i(θ) = h(a|x_i)`` controls ``h(·|x_i)``
    only while ``h_0`` is non-decreasing (then ``h(y|x_i) ≥ g_i`` for every
    ``y``).  A violated monotonicity row lets ``h_0(y) < θ_b[0]`` and, through
    ``f_i = exp(0.5·x_s,i·γ)``, the NLL fall exponentially in ``γ``, which
    a penalty quadratic in ``Dθ_b`` cannot bound — the #114 mechanism, here
    entering through the monotonicity rows on censored data.  A censored
    row has no ``−log h'`` term to push back, so the effect shows wherever
    censored rows sit in a region of ``y`` that no exact row covers (#161:
    rows below a common time ``c`` censored at their own times, exact rows
    tied at ``c``).  Keeping ``D θ_b ≥ 0`` (and, on the scale-only path,
    ``θ_b[0] ≥ b``) as hard bounds leaves every remaining violation linear
    in ``g_i`` against a quadratic penalty.  ``T`` is unit lower-triangular
    on the ``θ_b`` block, so the reparametrisation is exact and the fitted
    model is unchanged.

    A pin held only by its PHR equality row has the same flaw. Where the
    pins make every scaled support row constant (ADR 0010, Decision 7), as
    when θ_b[0] = a < 0, β and γ are fixed or forced (Decision 12), no
    support row is left to penalise, and a pinned γ that drifts in the inner
    solve sends ``a·f_i`` to −∞ exponentially, against a penalty quadratic
    in the drift. Boxing the pinned identity coordinates at their values
    keeps every inner iterate on the pins, so the subproblem is the bounded
    one over the free coordinates.
    """
    if support_nl is not None and np.isfinite(intercept_lower):
        raise ValueError(
            "Expected either the nonlinear support block (support_nl) or a "
            "finite intercept_lower bound, not both; got support_nl and "
            f"intercept_lower={intercept_lower}."
        )
    # T: θ ↦ δ (first differences on θ_b); T_inv: cumulative sums on δ_b.
    T = np.eye(total_params, dtype=np.float64)
    T[1:n_params, :n_params] = MonotonicityConstraint(n_params).as_matrix()
    T_inv = np.eye(total_params, dtype=np.float64)
    T_inv[:n_params, :n_params] = np.tril(np.ones((n_params, n_params)))
    lb = np.full(total_params, -np.inf)
    lb[0] = intercept_lower
    lb[1:n_params] = 0.0
    ub = np.full(total_params, np.inf)
    for i, value in (pinned or {}).items():
        if i == 0 or i >= n_params:
            lb[i] = ub[i] = value
    box = (lb, ub)
    A_d = cm.A_ineq @ T_inv
    C_d = cm.C_eq @ T_inv

    def obj_d(d: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        # PHR inner trial points may leave the support (h(c|x_i) < 0 on a
        # left-censored or (−∞, c] row makes log F NaN).  The likelihood turns
        # that NaN into InfeasibleParameterError and ``obj`` into the
        # infeasibility penalty, so numpy's "invalid value" notice is noise.
        # A both-finite interval row scores R's pexp value instead, log F(h_u)
        # or −inf, which is at most 0 and so keeps the subproblem bounded
        # (ADR 0005, #164 amendment).
        with np.errstate(invalid="ignore"):
            f, grad = obj(T_inv @ d)
        return float(f), np.asarray(T_inv.T @ np.asarray(grad), dtype=np.float64)

    # Scale-only path (#114): no nonlinear block; θ_b[0] ≥ b is the δ_0 bound.
    support_d: (
        Callable[
            [NDArray[np.float64]],
            tuple[NDArray[np.float64], NDArray[np.float64]],
        ]
        | None
    ) = None
    if support_nl is not None:
        support_block = support_nl

        def _support_d(
            d: NDArray[np.float64],
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            values, jac = support_block(T_inv @ d)
            return values, jac @ T_inv

        support_d = _support_d

    def run(t: NDArray[np.float64]) -> AugLagResult:
        res = auglag_minimize(
            obj_d,
            T @ t,
            A_ineq=A_d,
            b_ineq=cm.b_ineq,
            C_eq=C_d,
            d_eq=cm.d_eq,
            options=options,
            bounds=box,
            nonlinear_ineq=support_d,
        )
        return replace(res, theta=np.asarray(T_inv @ res.theta, dtype=np.float64))

    def reevaluate(theta: NDArray[np.float64], res: AugLagResult) -> AugLagResult:
        out = auglag_reevaluate(
            obj_d,
            T @ theta,
            res,
            A_ineq=A_d,
            b_ineq=cm.b_ineq,
            C_eq=C_d,
            d_eq=cm.d_eq,
            options=options,
            bounds=box,
            nonlinear_ineq=support_d,
        )
        return replace(out, theta=np.array(theta, dtype=np.float64))

    return run, reevaluate


def _optimize_auglag(
    *,
    basis: BernsteinBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    censoring: CensoringType,
    config: OptimizerConfig,
    dist: DistOps,
    base_distribution: BaseDistribution,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    n_params: int,
    total_params: int,
    nonneg_lower: bool,
    support_floor: float,
    rng: np.random.Generator,
    theta_init: NDArray[np.float64],
    scaling: NDArray[np.float64] | None = None,
    verification_fn: Callable[[NDArray[np.float64]], Verification],
    search: _Search | None = None,
    forced: frozenset[int] = frozenset(),
    kink: LaplaceKinkRows | None = None,
    design: _CensoredDesign | None = None,
) -> OptimizationResult:
    """Augmented Lagrangian optimisation path (PHR).

    Mirrors the restart logic of the SLSQP path and reuses ``_make_objective``
    so ``InfeasibleParameterError`` handling is inherited.  The inner solver
    always uses gradients regardless of ``config.use_gradient`` because
    L-BFGS-B requires them. ``forced`` names the pins that are forced
    coefficients (ADR 0010, Decision 10), whose constant rows are checked
    against the gate's tolerance. ``kink`` holds the kink candidates of a
    Laplace kink fit, whose attempts get the kink-aware active-set polish
    (ADR 0008, amendment of 2026-12-08). ``design`` holds the fit's
    prepared rows with the caller's ``weights``; the solver-weight
    evaluations use it reweighted (#220).
    """
    q_s = scaling.shape[1] if scaling is not None else 0
    pins = _parameter_pins(config, n_params)
    # ADR 0010 Decision 7: the row set the gate judges (_optimize).
    cm = build_constraint_matrices(
        n_params,
        lower=config.lower,
        upper=config.upper,
        total_params=total_params,
        nonneg_lower=nonneg_lower,
        X=X if nonneg_lower else None,
        offset=offset if nonneg_lower else None,
        q_s=q_s,
        X_scale=scaling if nonneg_lower else None,
        fixed=pins,
        forced=forced,
    )
    # Monotonicity row k of the full set is the bound δ_{k+1} ≥ 0 of the
    # increment-coordinate solve below.  These are the rows that remain, in
    # the order they head A_ineq.
    D_full = np.zeros((n_params - 1, total_params), dtype=np.float64)
    D_full[:, :n_params] = MonotonicityConstraint(n_params).as_matrix()
    mono_rows = np.flatnonzero(~fixed_only_rows(D_full, pins))
    # Issue #115 — scaled exponential path with a shift block or a non-zero
    # offset: the support rows θ_b[0]·f_i + x_i·β ≥ −offset_i are the
    # nonlinear block cm.nonlinear_ineq (A_ineq holds monotonicity only).
    # Unlike the collapsed row of #114 below, the PHR penalty here is on
    # g_i = h(a|x_i) itself, which bounds every h(y_i|x_i) ≥ g_i from below
    # (h_0 non-decreasing): the smooth extension log f(h) = −h makes the NLL
    # fall at most linearly in a violated g_i, against a quadratic penalty, so
    # the subproblem stays bounded without a box.
    support_nl = cm.nonlinear_ineq
    # fixed_params (issue #85): append one equality row per pinned index.
    # Each row is e_i with rhs v_i, stacked under any existing rows from
    # lower / upper.  Indices must reference the full theta_ vector
    # [theta_b | beta | gamma] of length total_params.  The starting point
    # is overwritten on those indices so the very first inner iteration
    # already satisfies the new equalities (cuts down auglag's outer-loop
    # multiplier-update count).
    if config.fixed_params:
        extra_rows = np.zeros((len(config.fixed_params), total_params))
        extra_rhs = np.empty(len(config.fixed_params), dtype=np.float64)
        for row, (idx, val) in enumerate(config.fixed_params.items()):
            extra_rows[row, idx] = 1.0
            extra_rhs[row] = float(val)
            theta_init[idx] = float(val)
        # ``replace`` keeps the nonlinear support block (issue #115): the pins
        # are equality rows and compose with it unchanged.
        cm = replace(
            cm,
            C_eq=np.vstack([cm.C_eq, extra_rows]),
            d_eq=np.concatenate([cm.d_eq, extra_rhs]),
        )
    # Issue #114 — scaled exponential path without a shift block and with a
    # zero offset (the other cases are the nonlinear block above).  The
    # support rule has collapsed to the single row θ_b[0] ≥ 0, the last row
    # of A_ineq, but the smooth extension log f(h) = −h makes the objective
    # unbounded below once it is violated: with θ_b[0] = −t, the NLL falls
    # like −t·Σ_i exp(0.5·x_s,i·γ), exponentially in γ, against a PHR penalty
    # quadratic in t, so the PHR subproblem over ℝⁿ has no minimiser.  The
    # row is a pure bound, so it becomes the bound on δ_0 = θ_b[0] of the
    # increment-coordinate solve below; the row stays in A_ineq for reporting
    # and its multiplier is the bound multiplier ν_lo[0] (folded in below).
    # With θ_b[0] fixed the row is constant and dropped (ADR 0010 Decision 7),
    # but the bound stays: the pin is only a PHR equality row, so without it
    # the subproblem is unbounded as above, and θ_b[0] = c ≥ 0 implies it.
    support_row: int | None = None
    intercept_lower = -np.inf
    if (
        nonneg_lower
        and scaling is not None
        and not _scaled_support_is_nonlinear(n_params, total_params, q_s, X, offset)
    ):
        intercept_lower = 0.0  # the collapsed row's right-hand side
        if cm.A_ineq.shape[0] > mono_rows.size:
            support_row = cm.A_ineq.shape[0] - 1
            e0 = np.zeros(total_params, dtype=np.float64)
            e0[0] = 1.0
            if not np.array_equal(cm.A_ineq[support_row], e0):
                raise RuntimeError(
                    "Expected the collapsed exponential support row [1, 0, …, 0] "
                    "as the last inequality row on the scaled path; got "
                    f"{cm.A_ineq[support_row].tolist()}."
                )
            intercept_lower = float(cm.b_ineq[support_row])
    true_nll = _make_true_nll(
        basis, y, X, censoring, dist, weights, offset, scaling, design=design
    )

    n = int(y.n) if isinstance(y, CensoredData) else len(y)
    obj_weights, obj_scale = _solver_weights(weights, n)
    obj_design = None if design is None else design.reweighted(obj_weights)
    # auglag always needs gradients for the L-BFGS-B inner solver
    obj = _make_objective(
        basis,
        y,
        X,
        censoring,
        use_gradient=True,
        base_distribution=base_distribution,
        dist=dist,
        weights=obj_weights,
        offset=offset,
        scaling=scaling,
        design=obj_design,
    )
    auglag_opts = _fit_auglag_options(config)

    def run_linear(t: NDArray[np.float64]) -> AugLagResult:
        return auglag_minimize(
            obj,
            t,
            A_ineq=cm.A_ineq,
            b_ineq=cm.b_ineq,
            C_eq=cm.C_eq,
            d_eq=cm.d_eq,
            options=auglag_opts,
        )

    def reevaluate_linear(t: NDArray[np.float64], res: AugLagResult) -> AugLagResult:
        return auglag_reevaluate(
            obj,
            t,
            res,
            A_ineq=cm.A_ineq,
            b_ineq=cm.b_ineq,
            C_eq=cm.C_eq,
            d_eq=cm.d_eq,
            options=auglag_opts,
        )

    # Every scaled exponential fit (#114 scale-only, #115 shift / offset)
    # solves in increment coordinates, where D θ_b ≥ 0 is a hard box in each
    # inner solve.  As a PHR row only, a violated monotonicity row lets
    # censored rows (no −log h' term) drive the NLL down exponentially in γ
    # (issue #161, _increment_auglag Notes).  Every other fit keeps the
    # θ-coordinate solve unchanged.
    use_increment_coords = nonneg_lower and scaling is not None
    run_auglag: Callable[[NDArray[np.float64]], AugLagResult] = run_linear
    reevaluate: Callable[[NDArray[np.float64], AugLagResult], AugLagResult] = (
        reevaluate_linear
    )
    if use_increment_coords:
        run_auglag, reevaluate = _increment_auglag(
            obj,
            cm,
            support_nl,
            n_params,
            total_params,
            auglag_opts,
            intercept_lower=intercept_lower,
            pinned=pins,
        )

    # Active-set polish (ADR 0008) on the θ-coordinate problem: every row,
    # including the boxed ones of the increment solve, is a row of ``cm``
    # (its nonlinear block is ``support_nl``). On a Laplace kink fit it is
    # the kink-aware polish (amendment of 2026-12-08).
    problem = _shift_polish_problem(
        basis,
        y,
        X,
        censoring,
        dist,
        obj_weights,
        offset,
        scaling,
        cm,
        kink,
        design=obj_design,
    )

    def run_attempt(t: NDArray[np.float64]) -> AugLagResult:
        # Each attempt's candidate is its raw point or its accepted polish
        # (#228), so the stop test and the ranking judge what would be returned.
        result = run_auglag(t)
        if not config.polish:
            return result
        return _polish_auglag(
            result, problem, reevaluate, true_nll, verification_fn, obj_scale
        )

    best_auglag_result, final_nll, n_restarts_used = _restart_loop(
        theta_init,
        config,
        lambda t: _perturb_and_project(
            t,
            n_params,
            rng,
            nonneg_lower=nonneg_lower,
            support_floor=support_floor,
        ),
        run_attempt,
        lambda r: bool(r.converged),
        lambda r: true_nll(r.theta),
        verification_fn=lambda r: verification_fn(r.theta),
        message_fn=lambda r: str(r.message),
        search=search,
    )

    def row_multipliers(res: AugLagResult) -> NDArray[np.float64]:
        if not use_increment_coords:
            return res.mu_ineq
        # Increment coordinates (_increment_auglag): monotonicity row k is the
        # bound δ_{k+1} ≥ 0, whose multiplier is ν_lo[k+1]; the PHR copy of
        # the row (the first rows of A_ineq, ``mono_rows``) never goes
        # infeasible and keeps a zero multiplier.  A dropped constant row
        # (ADR 0010 Decision 7) has no row to carry its bound's multiplier.
        mu = res.mu_ineq.copy()
        mu[: mono_rows.size] += res.nu_lower[mono_rows + 1]
        if support_row is not None:
            # Likewise the boxed support row θ_b[0] ≥ b (scale-only path):
            # its force is the bound multiplier on δ_0 = θ_b[0].
            mu[support_row] += res.nu_lower[0]
        return mu

    def eq_multipliers(res: AugLagResult) -> NDArray[np.float64]:
        if not use_increment_coords:
            return res.lambda_eq
        # A pin on an identity coordinate is boxed (_increment_auglag): its
        # equality row e_iᵀθ = c never goes infeasible, and its force is the
        # bound multiplier ν_lo[i] − ν_up[i]. The row is the first e_i of C_eq.
        lam = res.lambda_eq.copy()
        for i in pins:
            if i == 0 or i >= n_params:
                e_i = np.zeros(total_params, dtype=np.float64)
                e_i[i] = 1.0
                rows = np.flatnonzero(np.all(cm.C_eq == e_i, axis=1))
                if rows.size:
                    lam[rows[0]] += res.nu_lower[i] - res.nu_upper[i]
        return lam

    mu_ineq = row_multipliers(best_auglag_result)
    final_theta = best_auglag_result.theta

    # Reported inequality rows line up with ``mu_ineq`` (linear rows, then the
    # nonlinear block).  The nonlinear rows enter as their linearisation
    # J(θ̂) at the returned θ — the constraint normals that the KKT
    # conditions and the active-set covariance (model._constrained_vcov_active)
    # use.
    a_ineq_report = cm.A_ineq
    if support_nl is not None:
        a_ineq_report = np.vstack([cm.A_ineq, support_nl(final_theta)[1]])
    c_eq: NDArray[np.float64] | None = cm.C_eq if cm.C_eq.shape[0] > 0 else None
    return OptimizationResult(
        theta=final_theta,
        log_likelihood=float(-final_nll),
        converged=best_auglag_result.converged,
        raw_success=best_auglag_result.converged,
        n_iter=best_auglag_result.n_inner_iter,
        n_restarts=n_restarts_used,
        solver_message=best_auglag_result.message,
        n_outer_iter=best_auglag_result.n_outer_iter,
        kkt_residual=best_auglag_result.kkt_residual,
        rho_final=best_auglag_result.rho_final,
        mu_ineq=mu_ineq * obj_scale,
        lambda_eq=eq_multipliers(best_auglag_result) * obj_scale,
        constraint_A_ineq=a_ineq_report,
        constraint_C_eq=c_eq,
    )
