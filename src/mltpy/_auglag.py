"""Augmented Lagrangian (PHR) optimiser for equality/inequality constraints.

Implements the Powell–Hestenes–Rockafellar (PHR) augmented Lagrangian
algorithm of Birgin & Martínez (2014).  Equality constraints are linear;
inequalities are linear rows, optionally followed by a block of smooth
nonlinear rows (issue #115, ADR 0005 Decision 3):

    A_ineq @ theta >= b_ineq   (linear inequality)
    g_nl(theta)    >= 0        (nonlinear inequality, Jacobian J_nl(theta))
    C_eq   @ theta  = d_eq     (equality)

The two inequality blocks are stacked, ``g = [A θ − b ; g_nl(θ)]`` with
Jacobian ``[A ; J_nl(θ)]``; every formula below reads ``A`` as that stacked
Jacobian at the current iterate.

The augmented Lagrangian is:

    L_A(θ; λ, μ, ρ) = f(θ)
                     − λᵀh(θ) + (ρ/2)‖h(θ)‖²
                     + (1/(2ρ)) Σᵢ [max(0, μᵢ − ρ gᵢ(θ))² − μᵢ²]

where h(θ) = C θ − d (equality residuals) and g(θ) = A θ − b (should be ≥ 0).

Gradient:
    ∇L_A = ∇f − Cᵀλ + ρ Cᵀh(θ) − Aᵀ max(0, μ − ρ g(θ))

Outer (multiplier) updates after each inner solve at θ⁺:
    λ ← λ − ρ h(θ⁺)
    μ ← max(0, μ − ρ g(θ⁺))
    ρ ← γρ   only when max-violation failed to shrink by factor τ

Convergence: max(‖h‖_∞, ‖min(g, μ/ρ)‖_∞, ‖∇L_A‖_∞) < outer_tol.

The outer-loop defaults follow R's alabama::auglag. The inner solver is
L-BFGS-B, intentionally differing from alabama 2025.1.0's BFGS default.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np
from numpy.linalg import LinAlgError
from numpy.typing import NDArray
from scipy.optimize import Bounds, minimize, nnls

# A smooth inequality block g(θ) ≥ 0: θ ↦ (g(θ) of shape (m,), J(θ) of shape (m, n)).
NonlinearInequality = Callable[
    [NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.float64]]
]


@dataclass
class AugLagOptions:
    """Configuration for the augmented Lagrangian (PHR) solver.

    Parameters
    ----------
    rho_init:
        Initial penalty parameter ρ₀.  alabama default: 10.
    rho_growth:
        Penalty growth factor γ: ρ ← γ·ρ when violation fails to shrink.
        alabama default: 10.
    violation_shrink_factor:
        Shrink threshold τ: penalty update fires when
        ``max_violation > τ · prev_max_violation``.  alabama default: 0.25.
    outer_tol:
        Convergence tolerance on the KKT residual.  alabama default: 1e-7.
    max_outer_iter:
        Maximum number of outer (multiplier-update) iterations.
        alabama default: 50.
    rho_max:
        Upper bound on the penalty parameter ρ.  PHR theory only requires ρ
        to be "large enough"; once it exceeds this cap further growth is
        suppressed.  Without a cap, near-machine-precision residuals can
        repeatedly fail the shrink test and inflate ρ until ``ρ·g`` swamps
        ``μ`` in the multiplier update, zeroing the dual estimate.
        Default ``1e8``.
    feas_tol:
        Feasibility tolerance used by the stall-based convergence test.  An
        iterate counts as *feasible* when ``max(‖h‖∞, ‖max(0, −g)‖∞) <
        feas_tol``.  Default ``1e-7`` (matches ``outer_tol``).
    theta_tol:
        Relative parameter-change tolerance for the stall-based convergence
        test.  The outer loop also declares convergence when the iterate is
        feasible *and* the inter-outer-iteration step has stalled,
        ``‖θ⁺ − θ‖∞ ≤ theta_tol · (1 + ‖θ⁺‖∞)``.  This mirrors
        ``alabama::auglag`` (which R ``mlt`` uses), whose outer loop stops on a
        small parameter change rather than on the raw KKT residual.  It matters
        on degenerate active sets (stacked monotonicity boundaries) where the
        augmented-Lagrangian stationarity floors at ~1e-5 even though θ has
        stopped moving and matches the reference fit to many decimals.  The
        stall exit is taken only when the *projected* stationarity — the part
        of ∇f left after the best fit of equality normals (any sign) and
        working-set inequality normals (rows with ``g_i ≤ feas_tol`` or
        ``max(0, μ_i − ρ g_i) > 0``; non-negative multipliers) — and the
        duality gap ``μ*ᵀ max(g, 0)`` of that fit meet absolute tolerances
        ``1e-6`` and ``min(1e-6, outer_tol)``, respectively, in objective units.
        A stall that fails either check stops with ``converged=False``.
        Default ``1e-8``.
    inner_method:
        ``scipy.optimize.minimize`` method used for each unconstrained inner
        solve. Default ``"L-BFGS-B"`` intentionally differs from the default
        ``"BFGS"`` in alabama 2025.1.0 (used with mlt 1.8-4).
    inner_options:
        Options dict passed to ``scipy.optimize.minimize`` for the inner
        solve.  Default ``{"gtol": 1e-8, "ftol": 1e-15, "maxiter": 500}`` —
        a near-zero ``ftol`` reduces early function-value exits that leave
        the gradient looser than the requested ``gtol``. Inner values are
        centered at the first finite evaluation of each inner solve so this
        relative function tolerance does not depend on an additive constant.
    """

    rho_init: float = 10.0
    rho_growth: float = 10.0
    violation_shrink_factor: float = 0.25
    outer_tol: float = 1e-7
    max_outer_iter: int = 50
    rho_max: float = 1e8
    feas_tol: float = 1e-7
    theta_tol: float = 1e-8
    inner_method: str = "L-BFGS-B"
    inner_options: dict[str, object] = field(
        default_factory=lambda: {"gtol": 1e-8, "ftol": 1e-15, "maxiter": 500}
    )


@dataclass
class AugLagResult:
    """Result of an :func:`auglag_minimize` call.

    Parameters
    ----------
    theta:
        Optimised parameter vector, shape (n,).
    fun:
        Objective value f(θ) at the final θ (not the augmented Lagrangian).
    n_outer_iter:
        Number of outer (multiplier-update) iterations completed.
    n_inner_iter:
        Total inner (L-BFGS-B) iterations summed across all outer steps.
    converged:
        Whether the KKT residual fell below ``outer_tol``, or the verified
        stall test passed (see :class:`AugLagOptions`).
    kkt_residual:
        KKT residual at the returned θ:
        ``max(‖h‖_∞, ‖min(g, μ/ρ)‖_∞, ‖∇L_A‖_∞)``, with the multipliers
        ``(λ, μ)`` and penalty ``ρ`` in force when θ was computed.
    message:
        Human-readable status.  Unless converged, it also names the iterate
        returned when that is not the last one, and any inner-solver
        failures (count and last message).
    lambda_eq:
        Equality multiplier estimates at the returned θ, shape (m_eq,):
        ``λ − ρ h(θ)``, the PHR update of the multipliers in force.
    mu_ineq:
        Inequality multiplier estimates (≥ 0) at the returned θ,
        ``max(0, μ − ρ g(θ))``, shape (m_ineq + m_nl,): the linear rows of
        ``A_ineq`` first, then the rows of ``nonlinear_ineq`` (``m_nl = 0``
        without one).  With ``lambda_eq`` and the box multipliers they give
        ``∇L_A(θ) = ∇f − Cᵀλ − Gᵀμ − ν_lo + ν_up``, the stationarity part of
        ``kkt_residual``.
    rho_final:
        Penalty parameter ρ in force when the returned θ was computed.
    nu_lower:
        Multipliers (≥ 0) of the lower box bounds ``θ ≥ lb``, shape (n,) as
        returned by :func:`auglag_minimize`; zero on coordinates whose bound
        is inactive or absent (all zero without ``bounds``).  Read off the
        augmented-Lagrangian gradient, see :func:`auglag_minimize` (Notes).
        Defaults to an empty array only when the result is built by hand.
    nu_upper:
        Multipliers (≥ 0) of the upper box bounds ``θ ≤ ub``, shape (n,);
        same conventions as ``nu_lower``.
    n_inner_failures:
        Number of outer iterations whose inner solve reported
        ``success=False``.  Such a solve is not fatal: the KKT and stall
        tests judge its θ directly.  A ``LinAlgError`` raised by the inner
        solver ends the loop with ``converged=False`` and its own message.
    """

    theta: NDArray[np.float64]
    fun: float
    n_outer_iter: int
    n_inner_iter: int
    converged: bool
    kkt_residual: float
    message: str
    lambda_eq: NDArray[np.float64]
    mu_ineq: NDArray[np.float64]
    rho_final: float
    nu_lower: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    nu_upper: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    n_inner_failures: int = 0


def _objective_center() -> Callable[[float], float]:
    """Subtract the first finite value; undefined trials cannot set the anchor."""
    anchor: float | None = None

    def center(value: float) -> float:
        nonlocal anchor
        if anchor is None:
            if not np.isfinite(value):
                return value
            anchor = value
        return value - anchor

    return center


def _make_auglag_obj(
    fun: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    lambda_eq: NDArray[np.float64],
    mu_ineq: NDArray[np.float64],
    rho: float,
    A_ineq: NDArray[np.float64],
    b_ineq: NDArray[np.float64],
    C_eq: NDArray[np.float64],
    d_eq: NDArray[np.float64],
    m_ineq: int,
    m_eq: int,
    nonlinear_ineq: NonlinearInequality | None = None,
    m_nl: int = 0,
) -> Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]]:
    """Factory: return the augmented Lagrangian closure for one outer iteration.

    Copies multipliers by value so updates in the outer loop do not bleed
    into an already-dispatched inner solve.  ``mu_ineq`` holds the ``m_ineq``
    linear-row multipliers followed by the ``m_nl`` nonlinear-row ones; the
    nonlinear rows add ``(1/(2ρ))·Σ[φᵢ² − μᵢ²]`` with
    ``φ = max(0, μ − ρ g_nl(θ))`` and gradient ``−J_nl(θ)ᵀ φ``.
    """
    lam = lambda_eq.copy()
    mu = mu_ineq[:m_ineq].copy()
    mu_nl = mu_ineq[m_ineq:].copy()
    rho_ = float(rho)

    def obj(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        f, grad_f = fun(theta)
        L_A = float(f)
        grad = np.array(grad_f, dtype=np.float64)

        if m_eq > 0:
            h = C_eq @ theta - d_eq
            L_A += -float(lam @ h) + 0.5 * rho_ * float(h @ h)
            grad = grad - C_eq.T @ lam + rho_ * (C_eq.T @ h)

        if m_ineq > 0:
            g = A_ineq @ theta - b_ineq
            phi = np.maximum(0.0, mu - rho_ * g)
            L_A += (0.5 / rho_) * (float(phi @ phi) - float(mu @ mu))
            grad = grad - A_ineq.T @ phi

        if m_nl > 0 and nonlinear_ineq is not None:
            g_nl, J_nl = _eval_nonlinear(nonlinear_ineq, theta, theta.size, m_nl)
            phi_nl = np.maximum(0.0, mu_nl - rho_ * g_nl)
            L_A += (0.5 / rho_) * (float(phi_nl @ phi_nl) - float(mu_nl @ mu_nl))
            grad = grad - J_nl.T @ phi_nl

        return L_A, grad

    return obj


def _eval_nonlinear(
    nonlinear_ineq: NonlinearInequality,
    theta: NDArray[np.float64],
    n: int,
    m_nl: int | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate a nonlinear inequality block and check its shapes.

    Parameters
    ----------
    nonlinear_ineq:
        Callable ``θ ↦ (g(θ), J(θ))``.
    theta:
        Point of evaluation, shape (n,).
    n:
        Number of parameters.
    m_nl:
        Expected number of rows, or ``None`` on the first call (any
        ``m ≥ 0`` accepted).

    Returns
    -------
    tuple[NDArray, NDArray]
        ``g`` of shape (m,) and ``J`` of shape (m, n), as ``float64``.

    Raises
    ------
    ValueError
        If ``g`` is not 1-D (or changes length between calls), or ``J`` does
        not have shape (len(g), n).
    """
    values, jac = nonlinear_ineq(theta)
    g = np.asarray(values, dtype=np.float64)
    J = np.asarray(jac, dtype=np.float64)
    if g.ndim != 1 or (m_nl is not None and g.shape[0] != m_nl):
        expected = "(m,)" if m_nl is None else f"({m_nl},)"
        raise ValueError(
            f"nonlinear_ineq must return values of shape {expected}; got "
            f"shape {g.shape}."
        )
    if J.shape != (g.shape[0], n):
        raise ValueError(
            "nonlinear_ineq must return a Jacobian of shape (len(values), n) = "
            f"({g.shape[0]}, {n}); got shape {J.shape}."
        )
    return g, J


@dataclass(frozen=True)
class _KKTState:
    """First-order state of the PHR system at one θ.

    ``lambda_eq`` / ``mu_ineq`` are the updated estimates ``λ − ρh(θ)`` and
    ``max(0, μ − ρg(θ))`` built from the multipliers ``(λ, μ, ρ)`` in force
    when θ was computed; ``grad_L_A = ∇f − Cᵀλ_new − Gᵀμ_new − ν_lo + ν_up``
    is the stationarity part of ``kkt_residual`` for exactly these
    multipliers.
    """

    grad_f: NDArray[np.float64]
    g: NDArray[np.float64]
    A_cur: NDArray[np.float64]
    kkt_residual: float
    feasibility: float
    lambda_eq: NDArray[np.float64]
    mu_ineq: NDArray[np.float64]
    nu_lower: NDArray[np.float64]
    nu_upper: NDArray[np.float64]
    active_lower: NDArray[np.bool_]
    active_upper: NDArray[np.bool_]


def _kkt_state(
    fun: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    theta: NDArray[np.float64],
    lambda_eq: NDArray[np.float64],
    mu_ineq: NDArray[np.float64],
    rho: float,
    *,
    A_: NDArray[np.float64],
    b_: NDArray[np.float64],
    C_: NDArray[np.float64],
    d_: NDArray[np.float64],
    box: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
    nonlinear_ineq: NonlinearInequality | None,
    m_nl: int,
    feas_tol: float,
) -> _KKTState:
    """Evaluate the PHR KKT residual and multiplier estimates at ``theta``.

    ``kkt_residual = max(‖h‖∞, ‖min(g, μ/ρ)‖∞, ‖∇L_A‖∞, box violation)``
    with ``∇L_A`` projected on the box (see :func:`auglag_minimize` Notes),
    and ``feasibility = max(‖h‖∞, ‖max(0, −g)‖∞, box violation)``.
    """
    n = theta.size
    m_eq = C_.shape[0]
    h = C_ @ theta - d_ if m_eq > 0 else np.zeros(0, dtype=np.float64)
    g = A_ @ theta - b_ if A_.shape[0] > 0 else np.zeros(0, dtype=np.float64)
    # Stacked inequality Jacobian at θ: A_ itself without nonlinear rows.
    A_cur = A_
    if m_nl > 0 and nonlinear_ineq is not None:
        g_nl, J_nl = _eval_nonlinear(nonlinear_ineq, theta, n, m_nl)
        g = np.concatenate([g, g_nl])
        A_cur = np.vstack([A_, J_nl])

    _, grad = fun(theta)
    grad_f = np.array(grad, dtype=np.float64)
    lambda_new = lambda_eq - rho * h if m_eq > 0 else lambda_eq.copy()
    mu_new = np.maximum(0.0, mu_ineq - rho * g)
    # Same operation order as the update; algebraically ∇f − Cᵀλ_new − Gᵀμ_new.
    grad_L_A = grad_f.copy()
    if m_eq > 0:
        grad_L_A = grad_L_A - C_.T @ lambda_eq + rho * (C_.T @ h)
    if g.size:
        grad_L_A = grad_L_A - A_cur.T @ mu_new

    # Box bounds: multipliers read off ∇L_A on active coordinates;
    # stationarity is measured on the box-projected gradient.
    box_viol = 0.0
    nu_lower = np.zeros(n, dtype=np.float64)
    nu_upper = np.zeros(n, dtype=np.float64)
    active_lower = np.zeros(n, dtype=bool)
    active_upper = np.zeros(n, dtype=bool)
    if box is not None:
        nu_lower, nu_upper, active_lower, active_upper = _bound_multipliers(
            theta, grad_L_A, box[0], box[1], feas_tol
        )
        grad_L_A = grad_L_A - nu_lower + nu_upper
        box_viol = float(
            np.max(np.maximum(0.0, np.maximum(box[0] - theta, theta - box[1])))
        )

    eq_viol = float(np.max(np.abs(h))) if m_eq > 0 else 0.0
    ineq_kkt = float(np.max(np.abs(np.minimum(g, mu_ineq / rho)))) if g.size else 0.0
    ineq_viol = float(np.max(np.maximum(0.0, -g))) if g.size else 0.0
    stationarity = float(np.max(np.abs(grad_L_A))) if n else 0.0
    return _KKTState(
        grad_f=grad_f,
        g=g,
        A_cur=A_cur,
        kkt_residual=max(eq_viol, ineq_kkt, stationarity, box_viol),
        feasibility=max(eq_viol, ineq_viol, box_viol),
        lambda_eq=lambda_new,
        mu_ineq=mu_new,
        nu_lower=nu_lower,
        nu_upper=nu_upper,
        active_lower=active_lower,
        active_upper=active_upper,
    )


def _projected_stationarity(
    grad_f: NDArray[np.float64],
    C_eq: NDArray[np.float64],
    A_work: NDArray[np.float64],
    g_work: NDArray[np.float64],
) -> tuple[float, float]:
    """Part of ∇f that no admissible combination of constraint normals explains.

    Parameters
    ----------
    grad_f:
        Objective gradient ∇f(θ), shape (n,).
    C_eq:
        Equality constraint matrix, shape (m_eq, n); zero rows when absent.
    A_work:
        Working-set rows 𝒜 of the inequality matrix, shape (m_w, n); zero rows
        when the working set is empty.
    g_work:
        Inequality residuals ``g_i = a_iᵀθ − b_i`` of those rows, shape (m_w,).

    Returns
    -------
    tuple[float, float]
        ``(‖r‖∞, gap)`` with ``r = ∇f − Cᵀλ* − A_𝒜ᵀμ*``,

            (λ*, μ*) = argmin_{λ free, μ ≥ 0} ‖∇f − Cᵀλ − A_𝒜ᵀμ‖₂,

        and ``gap = Σᵢ μ*ᵢ · max(gᵢ, 0)``, the complementarity (duality-gap)
        term of the fitted multipliers on rows that still have slack.

    Raises
    ------
    RuntimeError
        Propagated from ``scipy.optimize.nnls`` if Lawson–Hanson exhausts
        its iteration budget.

    Notes
    -----
    First-order optimality for ``min f`` s.t. ``Cθ = d``, ``Aθ ≥ b`` asks
    for ``∇f = Cᵀλ + Aᵀμ`` with ``μ ≥ 0`` supported on the active rows 𝒜.
    ``r`` is the residual of the best such representation, so ``r = 0``
    exactly at a KKT point.  If ``r ≠ 0`` then ``d = −r`` is a first-order
    feasible descent direction: the NNLS optimality conditions give
    ``A_𝒜 r ≤ 0`` and ``μ*ᵀ A_𝒜 r = 0``, and the projection gives
    ``C r = 0``, hence ``C d = 0``, ``A_𝒜 d ≥ 0`` and ``∇fᵀd = −‖r‖₂²``.
    A constraint on one parameter therefore never absorbs gradient in a
    direction its normal does not span, and an inequality never absorbs
    gradient of the wrong sign (one whose descent direction −∇f points
    into its feasible side).  The
    multipliers are re-fitted here instead of taken from the solver's
    running estimates, which can lag on degenerate (stacked) active sets.

    A working-set row may still carry a little slack (PHR leaves
    ``gᵢ ≈ (μᵢ − φᵢ)/ρ > 0`` on a binding row while the multiplier estimate
    is off).  Using such a row is legitimate only if its slack is
    negligible, which ``gap`` measures in objective units: for a convex
    problem at a stationary point, ``f(θ)`` exceeds the Lagrangian dual bound
    by exactly ``μ*ᵀg``.

    The free equality multipliers are eliminated by projecting onto
    ``null(C)``: with ``P = I − C⁺C`` the problem becomes the plain NNLS
    ``min_{μ ≥ 0} ‖P∇f − (P A_𝒜ᵀ) μ‖₂`` (Lawson–Hanson, ``scipy.optimize.nnls``),
    whose residual equals ``r``.
    """
    r = np.asarray(grad_f, dtype=np.float64)
    a_t = np.asarray(A_work, dtype=np.float64).T
    if C_eq.shape[0] > 0:
        # Orthogonal projection onto null(C); lstsq tolerates rank-deficient C.
        c_t = C_eq.T

        def project(v: NDArray[np.float64]) -> NDArray[np.float64]:
            coef = np.linalg.lstsq(c_t, v, rcond=None)[0]
            return np.asarray(v - c_t @ coef, dtype=np.float64)

        r = project(r)
        a_t = project(a_t) if a_t.shape[1] > 0 else a_t
    gap = 0.0
    if a_t.shape[1] > 0:
        mu, _rnorm = nnls(a_t, r)
        r = r - a_t @ mu
        gap = float(mu @ np.maximum(np.asarray(g_work, dtype=np.float64), 0.0))
    return (float(np.max(np.abs(r))) if r.size else 0.0), gap


# scipy.optimize.minimize methods that accept both ``bounds`` and ``jac=True``.
_BOUNDED_INNER_METHODS = frozenset({"L-BFGS-B", "TNC", "SLSQP", "trust-constr"})


def _validate_bounds(
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
    n: int,
    inner_method: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Validate the box ``lb ≤ θ ≤ ub`` passed to :func:`auglag_minimize`.

    Parameters
    ----------
    bounds:
        ``(lb, ub)``, each of shape (n,), or ``None``.  ``±inf`` marks an
        absent bound.
    n:
        Number of parameters.
    inner_method:
        ``AugLagOptions.inner_method``; must accept box bounds.

    Returns
    -------
    tuple[NDArray, NDArray] or None
        ``(lb, ub)`` as ``float64`` arrays, or ``None``.

    Raises
    ------
    ValueError
        If ``lb`` / ``ub`` do not have shape (n,), contain NaN, if some
        ``lb_j = +inf`` or ``ub_j = −inf`` (empty box), if ``lb_j > ub_j``, or
        if ``inner_method`` cannot take bounds.
    """
    if bounds is None:
        return None
    lb = np.asarray(bounds[0], dtype=np.float64)
    ub = np.asarray(bounds[1], dtype=np.float64)
    if lb.shape != (n,) or ub.shape != (n,):
        raise ValueError(
            f"bounds must be a pair (lb, ub) of arrays of shape ({n},); got "
            f"shapes {lb.shape} and {ub.shape}."
        )
    nan_idx = np.flatnonzero(np.isnan(lb) | np.isnan(ub)).tolist()
    if nan_idx:
        raise ValueError(
            "bounds must not contain NaN (use ±inf for no bound); got NaN at "
            f"indices {nan_idx}."
        )
    empty_idx = np.flatnonzero((lb == np.inf) | (ub == -np.inf)).tolist()
    if empty_idx:
        raise ValueError(
            "bounds give an empty box: every lb must be < +inf and every ub "
            f"> −inf; violated at indices {empty_idx}."
        )
    if np.any(lb > ub):
        bad = np.flatnonzero(lb > ub).tolist()
        raise ValueError(f"bounds must satisfy lb <= ub; violated at indices {bad}.")
    if inner_method not in _BOUNDED_INNER_METHODS:
        raise ValueError(
            "bounds require an inner_method that accepts box bounds "
            f"({sorted(_BOUNDED_INNER_METHODS)}); got {inner_method!r}."
        )
    return lb, ub


def _bound_multipliers(
    theta: NDArray[np.float64],
    grad_L_A: NDArray[np.float64],
    lb: NDArray[np.float64],
    ub: NDArray[np.float64],
    tol: float,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]
]:
    """Box multipliers read off the augmented-Lagrangian gradient.

    Parameters
    ----------
    theta:
        Current iterate, shape (n,).
    grad_L_A:
        ``∇_θ L_A`` at ``theta`` (objective gradient minus the PHR
        constraint forces), shape (n,).
    lb, ub:
        Box bounds, shape (n,).
    tol:
        A bound counts as active when its slack is at most ``tol``.

    Returns
    -------
    nu_lower, nu_upper : NDArray of shape (n,)
        ``ν_lo,j = max(∂_j L_A, 0)`` on active lower bounds and
        ``ν_up,j = max(−∂_j L_A, 0)`` on active upper bounds; zero elsewhere.
    active_lower, active_upper : NDArray[bool] of shape (n,)
        Activity masks.

    Notes
    -----
    The KKT conditions of ``min L_A`` over the box are
    ``∇L_A = ν_lo − ν_up`` with ``ν ≥ 0`` supported on active bounds.  The
    projected residual ``∇L_A − ν_lo + ν_up`` is therefore ``∇L_A`` on free
    coordinates and only the wrong-signed part on active ones.
    """
    active_lower = (theta - lb) <= tol
    active_upper = (ub - theta) <= tol
    nu_lower = np.where(active_lower, np.maximum(grad_L_A, 0.0), 0.0)
    nu_upper = np.where(active_upper, np.maximum(-grad_L_A, 0.0), 0.0)
    return nu_lower, nu_upper, active_lower, active_upper


def _as_rows(
    M: NDArray[np.float64] | None,
    rhs: NDArray[np.float64] | None,
    n: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Concrete ``(M, rhs)``: zero rows when absent, zero ``rhs`` when omitted."""
    if M is None or np.asarray(M).shape[0] == 0:
        return np.zeros((0, n), dtype=np.float64), np.zeros(0, dtype=np.float64)
    M_ = np.asarray(M, dtype=np.float64)
    if rhs is None:
        return M_, np.zeros(M_.shape[0], dtype=np.float64)
    return M_, np.asarray(rhs, dtype=np.float64)


def auglag_minimize(
    fun: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    x0: NDArray[np.float64],
    *,
    A_ineq: NDArray[np.float64] | None,
    b_ineq: NDArray[np.float64] | None,
    C_eq: NDArray[np.float64] | None,
    d_eq: NDArray[np.float64] | None,
    options: AugLagOptions | None = None,
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    nonlinear_ineq: NonlinearInequality | None = None,
    inner_minimize: Callable[..., Any] | None = None,
) -> AugLagResult:
    """Minimise a smooth objective subject to equality/inequality constraints.

    Parameters
    ----------
    fun:
        Objective returning ``(f, ∇f)``.  Must be smooth; ``∇f`` is the
        gradient at ``theta``.
    x0:
        Starting point, shape (n,).
    A_ineq:
        Inequality constraint matrix, shape (m_ineq, n): ``A_ineq @ θ ≥ b_ineq``.
        Pass ``None`` or a zero-row matrix to omit.
    b_ineq:
        Right-hand side for inequality constraints, shape (m_ineq,).
        Defaults to zeros when ``A_ineq`` is provided without ``b_ineq``.
    C_eq:
        Equality constraint matrix, shape (m_eq, n): ``C_eq @ θ = d_eq``.
        Pass ``None`` or a zero-row matrix to omit.
    d_eq:
        Right-hand side for equality constraints, shape (m_eq,).
        Defaults to zeros when ``C_eq`` is provided without ``d_eq``.
    options:
        :class:`AugLagOptions` controlling the outer loop.  Defaults to
        :class:`AugLagOptions` with all default values (alabama-parity).
    bounds:
        Optional box ``(lb, ub)``, each of shape (n,), with ``±inf`` for an
        absent bound, enforced inside every inner solve (see Notes).
        ``None`` (default) leaves the inner solve unconstrained.
    nonlinear_ineq:
        Optional smooth inequality block ``g(θ) ≥ 0``: a callable returning
        ``(g(θ), J(θ))`` with shapes (m_nl,) and (m_nl, n), ``J = ∂g/∂θ``.
        Its rows are stacked below ``A_ineq`` (see Notes).  ``None``
        (default) leaves the solve exactly as with linear rows only.
    inner_minimize:
        The minimiser each inner solve calls, with the signature of
        :func:`scipy.optimize.minimize`, the default.  Tests script it
        (#329).  ``Any`` because ``OptimizeResult``'s fields have no static
        types.

    Returns
    -------
    AugLagResult
        Contains the optimised θ, multipliers, convergence status, and KKT
        residual.

    Raises
    ------
    ValueError
        If ``bounds`` is malformed (see :func:`_validate_bounds`) or
        ``options.inner_method`` cannot take box bounds, or if
        ``nonlinear_ineq`` returns arrays of the wrong shape.
    TypeError
        If ``nonlinear_ineq`` is neither ``None`` nor callable.

    Notes
    -----
    The PHR augmented Lagrangian is minimised by an outer loop that updates
    multipliers and (occasionally) the penalty ρ.  Each outer step delegates
    an unconstrained inner solve to L-BFGS-B (configurable via
    ``AugLagOptions.inner_method``).

    **Box bounds.**  With ``bounds=(lb, ub)`` each inner subproblem is
    ``min L_A(θ)`` over the box ``Ω = {lb ≤ θ ≤ ub}`` rather than over
    ``ℝⁿ``: the lower-level-box form of Birgin & Martínez (2014, ch. 4),
    whose ALGENCAN solves box-constrained subproblems.  The inner solver
    keeps every iterate in ``Ω`` (``x0`` is projected onto it).  This matters
    when ``f`` is unbounded below outside a bound — a PHR row only adds a
    penalty quadratic in the violation, so ``min_{ℝⁿ} L_A`` need not exist,
    whereas ``min_Ω L_A`` does.  The bounds carry no PHR multipliers; their
    multipliers ``ν_lo, ν_up ≥ 0`` are read off ``∇L_A`` on active
    coordinates (``nu_lower`` / ``nu_upper``), the stationarity part of the
    KKT residual uses the box-projected ``∇L_A − ν_lo + ν_up``, and the
    stall test adds the active bounds to its working set.  A bound may also
    be listed as a row of ``A_ineq``; that row then stays feasible, keeps a
    zero PHR multiplier and leaves the force to ``ν``.

    **Nonlinear inequalities.**  With ``nonlinear_ineq`` the PHR treatment of
    a row ``g_i(θ) ≥ 0`` is the linear one with the constant row
    ``A_ineq[i]`` replaced by ``J(θ)[i]`` at the current iterate (ADR 0005
    Decision 3; ``alabama::auglag``'s ``hin`` / ``hin.jac``): the penalty and
    the multiplier update ``μ ← max(0, μ − ρ g(θ⁺))`` use ``g_i(θ)``, the
    gradient contribution is ``−J(θ)ᵀφ``, the KKT residual and feasibility
    include the rows, and the stall test takes their working-set normals
    from ``J(θ)``, i.e. it checks first-order stationarity of the
    linearisation at θ.  ``mu_ineq`` lists the linear rows first.

    References
    ----------
    Birgin, E. G. & Martínez, J. M. (2014). *Practical Augmented Lagrangian
    Methods for Constrained Optimization*.  SIAM.
    """
    if options is None:
        options = AugLagOptions()
    if inner_minimize is None:
        # Transitional (#329): looks ``minimize`` up at call time, for the
        # tests that still patch this module's name.
        inner_minimize = minimize

    x0_arr = np.asarray(x0, dtype=np.float64)
    n = x0_arr.size
    box = _validate_bounds(bounds, n, options.inner_method)
    inner_bounds: Bounds | None = None
    if box is not None:
        inner_bounds = Bounds(box[0], box[1])
        x0_arr = np.clip(x0_arr, box[0], box[1])

    A_, b_ = _as_rows(A_ineq, b_ineq, n)
    C_, d_ = _as_rows(C_eq, d_eq, n)
    m_ineq = A_.shape[0]
    m_eq = C_.shape[0]

    m_nl = 0
    if nonlinear_ineq is not None:
        if not callable(nonlinear_ineq):
            raise TypeError(
                "nonlinear_ineq must be a callable θ ↦ (values, Jacobian) or "
                f"None; got {type(nonlinear_ineq).__name__}."
            )
        m_nl = _eval_nonlinear(nonlinear_ineq, x0_arr, n, None)[0].shape[0]
    # Inequality rows: the m_ineq linear rows, then the m_nl nonlinear ones.
    m_all = m_ineq + m_nl

    lambda_eq = np.zeros(m_eq, dtype=np.float64)
    mu_ineq = np.zeros(m_all, dtype=np.float64)
    rho = float(options.rho_init)

    theta = x0_arr.copy()
    prev_max_violation = np.inf
    n_outer_iter = 0
    n_inner_iter = 0
    converged = False
    message = "Maximum outer iterations reached without convergence."
    inner_failures: list[tuple[int, str]] = []

    def state_at(
        t: NDArray[np.float64],
        lam: NDArray[np.float64],
        mu: NDArray[np.float64],
        rho_t: float,
    ) -> _KKTState:
        return _kkt_state(
            fun,
            t,
            lam,
            mu,
            rho_t,
            A_=A_,
            b_=b_,
            C_=C_,
            d_=d_,
            box=box,
            nonlinear_ineq=nonlinear_ineq,
            m_nl=m_nl,
            feas_tol=options.feas_tol,
        )

    # Track the best (lowest-KKT) feasible iterate seen.  On degenerate active
    # sets the per-outer-iteration KKT residual can bounce around its floor; we
    # return the best iterate rather than whichever one the loop happened to
    # exit on.  Its state holds the KKT residual and the multiplier estimates
    # of that iterate itself (not those of a later multiplier update).
    best: tuple[NDArray[np.float64], _KKTState, float, int] | None = None
    best_kkt = np.inf
    best_feasible = False

    for outer_iter in range(options.max_outer_iter):
        n_outer_iter = outer_iter + 1

        center = _objective_center()

        def centered_fun(t: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            value, gradient = fun(t)
            return center(float(value)), gradient

        inner_obj = _make_auglag_obj(
            centered_fun,
            lambda_eq,
            mu_ineq,
            rho,
            A_,
            b_,
            C_,
            d_,
            m_ineq,
            m_eq,
            nonlinear_ineq=nonlinear_ineq,
            m_nl=m_nl,
        )
        try:
            result = inner_minimize(
                inner_obj,
                theta,
                method=options.inner_method,
                jac=True,
                bounds=inner_bounds,
                options=options.inner_options,
            )
        except LinAlgError as exc:
            message = (
                f"Inner solver ({options.inner_method}) raised LinAlgError at "
                f"outer iteration {n_outer_iter} of {options.max_outer_iter}: "
                f"{exc}."
            )
            break
        theta_new = np.asarray(result.x, dtype=np.float64)
        n_inner_iter += int(getattr(result, "nit", 0))
        if not result.success:
            # Recorded, not fatal: the KKT and stall tests below judge θ itself.
            inner_failures.append((n_outer_iter, str(result.message)))
        if not np.isfinite(theta_new).all():
            message = (
                f"Inner solver ({options.inner_method}) returned non-finite "
                f"parameters at outer iteration {n_outer_iter}: "
                f"{result.message}."
            )
            break
        # Step taken by this outer iteration, used by the stall test below.
        theta_step = float(np.max(np.abs(theta_new - theta))) if theta.size else 0.0
        theta = theta_new

        # KKT residual (equality violation, inequality complementarity,
        # stationarity) with the multipliers in force; ``feasibility`` is the raw
        # primal violation, used by the penalty update and the stall test.
        state = state_at(theta, lambda_eq, mu_ineq, rho)
        g = state.g
        kkt_residual = state.kkt_residual
        feasibility = state.feasibility

        feasible = feasibility < options.feas_tol
        if (feasible and not best_feasible) or (
            feasible == best_feasible and kkt_residual < best_kkt
        ):
            best_feasible = feasible
            best_kkt = kkt_residual
            best = (theta.copy(), state, rho, n_outer_iter)

        if kkt_residual < options.outer_tol:
            converged = True
            message = "KKT conditions satisfied."
            break

        # A small step needs projected stationarity and a small duality gap;
        # an objective constant cannot enlarge either tolerance (ADR 0006).
        stalled = outer_iter >= 1 and (
            theta_step <= options.theta_tol * (1.0 + float(np.max(np.abs(theta))))
        )
        if stalled and feasibility < options.feas_tol:
            working = (state.mu_ineq > 0.0) | (g <= options.feas_tol)
            # Active box bounds join the working set as rows ±e_j with
            # slacks θ_j − lb_j (lower) and ub_j − θ_j (upper).
            A_work = state.A_cur[working]
            g_work = g[working]
            if box is not None and (
                state.active_lower.any() or state.active_upper.any()
            ):
                eye = np.eye(n, dtype=np.float64)
                A_work = np.vstack(
                    [A_work, eye[state.active_lower], -eye[state.active_upper]]
                )
                g_work = np.concatenate(
                    [
                        g_work,
                        (theta - box[0])[state.active_lower],
                        (box[1] - theta)[state.active_upper],
                    ]
                )
            projected, gap = _projected_stationarity(state.grad_f, C_, A_work, g_work)
            stationarity_floor = 1e-6
            gap_tol = min(1e-6, options.outer_tol)
            if projected > stationarity_floor or gap > gap_tol:
                message = (
                    "Inner solver stalled: parameters stopped moving at a "
                    "feasible point whose gradient the active constraints do "
                    f"not explain (projected stationarity {projected:.2e}, "
                    f"duality gap {gap:.2e}, tolerances {stationarity_floor:.2e} "
                    f"and {gap_tol:.2e}; "
                    f"KKT residual {kkt_residual:.2e})."
                )
                break
            converged = True
            message = (
                "Converged: feasible and parameter change below tolerance "
                f"(KKT residual {kkt_residual:.2e}; projected stationarity "
                f"{projected:.2e} and duality gap {gap:.2e} within tolerances "
                f"{stationarity_floor:.2e} and {gap_tol:.2e})."
            )
            # The current θ is the converged point; record it as best.
            best_kkt = kkt_residual
            best = (theta.copy(), state, rho, n_outer_iter)
            break

        # Multiplier updates: the estimates the state already holds.
        lambda_eq = state.lambda_eq
        mu_ineq = state.mu_ineq

        # Penalty update: grow ρ only when the iterate is still infeasible AND
        # the violation failed to shrink by the required factor AND ρ is below
        # its cap.  Gating on ``feasibility > feas_tol`` is essential: once the
        # constraints are satisfied, continuing to grow ρ (as the bare
        # shrink-test would, since a tiny residual still "fails" relative to an
        # even tinier previous one) drives ρ to ``rho_max``, wrecks the inner
        # problem's conditioning, and *degrades* an already-good iterate
        # (stationarity climbing back from ~1e-5 to ~1e-2).
        current_max_violation = feasibility
        insufficient_decrease = (
            current_max_violation > options.violation_shrink_factor * prev_max_violation
        )
        if (
            current_max_violation > options.feas_tol
            and insufficient_decrease
            and rho < options.rho_max
        ):
            rho = min(options.rho_growth * rho, options.rho_max)
        prev_max_violation = current_max_violation

    if best is None:
        # No inner solve completed: report the start with its own diagnostics.
        best = (x0_arr.copy(), state_at(x0_arr, lambda_eq, mu_ineq, rho), rho, 0)
    theta, state, rho_best, best_iter = best
    if not converged:
        if best_iter != n_outer_iter:
            where = (
                "the starting point"
                if best_iter == 0
                else f"outer iteration {best_iter} of {n_outer_iter}"
            )
            kind = "feasible" if best_feasible else "infeasible"
            message += (
                f" Returned the lowest-KKT {kind} iterate from {where} "
                f"(KKT residual {state.kkt_residual:.2e})."
            )
        if inner_failures:
            last_iter, last_message = inner_failures[-1]
            message += (
                f" The inner solver ({options.inner_method}) reported failure in "
                f"{len(inner_failures)} of {n_outer_iter} outer iterations "
                f"(last at outer iteration {last_iter}: {last_message!r})."
            )
    f_final = float(fun(theta)[0])

    return AugLagResult(
        theta=theta,
        fun=f_final,
        n_outer_iter=n_outer_iter,
        n_inner_iter=n_inner_iter,
        converged=converged,
        kkt_residual=float(state.kkt_residual),
        message=message,
        lambda_eq=state.lambda_eq,
        mu_ineq=state.mu_ineq,
        rho_final=rho_best,
        nu_lower=state.nu_lower,
        nu_upper=state.nu_upper,
        n_inner_failures=len(inner_failures),
    )


def auglag_reevaluate(
    fun: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    theta: NDArray[np.float64],
    result: AugLagResult,
    *,
    A_ineq: NDArray[np.float64] | None,
    b_ineq: NDArray[np.float64] | None,
    C_eq: NDArray[np.float64] | None,
    d_eq: NDArray[np.float64] | None,
    options: AugLagOptions | None = None,
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    nonlinear_ineq: NonlinearInequality | None = None,
) -> AugLagResult:
    """Recompute an :class:`AugLagResult`'s diagnostics at a new ``theta``.

    Used when a later stage (e.g. a polish step) replaces the solver's θ: the
    new θ is scored as the next outer iteration would score it, with the
    result's multipliers ``(λ, μ)`` and penalty ``ρ`` in force.

    Parameters
    ----------
    fun:
        Objective returning ``(f, ∇f)``, as passed to :func:`auglag_minimize`.
    theta:
        New parameter vector, shape (n,).
    result:
        The solver result whose θ is replaced.
    A_ineq, b_ineq, C_eq, d_eq, options, bounds, nonlinear_ineq:
        The constraint system and options of the original solve.

    Returns
    -------
    AugLagResult
        ``result`` with ``theta``, ``fun``, ``kkt_residual``, ``lambda_eq``,
        ``mu_ineq``, ``nu_lower`` and ``nu_upper`` evaluated at ``theta``
        (multipliers updated as in :func:`auglag_minimize`); the status,
        message and counters are unchanged.

    Raises
    ------
    ValueError
        If ``theta`` does not have the solver's shape (n,), or the constraint
        system is malformed (see :func:`auglag_minimize`).
    """
    if options is None:
        options = AugLagOptions()
    t = np.asarray(theta, dtype=np.float64)
    if t.shape != result.theta.shape:
        raise ValueError(
            f"theta must have the solver's shape {result.theta.shape}; got "
            f"shape {t.shape}."
        )
    n = t.size
    box = _validate_bounds(bounds, n, options.inner_method)
    A_, b_ = _as_rows(A_ineq, b_ineq, n)
    C_, d_ = _as_rows(C_eq, d_eq, n)
    m_nl = result.mu_ineq.size - A_.shape[0]
    state = _kkt_state(
        fun,
        t,
        result.lambda_eq,
        result.mu_ineq,
        result.rho_final,
        A_=A_,
        b_=b_,
        C_=C_,
        d_=d_,
        box=box,
        nonlinear_ineq=nonlinear_ineq,
        m_nl=m_nl,
        feas_tol=options.feas_tol,
    )
    return replace(
        result,
        theta=t.copy(),
        fun=float(fun(t)[0]),
        kkt_residual=state.kkt_residual,
        lambda_eq=state.lambda_eq,
        mu_ineq=state.mu_ineq,
        nu_lower=state.nu_lower,
        nu_upper=state.nu_upper,
    )
