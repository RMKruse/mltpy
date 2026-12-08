"""Tests for mltpy._polish: the active-set Newton polish (issue #177, ADR 0008).

Every problem here has a closed-form constrained minimiser, so the polished
point is checked against the exact answer rather than against a solver.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from mltpy._polish import PolishProblem, active_set_polish
from mltpy.likelihood import InfeasibleParameterError

Vec = NDArray[np.float64]


def _quadratic(
    c: Vec, scale: float = 1.0, shift: float = 0.0
) -> tuple[Callable[[Vec], tuple[float, Vec]], Callable[[Vec], Vec]]:
    """F(θ) = scale·½‖θ − c‖² + shift, with its gradient and Hessian."""

    def fun(theta: Vec) -> tuple[float, Vec]:
        r = theta - c
        return float(scale * 0.5 * r @ r + shift), scale * r

    def hess(theta: Vec) -> Vec:
        return scale * np.eye(theta.size)

    return fun, hess


def _problem(
    c: Vec,
    A: Vec | None = None,
    b: Vec | None = None,
    C: Vec | None = None,
    d: Vec | None = None,
    **kwargs: float,
) -> PolishProblem:
    n = c.size
    fun, hess = _quadratic(c, **kwargs)
    return PolishProblem(
        fun=fun,
        hess=hess,
        A=np.zeros((0, n)) if A is None else A,
        b=np.zeros(0) if b is None else b,
        C=np.zeros((0, n)) if C is None else C,
        d=np.zeros(0) if d is None else d,
    )


class _Disk:
    """Nonlinear row g(θ) = 1 − θ₀² − θ₁² ≥ 0 (unit disk), with its Hessian."""

    def __call__(self, theta: Vec) -> tuple[Vec, Vec]:
        return np.array([1.0 - theta @ theta]), -2.0 * theta[None, :]

    def hessian(self, theta: Vec, v: Vec) -> Vec:
        return -2.0 * float(v[0]) * np.eye(theta.size)


# ---------------------------------------------------------------------------
# Analytical happy paths
# ---------------------------------------------------------------------------


def test_interior_point_is_a_newton_step_to_the_minimiser() -> None:
    c = np.array([0.3, -1.2, 2.0])
    result = active_set_polish(_problem(c), c + np.array([1e-3, -2e-3, 5e-4]))
    assert result.converged
    assert_allclose(result.theta, c, rtol=0, atol=1e-15)
    assert result.working.size == 0
    assert result.price == 0.0


def test_single_active_row_lands_exactly_on_the_boundary() -> None:
    """min ½‖θ‖² s.t. θ₀ + θ₁ ≥ 1: θ* = (½, ½), λ = ½."""
    A, b = np.array([[1.0, 1.0]]), np.array([1.0])
    theta0 = np.array([0.5 + 1e-7, 0.5 - 3e-7])  # violated by 2e-7 (auglag-like)
    result = active_set_polish(_problem(np.zeros(2), A, b), theta0)
    assert result.converged
    assert_allclose(result.theta, [0.5, 0.5], rtol=0, atol=1e-15)
    assert_array_equal(result.working, [0])
    assert_allclose(result.multipliers_ineq, [0.5], rtol=1e-12)
    # First-order price of restoring θ₀ onto the row: |λ|·|c(θ₀)| = ½·2e-7.
    assert_allclose(result.price, 0.5 * 2e-7, rtol=1e-6)


def test_dependent_active_rows_are_harmless() -> None:
    """50 active rows of rank 2 in ℝ³ (LICQ fails), consistent at θ*.

    The rows are a_k = (cos t_k, sin t_k, 0) with t_k ∈ [0, π/2] and
    b_k = a_k·θ*, so all hold with equality at θ*.  With ∇F(θ*) = θ* − c =
    a_0 + a_49 (non-negative multipliers) θ* is the minimiser.
    """
    t = np.linspace(0.0, np.pi / 2, 50)
    A = np.column_stack([np.cos(t), np.sin(t), np.zeros(50)])
    theta_star = np.array([0.0, 0.0, 0.7])
    b = A @ theta_star
    c = theta_star - (A[0] + A[-1])
    rng = np.random.default_rng(0)
    theta0 = theta_star + 3e-8 * rng.standard_normal(3)
    result = active_set_polish(_problem(c, A, b), theta0)
    assert result.converged
    assert_allclose(result.theta, theta_star, rtol=0, atol=1e-14)
    assert np.min(A @ result.theta - b) >= -1e-15


def test_equality_rows_hold_exactly() -> None:
    """min ½‖θ − c‖² s.t. θ₀ − θ₁ = 0.2 (a pin-like row): orthogonal projection."""
    C, d = np.array([[1.0, -1.0, 0.0]]), np.array([0.2])
    c = np.array([1.0, 2.0, 3.0])
    shift = (C @ c - d) / (C @ C.T)[0, 0]
    expected = c - C[0] * shift
    result = active_set_polish(_problem(c, C=C, d=d), expected + 1e-6)
    assert result.converged
    assert_allclose(result.theta, expected, rtol=0, atol=1e-15)
    assert np.max(np.abs(C @ result.theta - d)) <= 1e-15
    assert_allclose(result.multipliers_eq, -shift, rtol=1e-12)


def test_row_with_a_negative_multiplier_is_released() -> None:
    """x₀ ≥ 0 starts inside the activity threshold but is inactive at c."""
    A, b = np.array([[1.0, 0.0]]), np.array([0.0])
    c = np.array([5e-7, 0.25])
    result = active_set_polish(_problem(c, A, b), np.array([1e-8, 0.2]))
    assert result.converged
    assert result.n_released == 1
    assert result.working.size == 0
    assert_allclose(result.theta, c, rtol=0, atol=1e-15)


def test_step_crossing_an_inactive_row_stops_there_and_adds_it() -> None:
    """Ratio test: the Newton step towards c = (−1, 0) crosses x₀ ≥ 0."""
    A, b = np.array([[1.0, 0.0]]), np.array([0.0])
    result = active_set_polish(
        _problem(np.array([-1.0, 0.0]), A, b), np.array([0.5, 0.1])
    )
    assert result.converged
    assert result.n_added == 1
    assert_array_equal(result.working, [0])
    assert_allclose(result.theta, [0.0, 0.0], rtol=0, atol=1e-15)
    assert result.theta[0] >= 0.0


def test_nonlinear_row_uses_the_lagrangian_hessian() -> None:
    """Projection of c = (2, 1) onto the unit disk: θ* = c/‖c‖, λ = (‖c‖ − 1)/2.

    The reduced Hessian of F alone is 1 along the tangent; the Lagrangian's
    is ‖c‖.  Without the curvature term Newton converges only linearly.
    """
    c = np.array([2.0, 1.0])
    theta_star = c / np.linalg.norm(c)
    angle = 1e-4
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    theta0 = (1.0 + 1e-8) * rot @ theta_star
    fun, hess = _quadratic(c)
    problem = PolishProblem(
        fun=fun,
        hess=hess,
        A=np.zeros((0, 2)),
        b=np.zeros(0),
        C=np.zeros((0, 2)),
        d=np.zeros(0),
        nonlinear=_Disk(),
    )
    result = active_set_polish(problem, theta0)
    assert result.converged
    assert result.n_iter <= 5
    assert_allclose(result.theta, theta_star, rtol=0, atol=1e-14)
    assert_allclose(
        result.multipliers_ineq, [(np.linalg.norm(c) - 1.0) / 2.0], rtol=1e-10
    )


def test_a_start_at_the_minimiser_converges_without_moving() -> None:
    c = np.array([0.25, -0.5])
    result = active_set_polish(_problem(c), c.copy())
    assert result.converged
    assert_array_equal(result.theta, c)


def test_gently_sloping_valley_is_not_converged() -> None:
    """F = ½θ₀² + 1e-7·θ₁ has gradient 1e-7 and no minimiser in θ₁.

    A gradient test at the gate's 1e-6 would accept every point; the Newton
    step (1e-7 over zero curvature) never becomes negligible, so the polish
    stops at its iteration cap and does not claim convergence (the #209
    truncated witness, ADR 0008).
    """

    def fun(theta: Vec) -> tuple[float, Vec]:
        return float(0.5 * theta[0] ** 2 + 1e-7 * theta[1]), np.array([theta[0], 1e-7])

    problem = PolishProblem(
        fun=fun,
        hess=lambda t: np.diag([1.0, 0.0]),
        A=np.zeros((0, 2)),
        b=np.zeros(0),
        C=np.zeros((0, 2)),
        d=np.zeros(0),
    )
    result = active_set_polish(problem, np.array([1e-3, 0.0]), max_iter=5)
    assert not result.converged
    assert "iteration limit" in result.reason
    assert result.n_iter == 5


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_one_parameter() -> None:
    result = active_set_polish(_problem(np.array([3.0])), np.array([2.5]))
    assert result.converged
    assert_allclose(result.theta, [3.0], rtol=0, atol=1e-15)


def test_working_rows_fixing_every_parameter_leave_no_free_direction() -> None:
    C, d = np.eye(2), np.array([0.5, -0.5])
    result = active_set_polish(
        _problem(np.zeros(2), C=C, d=d), np.array([0.5 + 1e-9, -0.5])
    )
    assert result.converged
    assert_allclose(result.theta, d, rtol=0, atol=1e-16)


def test_infeasible_trial_points_are_backtracked() -> None:
    """F(x) = x − 2 log x on x > 0; a full Newton step from x = 5 leaves it."""

    def fun(theta: Vec) -> tuple[float, Vec]:
        x = float(theta[0])
        if x <= 0.0:
            raise InfeasibleParameterError("x must be positive")
        return x - 2.0 * np.log(x), np.array([1.0 - 2.0 / x])

    problem = PolishProblem(
        fun=fun,
        hess=lambda t: np.array([[2.0 / t[0] ** 2]]),
        A=np.zeros((0, 1)),
        b=np.zeros(0),
        C=np.zeros((0, 1)),
        d=np.zeros(0),
    )
    result = active_set_polish(problem, np.array([5.0]))
    assert result.converged
    # The loop stops once the next Newton step is negligible (≤ 1e-10
    # relative) without taking it; quadratic convergence leaves ~1e-14.
    assert_allclose(result.theta, [2.0], rtol=1e-12)


def test_inconsistent_working_set_returns_the_start_unconverged() -> None:
    """x₀ ≥ 0 and x₀ ≥ 5e-7 are both within the activity threshold at θ₀.

    As equalities they contradict each other, so restoration cannot reach
    the working rows and the start is returned unchanged (README finding 7).
    """
    A = np.array([[1.0, 0.0], [1.0, 0.0]])
    b = np.array([0.0, 5e-7])
    theta0 = np.array([4e-7, 0.0])
    result = active_set_polish(_problem(np.array([-1.0, 0.0]), A, b), theta0)
    assert not result.converged
    assert "inconsistent" in result.reason
    assert_array_equal(result.theta, theta0)


# ---------------------------------------------------------------------------
# Numerical stability: translation and scale of the objective
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shift", [-1e8, -1.0, 1e3, 1e8])
def test_objective_translation_does_not_change_the_point(shift: float) -> None:
    A, b = np.array([[1.0, 1.0]]), np.array([1.0])
    theta0 = np.array([0.5 + 1e-7, 0.5 - 3e-7])
    base = active_set_polish(_problem(np.zeros(2), A, b), theta0)
    moved = active_set_polish(_problem(np.zeros(2), A, b, shift=shift), theta0)
    assert moved.converged
    assert_allclose(moved.theta, base.theta, rtol=0, atol=1e-15)


@pytest.mark.parametrize("scale", [1e-8, 1e-3, 1e4, 1e8])
def test_objective_scale_does_not_change_the_point(scale: float) -> None:
    t = np.linspace(0.0, np.pi / 2, 50)
    A = np.column_stack([np.cos(t), np.sin(t), np.zeros(50)])
    theta_star = np.array([0.0, 0.0, 0.7])
    c = theta_star - (A[0] + A[-1])
    theta0 = theta_star + np.array([2e-8, -1e-8, 3e-6])
    result = active_set_polish(_problem(c, A, A @ theta_star, scale=scale), theta0)
    assert result.converged
    assert_allclose(result.theta, theta_star, rtol=0, atol=1e-14)


def test_ill_conditioned_flat_direction_is_resolved() -> None:
    """Curvature 1e-8 along one axis: a gradient test would stop ~1e-2 short."""
    c = np.array([1.0, -2.0])
    weights = np.array([1.0, 1e-8])

    def fun(theta: Vec) -> tuple[float, Vec]:
        r = theta - c
        return float(0.5 * weights @ r**2), weights * r

    problem = PolishProblem(
        fun=fun,
        hess=lambda t: np.diag(weights),
        A=np.zeros((0, 2)),
        b=np.zeros(0),
        C=np.zeros((0, 2)),
        d=np.zeros(0),
    )
    result = active_set_polish(problem, c + np.array([1e-6, 1e-2]))
    assert result.converged
    assert_allclose(result.theta, c, rtol=1e-12)


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


def test_misshaped_start_raises() -> None:
    with pytest.raises(ValueError, match="theta0"):
        active_set_polish(_problem(np.zeros(2)), np.zeros(3))


def test_nonfinite_start_raises() -> None:
    with pytest.raises(ValueError, match="finite"):
        active_set_polish(_problem(np.zeros(2)), np.array([0.0, np.nan]))


def test_misshaped_rows_raise() -> None:
    fun, hess = _quadratic(np.zeros(2))
    problem = PolishProblem(
        fun=fun,
        hess=hess,
        A=np.zeros((1, 3)),
        b=np.zeros(1),
        C=np.zeros((0, 2)),
        d=np.zeros(0),
    )
    with pytest.raises(ValueError, match="A"):
        active_set_polish(problem, np.zeros(2))


# ---------------------------------------------------------------------------
# Kink rows (ADR 0008, amendment of 2026-12-08)
# ---------------------------------------------------------------------------


class _LinearKink:
    """Kink candidates h(θ) = Jθ − a with weights w; h is linear in θ."""

    curved = False

    def __init__(self, J: Vec, a: Vec, w: Vec) -> None:
        self.J, self.a, self.weights = J, a, w

    def __call__(self, theta: Vec) -> tuple[Vec, Vec]:
        return self.J @ theta - self.a, self.J

    def hessian(self, theta: Vec, v: Vec) -> Vec:
        return np.zeros((theta.size, theta.size))


class _ScaledKink:
    """One scaled kink candidate h(θ) = θ₀·exp(θ₁/2) with weight w."""

    curved = True

    def __init__(self, w: float) -> None:
        self.weights = np.array([w])

    def __call__(self, theta: Vec) -> tuple[Vec, Vec]:
        e = np.exp(0.5 * theta[1])
        return np.array([theta[0] * e]), np.array([[e, 0.5 * theta[0] * e]])

    def hessian(self, theta: Vec, v: Vec) -> Vec:
        e = np.exp(0.5 * theta[1])
        return float(v[0]) * np.array([[0.0, 0.5 * e], [0.5 * e, 0.25 * theta[0] * e]])


def _kink_problem(
    c: Vec,
    kink: _LinearKink | _ScaledKink,
    A: Vec | None = None,
    b: Vec | None = None,
) -> PolishProblem:
    """Smooth part F_s(θ) = ½‖θ − c‖², so F = F_s + Σ w_i |h_i(θ)|."""
    base = _problem(c, A=A, b=b)
    return PolishProblem(
        fun=base.fun, hess=base.hess, A=base.A, b=base.b, C=base.C, d=base.d, kink=kink
    )


def _full_f(problem: PolishProblem, theta: Vec) -> float:
    assert problem.kink is not None
    h, _ = problem.kink(theta)
    return problem.fun(theta)[0] + float(problem.kink.weights @ np.abs(h))


def test_point_short_of_the_vertex_moves_onto_it() -> None:
    # Two kink rows through the origin; ∇F_s(0) = −c lies inside the box hull,
    # so the minimiser of F is the vertex θ = 0 with both rows on the kink.
    c = np.array([0.1, 0.05])
    kink = _LinearKink(np.array([[1.0, 1.0], [1.0, -1.0]]), np.zeros(2), np.ones(2))
    problem = _kink_problem(c, kink)
    theta0 = np.array([2e-5, 1e-5])  # h = (3e-5, 1e-5): both outside the band
    res = active_set_polish(problem, theta0)
    assert res.converged
    assert sorted(res.kink_working.tolist()) == [0, 1]
    assert_allclose(res.theta, np.zeros(2), atol=1e-15)
    assert res.n_added == 2
    # ∇F_s(0) = −c = λ₁(1, 1) + λ₂(1, −1), inside |λ| ≤ 1.
    lam = dict(zip(res.kink_working.tolist(), res.multipliers_kink, strict=True))
    assert_allclose([lam[0], lam[1]], [-0.075, -0.025], atol=1e-14)
    assert _full_f(problem, res.theta) < _full_f(problem, theta0)


@pytest.mark.parametrize(("c", "expected"), [(2.0, 1.0), (-2.0, -1.0)])
def test_kink_row_whose_multiplier_leaves_its_box_is_released(
    c: float, expected: float
) -> None:
    # F = ½(θ − c)² + |θ| starts in the band; |c| > 1 puts the minimiser at the
    # soft threshold c − sign(c), off the kink, on the side the release picks.
    problem = _kink_problem(
        np.array([c]), _LinearKink(np.eye(1), np.zeros(1), np.ones(1))
    )
    res = active_set_polish(problem, np.array([1e-7]))
    assert res.converged
    assert res.n_released == 1
    assert res.kink_working.size == 0
    assert_allclose(res.theta, [expected], rtol=1e-14)


def test_kink_row_whose_multiplier_stays_in_its_box_holds_the_vertex() -> None:
    problem = _kink_problem(
        np.array([0.5]), _LinearKink(np.eye(1), np.zeros(1), np.ones(1))
    )
    res = active_set_polish(problem, np.array([1e-7]))
    assert res.converged
    assert res.kink_working.tolist() == [0]
    assert res.theta[0] == 0.0
    assert_allclose(res.multipliers_kink, [-0.5], atol=1e-15)


def test_kink_row_box_scales_with_its_weight() -> None:
    # Weight 0.25 < |c| = 0.5: the row leaves the kink, θ = c − w.
    problem = _kink_problem(
        np.array([0.5]), _LinearKink(np.eye(1), np.zeros(1), np.array([0.25]))
    )
    res = active_set_polish(problem, np.array([0.0]))
    assert res.converged
    assert_allclose(res.theta, [0.25], rtol=1e-14)


def test_scaled_kink_row_on_the_vertex() -> None:
    # h = θ₀·exp(θ₁/2) = 0 at θ₀ = 0, where θ₁ = c₁ and ∇F_s = (−c₀, 0) =
    # λ·(e^{θ₁/2}, 0): λ = −c₀ e^{−c₁/2}, inside the box w = 1.
    c = np.array([0.2, 0.4])
    problem = _kink_problem(c, _ScaledKink(1.0))
    res = active_set_polish(problem, np.array([3e-5, 0.0]))
    assert res.converged
    assert res.kink_working.tolist() == [0]
    assert_allclose(res.theta, [0.0, 0.4], atol=1e-14)
    assert_allclose(res.multipliers_kink, [-0.2 * np.exp(-0.2)], rtol=1e-12)


def test_scaled_kink_row_off_the_vertex_uses_its_curvature() -> None:
    # θ₀ > 0: F = ½‖θ − c‖² + θ₀ e^{θ₁/2}, whose stationary point solves
    # θ₀ − c₀ + e^{θ₁/2} = 0 and θ₁ − c₁ + ½θ₀ e^{θ₁/2} = 0.
    c = np.array([3.0, 0.4])
    problem = _kink_problem(c, _ScaledKink(1.0))
    res = active_set_polish(problem, np.array([1.0, 0.0]))
    assert res.converged
    assert res.kink_working.size == 0
    t0, t1 = res.theta
    e = np.exp(0.5 * t1)
    assert_allclose([t0 - c[0] + e, t1 - c[1] + 0.5 * t0 * e], [0.0, 0.0], atol=1e-13)
    # Newton with the curvature term converges quadratically.
    assert res.n_iter <= 6


def test_kink_row_with_an_inequality_row() -> None:
    # θ₁ ≥ θ₀ + 0.1 is active at the solution and the kink row h = θ₀ holds:
    # minimise ½‖θ − c‖² + |θ₀| with c = (0.05, 0).
    c = np.array([0.05, 0.0])
    problem = _kink_problem(
        c,
        _LinearKink(np.array([[1.0, 0.0]]), np.zeros(1), np.ones(1)),
        A=np.array([[-1.0, 1.0]]),
        b=np.array([0.1]),
    )
    res = active_set_polish(problem, np.array([0.3, 0.5]))
    assert res.converged
    assert res.working.tolist() == [0]
    assert res.kink_working.tolist() == [0]
    assert_allclose(res.theta, [0.0, 0.1], atol=1e-15)
    assert res.multipliers_ineq[0] >= 0.0
    assert abs(res.multipliers_kink[0]) <= 1.0


def test_without_a_kink_block_the_kink_fields_are_empty() -> None:
    res = active_set_polish(_problem(np.array([1.0, 2.0])), np.zeros(2))
    assert res.kink_working.size == 0
    assert res.multipliers_kink.size == 0


def test_kink_candidate_on_the_far_side_stays_off_the_kink() -> None:
    # A candidate far from 0 that the Newton step never crosses keeps its side.
    c = np.array([5.0])
    problem = _kink_problem(c, _LinearKink(np.eye(1), np.zeros(1), np.ones(1)))
    res = active_set_polish(problem, np.array([3.0]))
    assert res.converged
    assert res.n_added == 0
    assert_allclose(res.theta, [4.0], rtol=1e-15)


@pytest.mark.parametrize("w", [0.0, -1.0, np.nan])
def test_nonpositive_or_nonfinite_kink_weights_raise(w: float) -> None:
    problem = _kink_problem(
        np.zeros(1), _LinearKink(np.eye(1), np.zeros(1), np.array([w]))
    )
    with pytest.raises(ValueError, match="kink.weights"):
        active_set_polish(problem, np.zeros(1))
