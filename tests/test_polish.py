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
