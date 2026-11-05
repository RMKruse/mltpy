"""Calibrate first-order gates against analytic audit adversaries and the oracle."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import _likelihood_oracle as O
import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose

from mltpy._auglag import auglag_minimize
from mltpy.basis import BernsteinBasis
from mltpy.likelihood import negative_log_likelihood


def quadratic(weight: float = 1.0, constant: float = 0.0) -> S.Problem:
    """min W * (0.5 * ||theta - (0, 2)||² + c), theta[0] >= 1."""

    def objective(t: S.Arr) -> tuple[float, S.Arr]:
        delta = t - [0.0, 2.0]
        return weight * (0.5 * float(delta @ delta) + constant), weight * delta

    # Written separately so a broken library callback cannot change the oracle.
    def oracle(t: S.Arr) -> tuple[float, S.Arr]:
        return weight * (
            0.5 * float(t[0] ** 2 + (t[1] - 2) ** 2) + constant
        ), weight * np.array([t[0], t[1] - 2])

    return S.Problem(
        weight,
        objective,
        oracle,
        np.array([[1.0, 0.0]]),
        np.ones(1),
        np.zeros((0, 2)),
        np.zeros(0),
        np.zeros(2),
    )


def test_audit_false_kkt_success() -> None:
    prob = quadratic(weight=1e-8)
    result = auglag_minimize(
        prob.f_lib, np.zeros(2), A_ineq=prob.A, b_ineq=prob.b, C_eq=None, d_eq=None
    )
    assert result.converged
    assert "KKT" in result.message
    assert_allclose(result.theta, [1, 0], atol=1e-6, rtol=0)
    checked = S.check(prob, result.theta)
    assert checked["verdict"] == "rejected"
    assert checked["stationarity"] == pytest.approx(2, abs=1e-6)
    assert S.check(prob, np.array([1.0, 2.0]))["verdict"] == "accepted"


@pytest.mark.parametrize("weight", [1e-8, 1.0, 1e8])
@pytest.mark.parametrize("constant", [-1e8, 0.0, 1e8])
@pytest.mark.parametrize(
    "point,verdict,residual",
    [([1.0, 2.0], "accepted", 0.0), ([1.0, 0.0], "rejected", 2.0)],
)
def test_weight_and_translation_invariance(
    weight: float, constant: float, point: list[float], verdict: str, residual: float
) -> None:
    result = S.check(quadratic(weight, constant), np.array(point))
    assert result["verdict"] == verdict
    for row in result["per_threshold"].values():
        assert row["stationarity"] == pytest.approx(residual, abs=1e-14)
        assert row["dual_viol"] == 0
        assert row["complementarity_sum"] == 0
        assert_allclose(row["mu_ineq"], [1], atol=1e-14, rtol=0)


def test_activity_sensitive_is_inconclusive() -> None:
    prob = quadratic()
    result = S.check(prob, np.array([1 + 5e-8, 2.0]))
    assert result["verdict"] == "inconclusive"
    assert [r["pass"] for r in result["per_threshold"].values()] == [False, True, True]


def test_rank_deficient_is_inconclusive() -> None:
    prob = quadratic()
    prob = replace(prob, A=np.vstack([prob.A, 2 * prob.A]), b=np.array([1.0, 2.0]))
    result = S.check(prob, np.array([1.0, 2.0]))
    assert result["verdict"] == "inconclusive"
    assert all(r["pass"] and not r["regular"] for r in result["per_threshold"].values())


def test_rank_tolerance_sensitivity_is_inconclusive() -> None:
    prob = quadratic()
    prob = replace(prob, A=np.array([[1.0, 0.0], [1.0, 1e-13]]), b=np.ones(2))
    result = S.check(prob, np.array([1.0, 0.0]))
    assert result["verdict"] == "inconclusive"
    assert any(
        r["rank_x10"][0] != r["rank_x10"][1] for r in result["per_threshold"].values()
    )


@pytest.mark.parametrize(
    "violation,verdict", [(0.999e-8, "accepted"), (1.001e-8, "rejected")]
)
@pytest.mark.parametrize("equality", [False, True])
def test_primal_gate(violation: float, verdict: str, equality: bool) -> None:
    def zero(t: S.Arr) -> tuple[float, S.Arr]:
        return 0.0, np.zeros_like(t)

    rows, rhs, empty, empty_rhs = (
        np.ones((1, 1)),
        np.zeros(1),
        np.zeros((0, 1)),
        np.zeros(0),
    )
    prob = S.Problem(
        1.0,
        zero,
        zero,
        empty if equality else rows,
        empty_rhs if equality else rhs,
        rows if equality else empty,
        rhs if equality else empty_rhs,
        np.zeros(1),
    )
    result = S.check(prob, np.array([-violation]))
    assert result["verdict"] == verdict
    assert result["primal_viol"] == violation


def test_equality_pins_and_both_bound_signs() -> None:
    def linear(t: S.Arr) -> tuple[float, S.Arr]:
        g = np.array([-2.0, 3.0, -4.0])
        return float(g @ t), g

    prob = S.Problem(
        1.0,
        linear,
        linear,
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
        np.array([0.0, -1.0]),
        np.array([[1.0, 0.0, 0.0]]),
        np.ones(1),
        np.zeros(3),
    )
    result = S.check(prob, np.array([1.0, 0.0, 1.0]))
    assert result["verdict"] == "accepted"
    for row in result["per_threshold"].values():
        assert_allclose(row["lambda_eq"], [-2], atol=1e-14)
        assert_allclose(row["mu_ineq"], [3, 4], atol=1e-14)


def test_complementarity_uses_sum_not_maximum() -> None:
    def linear(t: S.Arr) -> tuple[float, S.Arr]:
        return 100 * float(t.sum()), np.full(2, 100.0)

    prob = S.Problem(
        1.0,
        linear,
        linear,
        np.eye(2),
        np.zeros(2),
        np.zeros((0, 2)),
        np.zeros(0),
        np.zeros(2),
    )
    result = S.check(prob, np.full(2, 8e-9))
    assert result["verdict"] == "rejected"
    for row in result["per_threshold"].values():
        assert row["stationarity"] == 0
        assert row["complementarity_max"] < 1e-6
        assert row["complementarity_sum"] == pytest.approx(1.6e-6)


def test_negative_inequality_multiplier_cannot_certify() -> None:
    def linear(t: S.Arr) -> tuple[float, S.Arr]:
        return -float(t[0]), np.array([-1.0])

    prob = S.Problem(
        1.0,
        linear,
        linear,
        np.ones((1, 1)),
        np.zeros(1),
        np.zeros((0, 1)),
        np.zeros(0),
        np.zeros(1),
    )
    result = S.check(prob, np.zeros(1))
    assert result["verdict"] == "rejected"
    assert result["stationarity"] == 1
    assert all(r["dual_viol"] == 0 for r in result["per_threshold"].values())


def test_fixed_linear_scales_and_raw_residuals() -> None:
    prob = quadratic()
    scaled = replace(prob, A=100 * prob.A, b=100 * prob.b)
    point = np.array([1 - 2e-8, 2.0])
    original, result = S.check(prob, point), S.check(scaled, point)
    assert result["verdict"] == original["verdict"] == "rejected"
    assert_allclose(
        result["normalized_slack"], original["normalized_slack"], atol=1e-16
    )
    assert_allclose(result["raw_slack"], 100 * original["raw_slack"], atol=1e-14)


def test_nonlinear_scale_uses_common_anchor() -> None:
    def linear(t: S.Arr) -> tuple[float, S.Arr]:
        return float(t[0]), np.ones(1)

    def nonlinear(t: S.Arr) -> tuple[S.Arr, S.Arr]:
        return t**2 - 1, (2 * t).reshape(1, 1)

    prob = S.Problem(
        1.0,
        linear,
        linear,
        np.zeros((0, 1)),
        np.zeros(0),
        np.zeros((0, 1)),
        np.zeros(0),
        np.array([2.0]),
        nl=nonlinear,
    )
    result = S.check(prob, np.ones(1))
    assert_allclose(prob.s_nl, [4])
    assert result["verdict"] == "accepted"
    assert_allclose(result["per_threshold"]["1e-07"]["mu_ineq"], [2])


@pytest.mark.parametrize(
    "fault", ["gradient", "value", "nonfinite", "exception", "oracle", "kink"]
)
def test_unreliable_evaluations_never_accept(fault: str) -> None:
    prob = quadratic()

    def faulty(t: S.Arr) -> tuple[float, S.Arr]:
        value, grad = prob.f_lib(t)
        if fault == "exception" or fault == "oracle":
            raise RuntimeError("synthetic evaluation failure")
        if fault == "gradient":
            grad[1] += 1e-3
        if fault == "value":
            value += 1e-5
        if fault == "nonfinite":
            value = np.inf
        return value, grad

    altered = (
        replace(prob, f_ind=faulty)
        if fault == "oracle"
        else replace(prob, f_lib=faulty, nonsmooth=fault == "kink")
    )
    result = S.check(altered, np.array([1.0, 2.0]))
    assert result["verdict"] == (
        "inconclusive" if fault in ("gradient", "oracle", "kink") else "rejected"
    )
    assert "per_threshold" not in result


def test_independent_likelihood_oracle_drives_gradient_gate() -> None:
    y = np.array([0.2, 0.4, 0.7, 0.9])
    d = O.Design("normal", 1, (0.0, 1.0), y, y, y)
    basis = BernsteinBasis(order=1, support=d.support)

    def reference(t: S.Arr) -> tuple[float, S.Arr]:
        def objective(s: O.CArr) -> O.Scalar:
            return cast(O.Scalar, -np.sum(O.row_loglik(d, s)))

        grad = O.grad_complex_step(objective, t)
        assert_allclose(
            grad / d.W, O.grad_richardson(objective, t) / d.W, rtol=1e-7, atol=1e-8
        )
        return float(np.real(objective(t))), grad

    def library(t: S.Arr) -> tuple[float, S.Arr]:
        value, grad = cast(
            tuple[float, S.Arr], negative_log_likelihood(t, basis, y, gradient=True)
        )
        return float(value), grad

    prob = S.Problem(
        d.W,
        library,
        reference,
        np.array([[-1.0, 1.0]]),
        np.zeros(1),
        np.zeros((0, 2)),
        np.zeros(0),
        np.array([-1.0, 1.0]),
    )
    result = S.check(prob, prob.anchor)
    assert result["verdict"] == "rejected"  # Correct gradient, nonstationary point.
    assert result["grad_err_max"] < 1e-8
    assert "per_threshold" in result


@pytest.mark.parametrize("weight", [0.0, -1.0, np.inf, np.nan])
def test_invalid_weight_sum(weight: float) -> None:
    with pytest.raises(ValueError, match="W must be finite and positive"):
        quadratic(weight)


def test_failed_bvls_is_inconclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    def failed(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic BVLS failure")

    monkeypatch.setattr(S, "lsq_linear", failed)
    assert S.check(quadratic(), np.array([1.0, 2.0]))["verdict"] == "inconclusive"


@pytest.mark.parametrize(
    "slope,verdict", [(0.0, "accepted"), (0.999e-6, "accepted"), (1.001e-6, "rejected")]
)
def test_unconstrained_stationarity_gate(slope: float, verdict: str) -> None:
    def linear(t: S.Arr) -> tuple[float, S.Arr]:
        return slope * float(t[0]), np.array([slope])

    prob = S.Problem(
        1.0,
        linear,
        linear,
        np.zeros((0, 1)),
        np.zeros(0),
        np.zeros((0, 1)),
        np.zeros(0),
        np.zeros(1),
    )
    result = S.check(prob, np.zeros(1))
    assert result["verdict"] == verdict
    assert result["stationarity"] == slope
    assert all(
        r["n_active"] == 0 and r["regular"] for r in result["per_threshold"].values()
    )


def test_failed_constraint_qualification_is_inconclusive() -> None:
    # min x subject to x^3 - y >= 0, y >= 0: (0, 0) is optimal without KKT multipliers.
    def linear(t: S.Arr) -> tuple[float, S.Arr]:
        return float(t[0]), np.array([1.0, 0.0])

    def nonlinear(t: S.Arr) -> tuple[S.Arr, S.Arr]:
        return np.array([t[0] ** 3 - t[1]]), np.array([[3 * t[0] ** 2, -1.0]])

    prob = S.Problem(
        1.0,
        linear,
        linear,
        np.array([[0.0, 1.0]]),
        np.zeros(1),
        np.zeros((0, 2)),
        np.zeros(0),
        np.array([1.0, 0.5]),
        nl=nonlinear,
    )
    result = S.check(prob, np.zeros(2))
    assert result["verdict"] == "inconclusive"
    assert result["stationarity"] == 1
