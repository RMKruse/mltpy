"""Calibrate first-order gates against analytic audit adversaries and the oracle.

Each fixture also states its problem definition, so every strict verdict is
paired with the convex KKT certificate's (ADR 0009).
"""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import _likelihood_oracle as O
import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import brentq

from mltpy._auglag import auglag_minimize
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import negative_log_likelihood
from mltpy.variables import CensoredData, CensoringType

ROOT = Path(__file__).resolve().parents[1]
# The certificate's verdict wherever the strict checker decides on residuals.
CONVEX = {"accepted": "certified", "rejected": "not certified"}
ALL_PASS = {"1e-08": True, "1e-07": True, "1e-06": True}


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
        definition=S.Quadratic(np.eye(2)),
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
    assert S.certify_convex(prob, result.theta)["verdict"] == "not certified"
    assert S.certify_convex(prob, np.array([1.0, 2.0]))["verdict"] == "certified"


@pytest.mark.parametrize("weight", [1e-8, 1.0, 1e8])
@pytest.mark.parametrize("constant", [-1e8, 0.0, 1e8])
@pytest.mark.parametrize(
    "point,verdict,residual",
    [([1.0, 2.0], "accepted", 0.0), ([1.0, 0.0], "rejected", 2.0)],
)
def test_weight_and_translation_invariance(
    weight: float, constant: float, point: list[float], verdict: str, residual: float
) -> None:
    prob = quadratic(weight, constant)
    result = S.check(prob, np.array(point))
    assert result["verdict"] == verdict
    for row in result["per_threshold"].values():
        assert row["stationarity"] == pytest.approx(residual, abs=1e-14)
        assert row["dual_viol"] == 0
        assert row["complementarity_sum"] == 0
        assert_allclose(row["mu_ineq"], [1], atol=1e-14, rtol=0)
    assert S.certify_convex(prob, np.array(point))["verdict"] == CONVEX[verdict]


def test_activity_sensitive_is_inconclusive() -> None:
    prob = quadratic()
    result = S.check(prob, np.array([1 + 5e-8, 2.0]))
    assert result["verdict"] == "inconclusive"
    assert [r["pass"] for r in result["per_threshold"].values()] == [False, True, True]
    # A failure at any activity threshold withholds the certificate too.
    convex = S.certify_convex(prob, np.array([1 + 5e-8, 2.0]))
    assert convex["verdict"] == "not certified"
    assert convex["residual_pass"] == {"1e-08": False, "1e-07": True, "1e-06": True}
    assert convex["reasons"] == ["first-order gates fail at tau = 1e-08"]


def test_rank_deficient_is_inconclusive() -> None:
    prob = quadratic()
    prob = replace(prob, A=np.vstack([prob.A, 2 * prob.A]), b=np.array([1.0, 2.0]))
    result = S.check(prob, np.array([1.0, 2.0]))
    assert result["verdict"] == "inconclusive"
    assert all(r["pass"] and not r["regular"] for r in result["per_threshold"].values())
    # Convexity, not rank, justifies the certificate (ADR 0009).
    assert S.certify_convex(prob, np.array([1.0, 2.0]))["verdict"] == "certified"


def test_rank_tolerance_sensitivity_is_inconclusive() -> None:
    prob = quadratic()
    prob = replace(prob, A=np.array([[1.0, 0.0], [1.0, 1e-13]]), b=np.ones(2))
    result = S.check(prob, np.array([1.0, 0.0]))
    assert result["verdict"] == "inconclusive"
    assert any(
        r["rank_x10"][0] != r["rank_x10"][1] for r in result["per_threshold"].values()
    )
    assert S.certify_convex(prob, np.array([1.0, 0.0]))["verdict"] == "not certified"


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
        definition=S.Quadratic(np.zeros((1, 1))),
    )
    result = S.check(prob, np.array([-violation]))
    assert result["verdict"] == verdict
    assert result["primal_viol"] == violation
    assert S.certify_convex(prob, np.array([-violation]))["verdict"] == CONVEX[verdict]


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
        definition=S.Quadratic(np.zeros((3, 3))),
    )
    result = S.check(prob, np.array([1.0, 0.0, 1.0]))
    assert result["verdict"] == "accepted"
    for row in result["per_threshold"].values():
        assert_allclose(row["lambda_eq"], [-2], atol=1e-14)
        assert_allclose(row["mu_ineq"], [3, 4], atol=1e-14)
    assert S.certify_convex(prob, np.array([1.0, 0.0, 1.0]))["verdict"] == "certified"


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
        definition=S.Quadratic(np.zeros((2, 2))),
    )
    result = S.check(prob, np.full(2, 8e-9))
    assert result["verdict"] == "rejected"
    for row in result["per_threshold"].values():
        assert row["stationarity"] == 0
        assert row["complementarity_max"] < 1e-6
        assert row["complementarity_sum"] == pytest.approx(1.6e-6)
    assert S.certify_convex(prob, np.full(2, 8e-9))["verdict"] == "not certified"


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
        definition=S.Quadratic(np.zeros((1, 1))),
    )
    result = S.check(prob, np.zeros(1))
    assert result["verdict"] == "rejected"
    assert result["stationarity"] == 1
    assert all(r["dual_viol"] == 0 for r in result["per_threshold"].values())
    assert S.certify_convex(prob, np.zeros(1))["verdict"] == "not certified"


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
    for p in (prob, scaled):
        assert S.certify_convex(p, point)["verdict"] == "not certified"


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
        definition=S.Quadratic(np.zeros((1, 1))),
    )
    result = S.check(prob, np.ones(1))
    assert_allclose(prob.s_nl, [4])
    assert result["verdict"] == "accepted"
    assert_allclose(result["per_threshold"]["1e-07"]["mu_ineq"], [2])
    # Strict acceptance on a full-rank fit stands; the certificate needs affine rows.
    out = S.accept(prob, np.ones(1))
    assert out["accepted"]
    assert out["convex"] == {
        "verdict": "out of class",
        "reasons": ["nonlinear constraint rows"],
    }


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
    out = S.accept(altered, np.array([1.0, 2.0]))
    assert not out["accepted"]
    if fault == "kink":
        assert out["convex"]["verdict"] == "out of class"
        assert out["convex"]["reasons"] == ["objective declared nonsmooth"]
    else:
        assert out["convex"]["verdict"] == "not certified"
        assert out["convex"]["reasons"] == result["reasons"]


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
        definition=d,
    )
    result = S.check(prob, prob.anchor)
    assert result["verdict"] == "rejected"  # Correct gradient, nonstationary point.
    assert result["grad_err_max"] < 1e-8
    assert "per_threshold" in result
    assert S.certify_convex(prob, prob.anchor) == {
        "verdict": "out of class",
        "reasons": ["base distribution 'normal', not exponential"],
    }


@pytest.mark.parametrize("weight", [0.0, -1.0, np.inf, np.nan])
def test_invalid_weight_sum(weight: float) -> None:
    with pytest.raises(ValueError, match="W must be finite and positive"):
        quadratic(weight)


def test_failed_bvls_is_inconclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    def failed(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic BVLS failure")

    monkeypatch.setattr(S, "lsq_linear", failed)
    assert S.check(quadratic(), np.array([1.0, 2.0]))["verdict"] == "inconclusive"
    convex = S.certify_convex(quadratic(), np.array([1.0, 2.0]))
    assert convex["verdict"] == "not certified"
    assert "multiplier/rank check raised" in convex["reasons"][0]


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
        definition=S.Quadratic(np.zeros((1, 1))),
    )
    result = S.check(prob, np.zeros(1))
    assert result["verdict"] == verdict
    assert result["stationarity"] == slope
    assert all(
        r["n_active"] == 0 and r["regular"] for r in result["per_threshold"].values()
    )
    assert S.certify_convex(prob, np.zeros(1))["verdict"] == CONVEX[verdict]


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
        definition=S.Quadratic(np.zeros((2, 2))),
    )
    result = S.check(prob, np.zeros(2))
    assert result["verdict"] == "inconclusive"
    assert result["stationarity"] == 1
    assert S.certify_convex(prob, np.zeros(2))["verdict"] == "out of class"


# ---------------------------------------------------------------------------
# Convex KKT certificate (ADR 0009): analytic adversaries
# ---------------------------------------------------------------------------


def duplicate_rows() -> S.Problem:
    """Report adversary 1: min (x + 1)² + y² subject to x >= 0, stated twice."""

    def objective(t: S.Arr) -> tuple[float, S.Arr]:
        return float((t[0] + 1) ** 2 + t[1] ** 2), np.array([2 * (t[0] + 1), 2 * t[1]])

    return S.Problem(
        1.0,
        objective,
        objective,
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        np.zeros(2),
        np.zeros((0, 2)),
        np.zeros(0),
        np.zeros(2),
        definition=S.Quadratic(2 * np.eye(2)),
    )


def test_duplicate_active_rows_at_the_optimum_are_certified() -> None:
    out = S.accept(duplicate_rows(), np.zeros(2))
    assert out["strict"]["verdict"] == "inconclusive"
    assert out["strict"]["reasons"] == [
        "rank-deficient or rank-sensitive active Jacobian"
    ]
    for row in out["strict"]["per_threshold"].values():
        assert (row["n_active"], row["rank"]) == (2, 1)
        assert row["mu_ineq"].sum() == pytest.approx(2, abs=1e-12)
    assert out["convex"] == {
        "verdict": "certified",
        "reasons": [],
        "residual_pass": ALL_PASS,
    }
    assert out["accepted"]


def test_same_rank_defect_off_the_optimum_is_not_certified() -> None:
    prob = duplicate_rows()
    optimum = S.check(prob, np.zeros(2))
    out = S.accept(prob, np.array([0.0, 1.0]))
    assert out["strict"]["verdict"] == "inconclusive"
    for tau, row in out["strict"]["per_threshold"].items():
        assert row["rank"] == optimum["per_threshold"][tau]["rank"] == 1
        # Direction (0, -1) is feasible and descends; no multiplier cancels it.
        assert row["stationarity"] == pytest.approx(2, abs=1e-12)
    assert out["convex"]["verdict"] == "not certified"
    assert not out["accepted"]


def test_failed_cq_singleton_is_out_of_class() -> None:
    # Report adversary 3: min x subject to x² <= 0. The feasible set is {0}, so 0
    # is optimal, but the active gradient vanishes and no KKT multiplier exists.
    def linear(t: S.Arr) -> tuple[float, S.Arr]:
        return float(t[0]), np.ones(1)

    def nonlinear(t: S.Arr) -> tuple[S.Arr, S.Arr]:
        return -(t**2), (-2 * t).reshape(1, 1)

    prob = S.Problem(
        1.0,
        linear,
        linear,
        np.zeros((0, 1)),
        np.zeros(0),
        np.zeros((0, 1)),
        np.zeros(0),
        np.ones(1),
        nl=nonlinear,
        definition=S.Quadratic(np.zeros((1, 1))),
    )
    out = S.accept(prob, np.zeros(1))
    assert out["strict"]["verdict"] == "inconclusive"
    assert out["convex"] == {
        "verdict": "out of class",
        "reasons": ["nonlinear constraint rows"],
    }
    assert not out["accepted"]


@pytest.mark.parametrize(
    "definition,reason",
    [
        (None, "no problem definition"),
        (
            S.Quadratic(np.diag([1.0, -1.0])),
            "quadratic Hessian is not symmetric positive semidefinite",
        ),
    ],
)
def test_class_is_read_from_the_definition_whatever_the_residuals(
    definition: S.Quadratic | None, reason: str
) -> None:
    # The saddle 0.5 * (x² - y²) is stationary and unconstrained at the origin.
    def saddle(t: S.Arr) -> tuple[float, S.Arr]:
        return 0.5 * float(t[0] ** 2 - t[1] ** 2), np.array([t[0], -t[1]])

    empty = np.zeros((0, 2))
    prob = S.Problem(
        1.0, saddle, saddle, empty, np.zeros(0), empty, np.zeros(0), np.ones(2)
    )
    out = S.accept(replace(prob, definition=definition), np.zeros(2))
    assert out["strict"]["verdict"] == "accepted"
    assert out["convex"] == {"verdict": "out of class", "reasons": [reason]}
    assert out["accepted"]


@pytest.mark.parametrize(
    "definition",
    [
        S.Quadratic(np.eye(3)),
        S.Quadratic(np.ones(2)),
        O.Design("exponential", 2, (0.0, 1.0), np.ones(2), np.ones(2), np.ones(2)),
    ],
)
def test_definition_must_match_the_coefficients(definition: S.Definition) -> None:
    with pytest.raises(ValueError, match="definition"):
        replace(quadratic(), definition=definition)


# ---------------------------------------------------------------------------
# Convex KKT certificate: exponential likelihoods
# ---------------------------------------------------------------------------


def library_problem(
    d: O.Design,
    y: S.Arr | CensoredData,
    censoring: CensoringType,
    A: S.Arr,
    b: S.Arr,
) -> S.Problem:
    """The library and the independent oracle on one exponential shift design."""
    basis = BernsteinBasis(d.order, d.support)

    def library(t: S.Arr) -> tuple[float, S.Arr]:
        value, grad = cast(
            tuple[float, S.Arr],
            negative_log_likelihood(
                t,
                basis,
                y,
                X=d.X,
                censoring=censoring,
                gradient=True,
                base_distribution="exponential",
                weights=d.weights,
                offset=d.offset,
                scaling=d.Xs,
            ),
        )
        return float(value), grad

    def F(t: O.CArr) -> O.Scalar:
        return O.mean_nll(d, t)

    def independent(t: S.Arr) -> tuple[float, S.Arr]:
        return float(np.real(F(t))) * d.W, O.grad_complex_step(F, t) * d.W

    return S.Problem(
        d.W,
        library,
        independent,
        A,
        b,
        np.zeros((0, d.n_theta)),
        np.zeros(0),
        np.ones(d.n_theta),
        definition=d,
    )


SUPPORT_Y = np.array([0.1, 0.2, 0.3, 0.45, 0.55, 0.7, 0.8, 0.9])
SUPPORT_X = np.array([-1.0, -0.6, -0.2, 0.1, 0.3, 0.7, 1.2, 1.5])
OFFSET = 0.3


def offset_support() -> tuple[S.Problem, S.Arr]:
    """Unscaled exponential shift fit with more active support rows than coefficients.

    h(y|x) = θ0 (1 - y) + θ1 y + x β + o with a constant offset o and exact rows,
    subject to θ1 - θ0 >= 0 and the support rows h(0|x_i) = θ0 + x_i β + o >= 0.
    With δ = θ1 - θ0 the mean NLL is θ0 + δ ȳ + β x̄ + o - log δ. It is minimised
    by δ = 1/ȳ and, because min x < x̄ < max x, by β = 0 and θ0 = -o: for β ≠ 0
    the binding support row costs β (x̄ - min x) > 0 or |β| (max x - x̄) > 0.
    All eight support rows are then active, with rank 2 among 3 coefficients.
    """
    n = len(SUPPORT_Y)
    offset = np.full(n, OFFSET)
    d = O.Design(
        "exponential",
        1,
        (0.0, 1.0),
        SUPPORT_Y,
        SUPPORT_Y,
        SUPPORT_Y,
        X=SUPPORT_X[:, None],
        offset=offset,
    )
    A = np.vstack([[-1.0, 1.0, 0.0], np.c_[np.ones(n), np.zeros(n), SUPPORT_X]])
    prob = library_problem(d, SUPPORT_Y, CensoringType.NONE, A, np.r_[0.0, -offset])
    return prob, np.array([-OFFSET, -OFFSET + 1 / SUPPORT_Y.mean(), 0.0])


def test_offset_support_optimum_is_certified() -> None:
    prob, theta = offset_support()
    _, grad = prob.f_lib(theta)
    assert_allclose(grad / prob.W, [1.0, 0.0, SUPPORT_X.mean()], rtol=0, atol=1e-12)
    out = S.accept(prob, theta)
    assert out["strict"]["verdict"] == "inconclusive"
    assert out["strict"]["primal_viol"] == 0
    for row in out["strict"]["per_threshold"].values():
        assert (row["n_active"], row["rank"]) == (len(SUPPORT_Y), 2)
        assert row["pass"]
    assert out["convex"]["verdict"] == "certified"
    assert out["convex"]["min_observation_h"] == pytest.approx(
        SUPPORT_Y.min() / SUPPORT_Y.mean(), rel=1e-12
    )
    assert out["accepted"]


@pytest.mark.parametrize("move", ["slope", "shift"])
def test_offset_support_perturbed_feasible_point_is_not_certified(move: str) -> None:
    prob, theta = offset_support()
    if move == "slope":  # every support row stays active: the same rank defect
        theta = theta + [0.0, 1e-3, 0.0]
    else:  # beta moves; only the support row at min x stays active
        beta = 1e-3
        theta0 = -OFFSET - beta * SUPPORT_X.min()
        theta = np.array([theta0, theta0 + 1 / SUPPORT_Y.mean(), beta])
    out = S.accept(prob, theta)
    assert out["strict"]["primal_viol"] <= S.GATES["primal"]
    assert out["strict"]["verdict"] == (
        "inconclusive" if move == "slope" else "rejected"
    )
    assert out["convex"]["verdict"] == "not certified"
    assert out["convex"]["residual_pass"] == dict.fromkeys(ALL_PASS, False)
    assert not out["accepted"]


def unconditional_rows(n_theta: int) -> tuple[S.Arr, S.Arr]:
    """Monotonicity θ1 - θ0 >= 0 and the zero-offset support floor θ0 >= 0."""
    A = np.zeros((2, n_theta))
    A[0, :2], A[1, 0] = [-1.0, 1.0], 1.0
    return A, np.zeros(2)


def out_of_class_design(kind: str) -> tuple[S.Problem, S.Arr, str]:
    """A closed-form stationary point of a design outside the convex class."""
    if kind == "scaled":
        # x_s is orthogonal to 1 and y, so γ = 0 solves the γ score equation.
        y = np.array([0.2, 0.4, 0.6, 0.8])
        d = O.Design(
            "exponential", 1, (0.0, 1.0), y, y, y, Xs=np.array([[1.0, -1, -1, 1]]).T
        )
        prob = library_problem(d, y, CensoringType.NONE, *unconditional_rows(3))
        return prob, np.array([0.0, 1 / y.mean(), 0.0]), "scaled"
    if kind == "interval":
        lo = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.6])
        hi = lo + np.array([0.1, 0.2, 0.1, 0.3, 0.2, 0.3])
        d = O.Design("exponential", 1, (0.0, 1.0), np.full(6, np.nan), lo, hi)
        data = CensoredData.interval_censored(lo, hi)
        prob = library_problem(d, data, CensoringType.INTERVAL, *unconditional_rows(2))

        # h = θ0 + δ y: θ0 = 0 at its floor, δ solves the mean δ-score equation.
        def score(delta: float) -> float:
            w = hi - lo
            return float(
                np.mean((hi * np.exp(-delta * w) - lo) / -np.expm1(-delta * w))
            )

        delta = brentq(score, 1e-3, 1e3, xtol=1e-15, rtol=4 * np.finfo(float).eps)
        reason = "6 positive-weight rows are neither exact nor right-censored"
        return prob, np.array([0.0, delta]), reason
    # Left truncation at t: the NLL is mean(δ (y - t)) - log δ, free of θ0.
    y = np.array([0.2, 0.35, 0.5, 0.7, 0.9])
    tl = np.full(len(y), 0.05)
    d = O.Design("exponential", 1, (0.0, 1.0), y, y, y, tl=tl)
    data = CensoredData(exact=y, lower=y, upper=y, trunc_lower=tl)
    prob = library_problem(d, data, CensoringType.NONE, *unconditional_rows(2))
    theta = np.array([0.5, 0.5 + 1 / np.mean(y - tl)])
    return prob, theta, "5 positive-weight rows are truncated"


@pytest.mark.parametrize("kind", ["scaled", "interval", "truncated"])
def test_out_of_class_designs_whatever_the_residuals(kind: str) -> None:
    prob, theta, reason = out_of_class_design(kind)
    out = S.accept(prob, theta)
    assert out["strict"]["verdict"] == "accepted", out["strict"]
    assert out["convex"] == {"verdict": "out of class", "reasons": [reason]}
    assert out["accepted"]  # strict acceptance stands on its own


@pytest.mark.parametrize(
    "y0,kind,verdict",
    [
        (0.0, "exact", "out of class"),
        (2e-9, "exact", "out of class"),  # h within 1e-8 of the kink
        (1e-6, "exact", "certified"),
        (0.0, "right", "out of class"),
    ],
)
def test_observation_on_the_kink_is_out_of_class(
    y0: float, kind: str, verdict: str
) -> None:
    y = np.array([y0, 0.3, 0.5, 0.7, 0.9])
    exact = y.copy()
    upper = y.copy()
    if kind == "right":
        exact[0], upper[0] = np.nan, np.inf
    d = O.Design("exponential", 1, (0.0, 1.0), exact, y, upper)
    data = CensoredData(exact=exact, lower=y, upper=upper)
    censoring = CensoringType.RIGHT if kind == "right" else CensoringType.NONE
    prob = library_problem(d, data, censoring, *unconditional_rows(2))
    # Exact rows: θ0 = 0 on its floor, θ1 = 1/ȳ; every residual passes there.
    theta = np.array([0.0, 1 / y.mean()])
    out = S.accept(prob, theta)
    if kind == "exact":
        assert out["strict"]["verdict"] == "accepted", out["strict"]
        assert out["convex"]["min_observation_h"] == pytest.approx(
            y0 / y.mean(), abs=1e-15
        )
    assert out["convex"]["verdict"] == verdict
    if verdict == "out of class":
        assert out["convex"]["reasons"] == [
            "1 positive-weight observations have h <= 1e-08: on the h = 0 kink "
            "or outside the support"
        ]


@pytest.mark.parametrize("weights", ["zero", "negative"])
def test_weights_enter_the_class(weights: str) -> None:
    y = np.array([0.0, 0.3, 0.5, 0.7, 0.9])
    w = np.array([0.0 if weights == "zero" else -1.0, 1.0, 1.0, 1.0, 1.0])
    d = O.Design("exponential", 1, (0.0, 1.0), y, y, y, weights=w)
    prob = library_problem(d, y, CensoringType.NONE, *unconditional_rows(2))
    theta = np.array([0.0, 1 / y[1:].mean()])
    out = S.certify_convex(prob, theta)
    if weights == "zero":
        # The zero-weight row on the kink contributes nothing to the objective.
        assert out["verdict"] == "certified"
        assert out["min_observation_h"] == pytest.approx(0.3 / y[1:].mean())
    else:
        assert out == {
            "verdict": "out of class",
            "reasons": ["weights are not finite and nonnegative"],
        }


# ---------------------------------------------------------------------------
# Convex KKT certificate: frozen research points
# ---------------------------------------------------------------------------

FROZEN = json.loads(
    (ROOT / "research/rank-aware-certificate/results.json").read_text()
)["records"]
CORPUS = [r for r in FROZEN if r["job"][0].startswith("joint_")]


@cache
def frozen_problem(name: str) -> S.Problem:
    """A sparse-support corpus design, built as its harness builds it.

    ``research/sparse-support-acceptance/run.py``: exponential, unscaled, exact
    and right-censored rows (shift) or exact rows (interaction), with a
    constant offset and every observation-wise support row.
    """
    path = ROOT / "research/solver-mandatory-corpus/data" / f"{name}.npz"
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    X, offset = data["X"], data["offset"]
    y = CensoredData(
        exact=data["y_exact"], lower=data["y_lower"], upper=data["y_upper"]
    )
    n = y.n
    design: O.Design | O.InteractionDesign
    basis: BernsteinBasis | InteractionBasis
    if "interaction" in name:
        basis = InteractionBasis(
            BernsteinBasis(8, (0.0, 1.0)), BernsteinBasis(1, (0.0, 1.0))
        )
        a, ad = O.bernstein(y.exact, 8, (0.0, 1.0))
        bx, _ = O.bernstein(X[:, 0], 1, (0.0, 1.0))
        design = O.InteractionDesign("exponential", a, ad, bx, offset=offset)
        A = np.vstack(
            [
                np.kron(np.diff(np.eye(9), axis=0), np.eye(2)),
                np.c_[bx, np.zeros((n, 16))],
            ]
        )
        weights, censoring = None, CensoringType.NONE
    else:
        basis = BernsteinBasis(2, (0.0, 1.0))
        weights, censoring = data["weights"], CensoringType.RIGHT
        design = O.Design(
            "exponential",
            2,
            (0.0, 1.0),
            y.exact,
            y.lower,
            y.upper,
            X=X,
            offset=offset,
            weights=weights,
        )
        A = np.vstack(
            [
                np.c_[np.diff(np.eye(3), axis=0), np.zeros((2, X.shape[1]))],
                np.c_[np.ones(n), np.zeros((n, 2)), X],
            ]
        )

    def F(t: O.CArr) -> O.Scalar:
        if isinstance(design, O.InteractionDesign):
            return design.F(t)
        return O.mean_nll(design, t)

    def library(t: S.Arr) -> tuple[float, S.Arr]:
        value, grad = cast(
            tuple[float, S.Arr],
            negative_log_likelihood(
                t,
                basis,
                y,
                X=X,
                offset=offset,
                weights=weights,
                censoring=censoring,
                base_distribution="exponential",
                gradient=True,
            ),
        )
        return float(value), grad

    def independent(t: S.Arr) -> tuple[float, S.Arr]:
        return float(np.real(F(t))) * design.W, O.grad_complex_step(F, t) * design.W

    anchor = data["anchor"]
    return S.Problem(
        design.W,
        library,
        independent,
        A,
        np.r_[np.zeros(len(A) - n), -offset],
        np.zeros((0, len(anchor))),
        np.zeros(0),
        anchor,
        definition=design,
    )


def test_frozen_corpus_is_complete() -> None:
    assert len(CORPUS) == 36
    assert len({tuple(r["job"]) for r in CORPUS}) == 36


@pytest.mark.parametrize(
    "record", CORPUS, ids=lambda r: "-".join(str(part) for part in r["job"])
)
def test_frozen_sparse_support_points_are_not_certified(record: dict[str, Any]) -> None:
    # REPORT.md: removing the rank veto alone certifies none of the 36 points.
    out = S.accept(frozen_problem(record["job"][0]), np.array(record["frozen_theta"]))
    assert out["strict"]["verdict"] == record["original_gate"]["verdict"]
    assert out["convex"]["verdict"] == "not certified"
    assert out["convex"]["min_observation_h"] > S.KINK_BAND
    assert not out["accepted"]


def test_threshold_sensitive_frozen_shift_point() -> None:
    record = next(
        r for r in CORPUS if r["job"] == ["joint_shift_13_s0", "package default", 0]
    )
    prob = frozen_problem("joint_shift_13_s0")
    out = S.accept(prob, np.array(record["frozen_theta"]))
    assert out["strict"]["reasons"] == [
        "rank-deficient or rank-sensitive active Jacobian"
    ]
    assert out["convex"]["residual_pass"] == {
        "1e-08": False,
        "1e-07": True,
        "1e-06": True,
    }
    assert out["convex"]["reasons"] == ["first-order gates fail at tau = 1e-08"]
    stationarity = out["strict"]["per_threshold"]["1e-08"]["stationarity"]
    assert stationarity == pytest.approx(0.8131193221716082, rel=1e-9)


EXP_OFFSET = ROOT / "research/exp-offset-remeasure"


@cache
def exp_offset_harness() -> ModuleType:
    """The #212 re-measurement harness, which builds the four designs."""
    path = EXP_OFFSET / "run.py"
    spec = importlib.util.spec_from_file_location("exp_offset_remeasure", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exp_offset_returned() -> list[S.Record]:
    """The 57 returned points of the #212 re-measurement, in record order."""
    results = json.loads((EXP_OFFSET / "results.json").read_text())
    return [r for r in results["records"] if r.get("theta") is not None]


@cache
def exp_offset_problems() -> dict[str, tuple[S.Record, S.Problem]]:
    """Each design and the harness's problem, with its definition attached."""
    harness = exp_offset_harness()
    problems = {}
    for case in harness.designs():
        basis, y = case["basis"], case["y"]
        design = O.Design(
            "exponential",
            basis.order,
            tuple(basis.support),
            y.exact,
            y.lower,
            y.upper,
            X=case["X"],
            Xs=case["scaling"],
            offset=case["offset"],
        )
        prob = harness.problem(case, harness.package_start(case))
        problems[case["name"]] = case, replace(prob, definition=design)
    return problems


def test_nonzero_offset_exponential_interval_points_are_out_of_class() -> None:
    returned = exp_offset_returned()
    assert len(returned) == 57
    problems = {name: prob for name, (_, prob) in exp_offset_problems().items()}
    assert len(problems) == 4
    for record in returned:
        out = S.certify_convex(problems[record["case"]], np.array(record["theta"]))
        assert out["verdict"] == "out of class"
        assert out["reasons"][:2] == ["nonlinear constraint rows", "scaled"]
        assert out["reasons"][2].endswith(
            "positive-weight rows are neither exact nor right-censored"
        )


def test_oracle_kink_band_is_the_primal_tolerance() -> None:
    # ADR 0011, Decision 1: the band is the checker's, not the library's.
    assert O.KINK_BAND == S.GATES["primal"] == S.KINK_BAND


def test_nonzero_offset_exponential_interval_points_agree_with_the_oracle() -> None:
    """The feasible-side oracle derivative at the #212 points (ADR 0011).

    At the common vertex θ0 = -offset, β = γ = 0, each lowest-bin row's lower
    endpoint is its own active support row, so h_lo = 0 up to rounding. The
    library and oracle gradients agree there, and the 56 vertex points are
    inconclusive on rank only, with every residual gate passed. That is what
    the separately built feasible-side recheck in ``diagnosis.json`` found.
    """
    diagnosis = json.loads((EXP_OFFSET / "diagnosis.json").read_text())
    problems = exp_offset_problems()
    verdicts: Counter[str] = Counter()
    vertex = kink_rows = 0
    for record, recheck in zip(exp_offset_returned(), diagnosis, strict=True):
        key = (record["case"], record["solver"], record["start"])
        assert key == (recheck["case"], recheck["solver"], recheck["start"])
        case, prob = problems[record["case"]]
        theta = np.array(record["theta"])
        out = S.check(prob, theta)
        expected = recheck["feasible_side"]
        assert out["grad_err_max"] <= 1e-12, key
        assert out["reasons"] == expected["reasons"], key
        assert out["verdict"] == expected["verdict"], key
        for tau, row in out["per_threshold"].items():
            want = expected["per_threshold"][tau]
            assert (row["n_active"], row["rank"]) == (want["n_active"], want["rank"])
        # Lowest-bin rows start at the support end: h_lo is their support row.
        y, support = case["y"], case["basis"].support
        lowest_bin = (y.lower == support[0]) & np.isfinite(y.upper)
        assert prob.nl is not None
        kink_rows += int(np.sum(prob.nl(theta)[0][lowest_bin] <= 0))
        p = case["basis"].order + 1
        if (
            max(np.abs(theta[0] + case["offset"]).max(), np.abs(theta[p:]).max())
            <= 1e-12
        ):
            vertex += 1
            assert out["reasons"] == [
                "rank-deficient or rank-sensitive active Jacobian"
            ]
            assert all(row["pass"] for row in out["per_threshold"].values())
        verdicts[out["verdict"]] += 1
    assert vertex == 56
    assert verdicts == {"inconclusive": 56, "rejected": 1}
    assert kink_rows > 0  # the replay reaches lower endpoints at h <= 0
