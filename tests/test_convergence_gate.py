"""Production verification agrees with the independent calibrated test checker."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult
from test_optimizer_weight_scale import PATHS, SOLVERS, problem
from test_solver_checker import quadratic

import mltpy._convergence as gate
import mltpy.optimizer as opt
from mltpy._auglag import AugLagResult
from mltpy.basis import BernsteinBasis
from mltpy.constraints import ConstraintMatrices
from mltpy.variables import CensoredData


def production(prob, theta):
    value, grad = prob.f_lib(theta)
    cm = ConstraintMatrices(prob.A, prob.b, prob.C, prob.d, prob.nl)
    return gate.verify(theta, value, grad / prob.W, cm, prob.anchor)


@pytest.mark.parametrize("weight", [1e-8, 1.0, 1e8])
@pytest.mark.parametrize("constant", [-1e8, 0.0, 1e8])
@pytest.mark.parametrize(
    "point", [[1.0, 2.0], [1.0, 0.0], [1 + 5e-8, 2.0], [1 - 2e-8, 2.0]]
)
def test_calibrated_quadratic(weight, constant, point):
    prob, theta = quadratic(weight, constant), np.array(point)
    actual, expected = production(prob, theta), S.check(prob, theta)
    assert actual["verdict"] == {"accepted": "verified"}.get(
        expected["verdict"], expected["verdict"]
    )
    if "per_threshold" in actual:
        for tau, row in actual["per_threshold"].items():
            for a, b in [
                ("stationarity", "stationarity"),
                ("dual_violation", "dual_viol"),
                ("complementarity", "complementarity_sum"),
            ]:
                assert row[a] == pytest.approx(
                    expected["per_threshold"][tau][b], abs=1e-14
                )


@pytest.mark.parametrize("perturb", [0.0, 1e-13])
def test_dependent_or_sensitive_rank_stays_inconclusive(perturb):
    prob = replace(quadratic(), A=np.array([[1.0, 0.0], [1.0, perturb]]), b=np.ones(2))
    assert production(prob, np.array([1.0, 0.0]))["verdict"] == "inconclusive"


@pytest.mark.parametrize("equality", [False, True])
@pytest.mark.parametrize(
    "violation,verdict", [(0.999e-8, "verified"), (1.001e-8, "rejected")]
)
def test_feasibility_boundary(equality, violation, verdict):
    empty = np.zeros((0, 1))
    cm = ConstraintMatrices(
        empty if equality else np.ones((1, 1)),
        np.zeros(0 if equality else 1),
        np.ones((1, 1)) if equality else empty,
        np.zeros(1 if equality else 0),
    )
    result = gate.verify(np.array([-violation]), 0.0, np.zeros(1), cm, np.zeros(1))
    assert result["verdict"] == verdict


@pytest.mark.parametrize("value,gradient", [(np.inf, [0.0]), (0.0, [np.nan])])
def test_nonfinite_evaluation_cannot_verify(value, gradient):
    cm = ConstraintMatrices(
        np.zeros((0, 1)), np.zeros(0), np.zeros((0, 1)), np.zeros(0)
    )
    assert (
        gate.verify(np.zeros(1), value, np.array(gradient), cm, np.zeros(1))["verdict"]
        != "verified"
    )


@pytest.mark.parametrize(
    "point,weights,pins,smooth",
    [
        ([0.0, 1.0], None, {}, False),
        ([1e-5, 1.0], None, {}, True),
        ([-1e-5, 1.0], None, {}, True),
        ([0.0, 1.0], np.array([0.0, 1.0]), {}, True),
        ([0.0, 1.0], None, {0: 0.0}, True),
    ],
)
def test_laplace_exact_rows_are_point_and_direction_specific(
    point, weights, pins, smooth
):
    assert (
        gate.laplace_differentiable(
            np.array(point),
            BernsteinBasis(1, (0.0, 1.0)),
            np.array([0.0, 1.0]),
            None,
            weights,
            None,
            None,
            pins,
        )
        == smooth
    )


def test_censored_laplace_zero_endpoint_is_first_order_smooth():
    y = CensoredData.right_censored(np.array([0.0]), np.array([True]))
    assert gate.laplace_differentiable(
        np.array([0.0, 1.0]),
        BernsteinBasis(1, (0.0, 1.0)),
        y,
        None,
        None,
        None,
        None,
        {},
    )


def test_laplace_roundoff_cancellation_is_inconclusive():
    basis = BernsteinBasis(1, (0.0, 1.0))
    for shift, smooth in [(1e-17, False), (1e-4, True)]:
        assert (
            gate.laplace_differentiable(
                np.array([-1.0, 1.0]),
                basis,
                np.array([0.5]),
                None,
                None,
                np.array([shift]),
                None,
                {},
            )
            == smooth
        )


@pytest.mark.parametrize("interaction", [False, True])
def test_laplace_scaling_and_fixed_transformations(interaction):
    from mltpy.basis import InteractionBasis

    basis = BernsteinBasis(1, (0.0, 1.0))
    theta, X, pins = np.array([0.0, 1.0, 0.0, 0.2]), np.ones((1, 1)), {0: 0.0, 2: 0.0}
    if interaction:
        basis = InteractionBasis(basis, BernsteinBasis(1, (0.0, 1.0)))
        theta, X, pins = (
            np.array([-1.0, 1.0, 2.0, 3.0, 0.2]),
            np.array([[0.5]]),
            {0: -1.0, 1: 1.0},
        )
    args = (theta, basis, np.array([0.0]), X, None, None, np.ones((1, 1)))
    assert not gate.laplace_differentiable(*args, {})
    assert gate.laplace_differentiable(*args, pins)


def test_undefined_original_likelihood_cannot_be_a_penalty_certificate():
    from mltpy.likelihood import InfeasibleParameterError

    result = opt.OptimizationResult(
        np.array([1.0, 2.0]), -1e10, True, 1, 0, "raw success", raw_success=True
    )
    prob = quadratic()

    def undefined(t):
        raise InfeasibleParameterError("zero-probability positive-weight row")

    opt._verify_fit(
        result,
        undefined,
        ConstraintMatrices(prob.A, prob.b, prob.C, prob.d),
        prob.anchor,
        1.0,
    )
    assert not result.converged
    assert result.verification["verdict"] == "rejected"


def test_verification_uses_the_polished_returned_point(monkeypatch):
    y = np.array([0.2, 0.4, 0.6, 0.8])
    optimum = np.array([-y.mean(), 1.0 - y.mean()]) / y.std()
    monkeypatch.setattr(
        opt,
        "auglag_minimize",
        lambda *a, **kw: AugLagResult(
            optimum.copy(),
            0.0,
            1,
            1,
            True,
            0.0,
            "raw convergence",
            np.zeros(0),
            np.zeros(1),
            1.0,
        ),
    )
    monkeypatch.setattr(opt, "_ncg_polish", lambda *a, **kw: np.array([0.0, 1.0]))
    result = opt.optimize(
        BernsteinBasis(1, (0.0, 1.0)), y, config=opt.OptimizerConfig(max_restarts=0)
    )
    assert result.raw_success and not result.converged
    assert_allclose(result.theta, [0.0, 1.0], atol=0, rtol=0)


def test_scipy_polish_keeps_original_backend_status(monkeypatch):
    y = np.array([0.2, 0.4, 0.6, 0.8])
    optimum = np.array([-y.mean(), 1.0 - y.mean()]) / y.std()

    def run(fun, x, **kwargs):
        polished = kwargs["method"] == "slsqp"
        return OptimizeResult(
            x=optimum.copy() if polished else x.copy(),
            fun=0.0,
            success=True,
            status=0 if polished else 2,
            nit=1,
            message="polished" if polished else "xtol termination",
        )

    monkeypatch.setattr(opt, "minimize", run)
    result = opt.optimize(
        BernsteinBasis(1, (0.0, 1.0)),
        y,
        config=opt.OptimizerConfig(solver="trust-constr", max_restarts=0),
    )
    assert result.converged and result.raw_success
    assert result.raw_status == 2
    assert "xtol termination" in result.solver_message
    assert "polished" in result.solver_message


def test_failed_multiplier_refit_is_inconclusive(monkeypatch):
    monkeypatch.setattr(
        gate, "lsq_linear", lambda *a, **kw: OptimizeResult(success=False)
    )
    assert production(quadratic(), np.array([1.0, 2.0]))["verdict"] == "inconclusive"


def test_nonlinear_scale_is_fixed_at_common_anchor():
    empty = np.zeros((0, 1))
    prob = S.Problem(
        1.0,
        lambda t: (float(t[0]), np.ones(1)),
        lambda t: (float(t[0]), np.ones(1)),
        empty,
        np.zeros(0),
        empty,
        np.zeros(0),
        np.array([2.0]),
        nl=lambda t: (t**2 - 1.0, (2 * t).reshape(1, 1)),
    )
    result = production(prob, np.ones(1))
    assert result["verdict"] == "verified"
    for row in result["per_threshold"].values():
        assert_allclose(row["mu_ineq"], [2.0])


def test_complementarity_is_sum_and_negative_multipliers_fail(monkeypatch):
    prob = S.Problem(
        1.0,
        lambda t: (float(t.sum()), np.ones(2)),
        lambda t: (float(t.sum()), np.ones(2)),
        np.eye(2),
        np.zeros(2),
        np.zeros((0, 2)),
        np.zeros(0),
        np.zeros(2),
    )
    result = production(prob, np.full(2, 0.75e-6))
    assert result["verdict"] != "verified"
    assert result["per_threshold"]["1e-06"]["complementarity"] == pytest.approx(1.5e-6)
    monkeypatch.setattr(
        gate,
        "lsq_linear",
        lambda *a, **kw: OptimizeResult(success=True, x=np.array([-1.0])),
    )
    result = production(quadratic(), np.array([1.0, 2.0]))
    assert result["verdict"] == "rejected"
    assert result["per_threshold"]["1e-08"]["dual_violation"] == 1.0


@pytest.mark.parametrize(
    "kind", ["bound", "monotonicity", "linear_support", "scaled_support"]
)
@pytest.mark.parametrize(
    "violation,verdict", [(0.999e-8, "verified"), (1.001e-8, "rejected")]
)
def test_each_canonical_row_at_feasibility_boundary(kind, violation, verdict):
    from mltpy.constraints import build_constraint_matrices

    cm = build_constraint_matrices(
        2,
        total_params=3,
        nonneg_lower="support" in kind,
        X=np.array([[3.0]]) if kind == "linear_support" else None,
        offset=np.array([-2.0]) if "support" in kind else None,
        q_s=1 if kind == "scaled_support" else 0,
        X_scale=np.ones((1, 1)) if kind == "scaled_support" else None,
    )
    anchor, point = np.array([2.0, 4.0, 0.0]), np.array([2.0, 4.0, 0.0])
    if kind == "bound":
        cm = replace(cm, A_ineq=np.array([[1.0, 0.0, 0.0]]), b_ineq=np.array([2.0]))
        point[0] -= 2 * violation
    elif kind == "monotonicity":
        point[:2] = [2.0, 2.0 - 2 * violation]
    elif kind == "linear_support":
        point[0] -= 4 * violation
    else:
        # At the common anchor max(1, |g|, ||J||_1) = 2.
        point[0] -= 2 * violation
    before = point.copy()
    result = gate.verify(point, 0.0, np.zeros(3), cm, anchor)
    assert result["verdict"] == verdict
    assert_allclose(point, before, atol=0, rtol=0)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("link", ["normal", "laplace"])
@pytest.mark.parametrize("raw_success", [False, True])
@pytest.mark.parametrize("stationary", [False, True])
def test_raw_status_cannot_decide_convergence(
    solver, link, raw_success, stationary, monkeypatch
):
    y = np.array([0.2, 0.4, 0.6, 0.8])
    scale = y.std() if link == "normal" else np.mean(np.abs(y - y.mean()))
    theta = (
        np.array([-y.mean(), 1.0 - y.mean()]) / scale
        if stationary
        else np.array([0.0, 1.0])
    )
    message = {
        "auglag": "stalled",
        "slsqp": "ftol termination",
        "trust-constr": "xtol termination",
    }[solver]

    def scipy(*a, **kw):
        return OptimizeResult(
            x=theta.copy(),
            fun=0.0,
            success=raw_success,
            status=2,
            message=message,
            nit=1,
        )

    def auglag(*a, **kw):
        return AugLagResult(
            theta.copy(),
            0.0,
            1,
            1,
            raw_success,
            0.0,
            message,
            np.zeros(0),
            np.zeros(1),
            1.0,
        )

    monkeypatch.setattr(opt, "minimize", scipy)
    monkeypatch.setattr(opt, "auglag_minimize", auglag)
    result = opt.optimize(
        BernsteinBasis(1, (0.0, 1.0)),
        y,
        config=opt.OptimizerConfig(solver=solver, max_restarts=0, polish=False),
        base_distribution=link,
    )
    assert result.converged == stationary
    assert result.raw_success == raw_success
    assert result.raw_status == (None if solver == "auglag" else 2)
    assert result.solver_message == message
    assert_allclose(result.theta, theta, atol=0, rtol=0)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("path", PATHS)
def test_real_paths_match_independent_gate(solver, path):
    basis, y, kwargs, pins, prob, _ = problem(path, np.linspace(0.5, 1.5, 40))
    result = opt.optimize(
        basis,
        y,
        config=opt.OptimizerConfig(solver=solver, fixed_params=pins, random_state=0),
        **kwargs,
    )
    expected = S.check(prob, result.theta)
    assert result.converged == (expected["verdict"] == "accepted"), (
        result.verification,
        expected,
    )


# Frozen returned points from the start-contract investigation, not rerun solver
# trajectories. Provenance and exact data hashes accompany every point.
REPORTING = json.loads(
    (Path(__file__).parent / "fixtures/convergence_reporting.json").read_text()
)


@pytest.mark.parametrize(
    "record", REPORTING, ids=lambda r: r["case"] + ":" + r["route"]
)
def test_fifteen_false_success_reporting_fixtures(record, monkeypatch):
    rng = np.random.default_rng(record["seed"])
    n = record["n"]
    X = rng.normal(size=(n, 2))
    xs = rng.normal(size=(n, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.3 * xs[:, 0]))
    offset = {
        "zero": None,
        "pos": np.full(n, 0.5),
        "neg": np.full(n, -0.5),
        "varying": np.random.default_rng(1000 + record["seed"]).normal(0.0, 0.3, n),
    }[record["offset"]]
    scaling = xs if record["rows"] == "scaled" else None
    digest = hashlib.sha256(
        b"".join(
            np.ascontiguousarray(a).tobytes()
            for a in (
                y,
                X,
                scaling if scaling is not None else np.zeros(0),
                offset if offset is not None else np.zeros(0),
            )
        )
    ).hexdigest()
    assert digest == record["data_sha256"]
    theta = np.array(record["theta"])
    monkeypatch.setattr(
        opt,
        "minimize",
        lambda *a, **kw: OptimizeResult(
            x=theta.copy(),
            fun=0.0,
            success=True,
            status=record["raw_status"],
            message=record["raw_message"],
            nit=1,
        ),
    )
    result = opt.optimize(
        BernsteinBasis(6, tuple(record["support"])),
        y,
        X=X,
        scaling=scaling,
        offset=offset,
        base_distribution="exponential",
        config=opt.OptimizerConfig(solver="trust-constr", max_restarts=0, polish=False),
    )
    assert result.raw_success
    assert not result.converged
    assert result.verification["verdict"] in ("rejected", "inconclusive")
    assert_allclose(result.theta, theta, atol=0, rtol=0)
