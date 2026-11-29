"""Production verification agrees with the independent calibrated test checker."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult, brentq
from test_optimizer_weight_scale import PATHS, SOLVERS, problem
from test_solver_checker import quadratic

import mltpy._convergence as gate
import mltpy.optimizer as opt
from mltpy._auglag import AugLagResult
from mltpy._polish import PolishResult
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.constraints import ConstraintMatrices
from mltpy.likelihood import negative_log_likelihood
from mltpy.model import ConditionalTransformationModel, ConvergenceWarning
from mltpy.variables import CensoredData, CensoringType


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
    checked = gate.verify(np.zeros(1), value, np.array(gradient), cm, np.zeros(1))
    assert checked["verdict"] != "verified"
    if np.isfinite(value):
        # A bad gradient cannot verify, but must not erase known feasibility.
        assert checked["primal_violation"] == 0.0
        assert opt._candidate_rank(value, checked) == (1, value)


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

    evidence = opt._verify_point(
        result.theta,
        undefined,
        ConstraintMatrices(prob.A, prob.b, prob.C, prob.d),
        prob.anchor,
        1.0,
    )
    assert evidence["verdict"] == "rejected"


def test_polish_cannot_replace_verified_point(monkeypatch):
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
    monkeypatch.setattr(
        opt,
        "active_set_polish",
        lambda *a, **kw: PolishResult(
            theta=np.array([0.0, 1.0]),
            converged=True,
            reason="stub",
            n_iter=1,
            working=np.zeros(0, dtype=np.intp),
            multipliers_ineq=np.zeros(0),
            multipliers_eq=np.zeros(0),
            n_added=0,
            n_released=0,
            price=0.0,
        ),
    )
    result = opt.optimize(
        BernsteinBasis(1, (0.0, 1.0)), y, config=opt.OptimizerConfig(max_restarts=0)
    )
    assert result.raw_success and result.converged
    assert_allclose(result.theta, optimum, atol=0, rtol=0)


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
    out = S.accept(prob, result.theta)
    expected, convex = out["strict"], out["convex"]
    assert result.converged == (expected["verdict"] == "accepted"), (
        result.verification,
        expected,
    )
    # ADR 0009: only unscaled exponential exact/right paths are convex; strict
    # acceptance of an in-class point implies the certificate.
    in_class = path in ("exponential_shift", "exponential_interaction")
    assert (convex["verdict"] != "out of class") == in_class, convex
    if in_class and expected["verdict"] == "accepted":
        assert convex["verdict"] == "certified", convex
    # ADR 0011: every path is smooth on its feasible set, and strict acceptance
    # (full rank, so LICQ) implies the MFCQ certificate.
    mfcq = out["mfcq"]
    assert mfcq["verdict"] != "out of class", mfcq
    if expected["verdict"] == "accepted":
        assert mfcq["verdict"] == "certified", mfcq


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


# ---------------------------------------------------------------------------
# Laplace kinks are reported unverified (#205; contract #181)
# ---------------------------------------------------------------------------

KINK = "unverified: Laplace exact-row kink"
UNIT = BernsteinBasis(1, (0.0, 1.0))


def _raw_success(monkeypatch, theta, message="raw success", free=None):
    """Make every backend return ``theta`` with raw success.

    The SciPy shift path optimises only the unpinned entries ``free``.
    """
    x = theta if free is None else theta[free]
    monkeypatch.setattr(
        opt,
        "minimize",
        lambda *a, **kw: OptimizeResult(
            x=x.copy(), fun=0.0, success=True, status=0, message=message, nit=1
        ),
    )
    monkeypatch.setattr(
        opt,
        "auglag_minimize",
        lambda *a, **kw: AugLagResult(
            theta=theta.copy(),
            fun=0.0,
            n_outer_iter=1,
            n_inner_iter=1,
            converged=True,
            kkt_residual=0.0,
            message=message,
            lambda_eq=np.zeros(0),
            mu_ineq=np.zeros(0),
            rho_final=1.0,
        ),
    )


def _assert_unverified_kink(result, theta, message):
    assert result.raw_success
    assert result.solver_message == message
    assert not result.converged
    assert result.verification["verdict"] == "inconclusive"
    assert result.verification["reason"].startswith(KINK)
    assert_allclose(result.theta, theta, atol=0, rtol=0)


# One exact row at y = 0 with theta_1 = s pinned: h = t := theta_0 and
# h' = s - t, so f(t) = |t| + log 2 - log(s - t) = |t| + t / s + O(t^2).
# A second row at y = 0.5 with offset -10 has h < 0 and adds
# -(t + s) / 2 + 10 - log(s - t), so with weights (w0, w1) the derivative
# chosen through sign(0) = 0 is (w0 + w1) / s - w1 / 2.
KINKS = {
    # |t| + 0.5 t: a minimum at the kink, which the chosen slope 0.5 rejects.
    "stationary": ([0.0], None, None, 2.0, 0.5),
    # |t| + 2 t: descent to the left, so the kink is not a minimum.
    "descent": ([0.0], None, None, 0.5, 2.0),
    # Exact rows whose chosen slope vanishes: the smooth gate alone accepts.
    "chosen_zero": ([0.0, 0.5], [0.0, -10.0], [1.0, 1.0], 4.0, 0.0),
    "chosen_zero_weighted": ([0.0, 0.5], [0.0, -10.0], [3.0, 1.0], 8.0, 0.0),
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("case", list(KINKS))
def test_laplace_analytic_kinks_are_unverified(solver, case, monkeypatch):
    y_list, offset_list, weight_list, s, slope = KINKS[case]
    y = np.array(y_list)
    offset = None if offset_list is None else np.array(offset_list)
    weights = None if weight_list is None else np.array(weight_list)
    theta = np.array([0.0, s])
    _, grad = negative_log_likelihood(
        theta,
        UNIT,
        y,
        gradient=True,
        base_distribution="laplace",
        weights=weights,
        offset=offset,
    )
    assert grad[0] == pytest.approx(slope, abs=1e-15)

    _raw_success(monkeypatch, theta, free=[0])
    result = opt.optimize(
        UNIT,
        y,
        config=opt.OptimizerConfig(
            solver=solver, max_restarts=0, polish=False, fixed_params={1: s}
        ),
        base_distribution="laplace",
        weights=weights,
        offset=offset,
    )
    _assert_unverified_kink(result, theta, "raw success")
    # The smooth evidence is kept. It rejects the stationary kink and would
    # accept the chosen-zero ones, so it cannot certify either way.
    smooth = result.verification["per_threshold"].values()
    assert all(row["pass"] == (slope == 0.0) for row in smooth)


@pytest.mark.parametrize("solver", SOLVERS)
def test_laplace_interaction_kink_is_unverified(solver, monkeypatch):
    basis = InteractionBasis(UNIT, BernsteinBasis(1, (0.0, 1.0)))
    # Monotone Theta with h(0 | x = 0.5) = (Theta_00 + Theta_01) / 2 = 0.
    theta = np.array([-1.0, 1.0, 2.0, 3.0])
    _raw_success(monkeypatch, theta)
    result = opt.optimize(
        basis,
        np.array([0.0]),
        X=np.array([[0.5]]),
        config=opt.OptimizerConfig(solver=solver, max_restarts=0, polish=False),
        base_distribution="laplace",
    )
    _assert_unverified_kink(result, theta, "raw success")


def _symmetric_censored_laplace_data():
    """Mixed censoring symmetric under y -> 1 - y, with endpoints at 0.5.

    Left, right and interval rows end at 0.5; the exact rows lie at 0.25 and
    0.75. The interval log-likelihood is concave for the log-concave Laplace
    density, so the MLE of h(y) = theta_0 (1 - y) + theta_1 y is symmetric:
    theta = (-s, s), and h vanishes exactly at those endpoints.
    """
    lower = np.array([0.1, 0.5, 0.2, 0.5, -np.inf, 0.5, 0.25, 0.75, 0.3, 0.55])
    upper = np.array([0.5, 0.9, 0.5, 0.8, 0.5, np.inf, 0.25, 0.75, 0.45, 0.7])
    exact = np.where(lower == upper, lower, np.nan)
    return CensoredData(exact=exact, lower=lower, upper=upper)


@pytest.mark.parametrize("solver", SOLVERS)
def test_laplace_zero_censoring_endpoints_use_the_ordinary_gate(solver, monkeypatch):
    y = _symmetric_censored_laplace_data()
    direction = np.array([-1.0, 1.0])

    def slope(s):
        _, grad = negative_log_likelihood(
            s * direction,
            UNIT,
            y,
            censoring=CensoringType.INTERVAL,
            gradient=True,
            base_distribution="laplace",
        )
        return grad @ direction

    theta = brentq(slope, 0.1, 10.0, xtol=1e-14) * direction
    assert theta.sum() == 0.0
    assert gate.laplace_differentiable(theta, UNIT, y, None, None, None, None, {})

    fitted = opt.optimize(
        UNIT,
        y,
        censoring=CensoringType.INTERVAL,
        config=opt.OptimizerConfig(solver=solver, random_state=0),
        base_distribution="laplace",
    )
    assert fitted.converged, fitted.verification
    assert_allclose(fitted.theta, theta, rtol=1e-7)

    _raw_success(monkeypatch, theta)
    exact_mle = opt.optimize(
        UNIT,
        y,
        censoring=CensoringType.INTERVAL,
        config=opt.OptimizerConfig(solver=solver, max_restarts=0, polish=False),
        base_distribution="laplace",
    )
    assert exact_mle.converged
    assert exact_mle.verification["verdict"] == "verified"


# Rows: exact, right-censored at 0 and left-censored at 0.
@pytest.mark.parametrize(
    "theta,exact,weights,offset,smooth",
    [
        # An exact row at h = 0 makes mixed data a kink ...
        ([0.0, 1.0], 0.0, None, None, False),
        # ... unless it has zero weight; zero censored endpoints remain smooth.
        ([0.0, 1.0], 0.0, [0.0, 1.0, 1.0], None, True),
        # Exact rows on either side of zero are smooth.
        ([1e-5, 1.0], 0.0, None, None, True),
        ([-1e-5, 1.0], 0.0, None, None, True),
        # Cancellation within the rounding bound is unresolved, hence a kink.
        ([-1.0, 1.0], 0.5, None, [1e-17, 0.0, 0.0], False),
        ([-1.0, 1.0], 0.5, None, [1e-4, 0.0, 0.0], True),
    ],
)
def test_laplace_mixed_censoring_classification(theta, exact, weights, offset, smooth):
    y = CensoredData(
        exact=np.array([exact, np.nan, np.nan]),
        lower=np.array([exact, 0.0, -np.inf]),
        upper=np.array([exact, np.inf, 0.0]),
    )
    assert (
        gate.laplace_differentiable(
            np.array(theta),
            UNIT,
            y,
            None,
            None if weights is None else np.array(weights),
            None if offset is None else np.array(offset),
            None,
            {},
        )
        == smooth
    )


@pytest.mark.parametrize("censored,smooth", [(False, False), (True, True)])
def test_truncated_laplace_classification(censored, smooth):
    # h(y) = y: truncation points at zero never make a kink; an exact row does.
    y = CensoredData.left_truncated(
        np.array([0.0, 0.5]), np.zeros(2), censored=np.array([censored, False])
    )
    assert (
        gate.laplace_differentiable(
            np.array([0.0, 1.0]), UNIT, y, None, None, None, None, {}
        )
        == smooth
    )


def _family_laplace_exact():
    """The ``family_laplace_exact`` design of the solver audit (#174)."""
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 2))
    y = np.exp((X @ np.array([0.8, -0.5]) + rng.logistic(size=n)) / 3.0)
    return BernsteinBasis(6, (0.0, float(y.max()) * 1.05)), y, X


# auglag's returned point from the package default start in
# research/solver-correctness-audit/results.json: theta_1 > theta_2.
LAPLACE_VIOLATION_THETA = np.array(
    [
        -3.0632400798785526,
        7.803457240408442,
        7.767545703001449,
        7.739310046171434,
        7.727251048670727,
        7.733678951679868,
        8.900267519240295,
        -0.7181560597216787,
        0.35260150808016877,
    ]
)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("force_kink", [False, True])
def test_historical_laplace_primal_violation_stays_rejected(
    solver, force_kink, monkeypatch
):
    basis, y, X = _family_laplace_exact()
    theta = LAPLACE_VIOLATION_THETA
    value = negative_log_likelihood(theta, basis, y, X, base_distribution="laplace")
    assert value / y.size == pytest.approx(0.8257330279153812, rel=1e-12)
    if force_kink:
        # Unverified kink reporting must not hide a demonstrated violation.
        monkeypatch.setattr(opt, "laplace_differentiable", lambda *a: False)
    message = "Inner solver stalled"
    _raw_success(monkeypatch, theta, message)
    with pytest.raises(
        RuntimeError, match="no finite, feasible candidate.*primal violation"
    ):
        opt.optimize(
            basis,
            y,
            X=X,
            config=opt.OptimizerConfig(solver=solver, max_restarts=0, polish=False),
            base_distribution="laplace",
        )


def test_laplace_kink_fit_warns_with_raw_reason(monkeypatch):
    theta = np.array([0.0, 2.0])
    _raw_success(monkeypatch, theta, "raw backend success")
    model = ConditionalTransformationModel(
        UNIT,
        base_distribution="laplace",
        optimizer_config=opt.OptimizerConfig(
            max_restarts=0, polish=False, fixed_params={1: 2.0}
        ),
    )
    with pytest.warns(ConvergenceWarning) as record:
        model.fit(np.array([0.0]))
    text = str(record[0].message)
    assert "raw backend success" in text
    assert KINK in text
    assert model.result_.raw_success
    assert not model.result_.converged
