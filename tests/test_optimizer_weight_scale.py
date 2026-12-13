"""All fit routes minimise F; statistical quantities retain the caller's W."""

from dataclasses import replace

import _likelihood_oracle as O
import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import OptimizeResult

import mltpy._attempt as attempt
import mltpy.optimizer as opt
from mltpy import MLT, OptimizerConfig
from mltpy.basis import BernsteinBasis, InteractionBasis, OrdinalBasis
from mltpy.likelihood import InfeasibleParameterError, negative_log_likelihood
from mltpy.variables import CensoredData, CensoringType

SOLVERS = ["auglag", "slsqp", "trust-constr"]
PATHS = [
    "shift",
    "scaled",
    "pinned",
    "scaled_pinned",
    "left",
    "right",
    "interval",
    "truncated",
    "truncated_left",
    "truncated_right",
    "interaction",
    "scaled_interaction",
    "exponential",
    "exponential_shift",
    "exponential_interaction",
    "ordinal",
]


def problem(path, weights):
    rng = np.random.default_rng(201)
    y = rng.uniform(0.15, 0.85, 40)
    X = rng.uniform(-0.5, 0.5, (len(y), 1))
    xs = rng.uniform(-1.0, 1.0, X.shape)
    basis = BernsteinBasis(order=1, support=(0.0, 1.0))
    d = O.Design("normal", 1, basis.support, y, y, y, X=X, weights=weights)
    kwargs = dict(X=X, weights=weights, offset=0.1 * X[:, 0])
    d.offset = kwargs["offset"]
    pins = {}
    if path in ("scaled", "scaled_pinned", "scaled_interaction", "exponential"):
        kwargs["scaling"] = xs
        d.Xs = xs
    if path in ("pinned", "scaled_pinned"):
        pins = {2: 0.2}
    if path in ("left", "right", "interval") or path.startswith("truncated"):
        if path == "left":
            cut = np.quantile(y, 0.25)
            y = CensoredData.left_censored(np.maximum(y, cut), y < cut)
            kwargs["censoring"] = CensoringType.LEFT
        elif path == "right":
            cut = np.quantile(y, 0.75)
            y = CensoredData.right_censored(np.minimum(y, cut), y > cut)
            kwargs["censoring"] = CensoringType.RIGHT
        else:
            y = CensoredData.from_exact(y)
        if path == "interval":
            y.exact[::3] = np.nan
            y.lower[::3] -= 0.05
            y.upper[::3] += 0.05
            kwargs["censoring"] = CensoringType.INTERVAL
        elif path.startswith("truncated"):
            y.trunc_lower = None if path == "truncated_right" else np.full(y.n, 0.05)
            y.trunc_upper = None if path == "truncated_left" else np.full(y.n, 0.95)
            d.tl, d.tu = y.trunc_lower, y.trunc_upper
        d.exact, d.lower, d.upper = y.exact, y.lower, y.upper
    if "interaction" in path:
        X = rng.uniform(0.0, 1.0, len(y))
        basis = InteractionBasis(basis, BernsteinBasis(order=1, support=(0.0, 1.0)))
        kwargs["X"] = X
        a, ad = O.bernstein(y, 1, (0.0, 1.0))
        bx, _ = O.bernstein(X, 1, (0.0, 1.0))
        d = O.InteractionDesign(
            "exponential" if path == "exponential_interaction" else "normal",
            a,
            ad,
            bx,
            Xs=d.Xs,
            offset=d.offset,
            weights=weights,
        )
        A = np.kron([[-1.0, 1.0]], np.eye(2))
        if path == "exponential_interaction":
            kwargs["base_distribution"] = "exponential"
            A = np.vstack([A, np.pad(bx, ((0, 0), (0, 2)))])
        anchor = np.array([0.0, 0.0, 1.0, 1.0])
        F = d.F
    elif path == "ordinal":
        levels = rng.integers(1, 4, len(y))
        y = CensoredData(
            exact=np.full(len(levels), np.nan),
            lower=np.where(levels == 1, -np.inf, levels - 1).astype(float),
            upper=np.where(levels == 3, np.inf, levels).astype(float),
        )
        kwargs["censoring"] = CensoringType.INTERVAL
        basis = OrdinalBasis(3)
        d = O.OrdinalDesign(
            "normal", 3, levels, X=X, weights=weights, offset=kwargs["offset"]
        )
        A = np.array([[-1.0, 1.0, 0.0]])
        anchor = np.array([0.0, 1.0, 0.0])
        F = d.F
    else:
        A = np.array([[-1.0, 1.0, 0.0]])
        anchor = np.array([0.0, 1.0, 0.0])
        if path in ("exponential", "exponential_shift"):
            d.link = kwargs["base_distribution"] = "exponential"
        if path == "exponential_shift":
            A = np.vstack([A, np.column_stack([np.ones(len(y)), np.zeros(len(y)), X])])

        def F(t):
            return O.mean_nll(d, t)

    if kwargs.get("scaling") is not None:
        A = np.pad(A, ((0, 0), (0, 1)))
        anchor = np.r_[anchor, 0.0]
    C = np.zeros((len(pins), len(anchor)))
    for row, idx in enumerate(pins):
        C[row, idx] = 1

    def library(t):
        return negative_log_likelihood(t, basis, y, gradient=True, **kwargs)

    def reference(t):
        return float(np.real(F(t))) * d.W, O.grad_complex_step(F, t) * d.W

    def support(t):
        fac = np.exp(0.5 * xs[:, 0] * t[-1])
        value = t[0] * fac + X[:, 0] * t[2] + kwargs["offset"]
        J = np.column_stack(
            [fac, np.zeros(len(y)), X[:, 0], 0.5 * xs[:, 0] * t[0] * fac]
        )
        return value, J

    rhs = np.zeros(len(A))
    if path in ("exponential_shift", "exponential_interaction"):
        rhs[-len(y) :] = -kwargs["offset"]
    prob = S.Problem(
        d.W,
        library,
        reference,
        A,
        rhs,
        C,
        np.array(list(pins.values())),
        anchor,
        nl=support if path == "exponential" else None,
        definition=d,
    )
    return basis, y, kwargs, pins, prob, F


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("path", PATHS)
def test_weight_sweep(solver, path):
    """Same minimiser (2e-5 absolute) and independent verdicts over 16 decades."""
    weights = np.linspace(0.5, 1.5, 40)
    weights[0] = 0.0
    config = OptimizerConfig(solver=solver, random_state=0, tol=1e-12)
    baseline = None
    for scale in [1.0, 1e-8, 1e-4, 1e4, 1e8]:
        basis, y, kwargs, pins, prob, _ = problem(path, scale * weights)
        result = opt.optimize(
            basis, y, config=replace(config, fixed_params=pins), **kwargs
        )
        out = S.accept(prob, result.theta)
        checked, convex, mfcq = out["strict"], out["convex"], out["mfcq"]
        if checked["verdict"] == "accepted":
            assert mfcq["verdict"] == "certified", mfcq
        if baseline is None:
            baseline = result, checked, convex, mfcq
        unit, unit_checked, unit_convex, unit_mfcq = baseline
        assert_allclose(result.theta, unit.theta, rtol=0, atol=2e-5)
        assert_allclose(
            result.log_likelihood / scale, unit.log_likelihood, rtol=1e-9, atol=1e-8
        )
        assert result.converged == unit.converged
        assert checked["verdict"] == unit_checked["verdict"], checked
        assert convex["verdict"] == unit_convex["verdict"], convex
        assert mfcq["verdict"] == unit_mfcq["verdict"], mfcq


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(
    "path", ["shift", "scaled", "pinned", "interaction", "scaled_interaction"]
)
@pytest.mark.parametrize("weighted", [False, True])
def test_solver_callbacks_use_F(solver, path, weighted, monkeypatch):
    """Observe real solver and polish calls, including reduced pin coordinates."""
    weights = np.linspace(1.0, 3.0, 40) if weighted else None
    basis, y, kwargs, pins, prob, F = problem(path, weights)
    scipy_minimize = attempt.minimize
    auglag_minimize = opt.auglag_minimize
    seen = []
    anchor = None

    def inspect(fun, x, hess=None):
        nonlocal anchor
        t = np.insert(x, 2, pins[2]) if pins and len(x) == 2 else x
        free = [0, 1] if len(t) != len(x) else list(range(len(t)))
        value, grad = fun(x)
        if anchor is None:
            anchor = np.real(F(t))
        assert_allclose(value, np.real(F(t)) - anchor, rtol=1e-12, atol=1e-12)
        assert_allclose(grad, O.grad_complex_step(F, t)[free], rtol=1e-7, atol=1e-8)
        if callable(hess):
            expected = O.hess_cs_richardson(F, t)[np.ix_(free, free)]
            assert_allclose(hess(x), expected, rtol=2e-6, atol=1e-8)
        seen.append(True)

    def scipy_run(fun, x, **options):
        inspect(fun, x, options.get("hess"))
        return scipy_minimize(fun, x, **options)

    def auglag_run(fun, x, **options):
        inspect(fun, x)
        return auglag_minimize(fun, x, **options)

    monkeypatch.setattr("mltpy._attempt.minimize", scipy_run)
    monkeypatch.setattr(opt, "auglag_minimize", auglag_run)
    opt.optimize(
        basis,
        y,
        config=OptimizerConfig(solver=solver, random_state=0, fixed_params=pins),
        **kwargs,
    )
    assert seen


@pytest.mark.parametrize("solver", SOLVERS)
def test_inference_and_profile_keep_statistical_units(solver):
    y = np.random.default_rng(201).uniform(0.15, 0.85, 40)
    config = OptimizerConfig(solver=solver, random_state=0, tol=1e-12)
    unit = MLT(order=1, support=(0.0, 1.0), optimizer_config=config).fit(y)
    for scale in [1e-8, 1e8]:
        model = MLT(order=1, support=(0.0, 1.0), optimizer_config=config).fit(
            y, weights=np.full(len(y), scale)
        )
        assert_allclose(model.hessian_ / scale, unit.hessian_, rtol=1e-6)
        assert_allclose(model.vcov() * scale, unit.vcov(), rtol=1e-6)
        assert_allclose(model.estfun() / scale, unit.estfun(), rtol=1e-5, atol=1e-8)
        pin = unit.theta_[0] + 0.1
        lr = 2 * (model.result_.log_likelihood - model._profile_loglik_at(0, pin))
        lr_unit = 2 * (unit.result_.log_likelihood - unit._profile_loglik_at(0, pin))
        assert_allclose(lr / scale, lr_unit, rtol=1e-6, atol=1e-8)


def test_active_covariance_keeps_statistical_units():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 2))
    y = 0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(size=len(X))
    baseline = None
    for scale in [1.0, 1e-8, 1e8]:
        model = MLT(
            order=5,
            support=(float(y.min() - 0.1), float(y.max() + 0.1)),
            optimizer_config=OptimizerConfig(random_state=0),
        ).fit(y, X=X, weights=np.full(len(y), scale))
        V = model.vcov(regularize="auglag") * scale
        if baseline is None:
            assert np.any(model.result_.mu_ineq > 0)
            assert not np.allclose(V, model.vcov(regularize=None))
            baseline = V
        assert_allclose(V, baseline, rtol=2e-5, atol=1e-8)


@pytest.mark.parametrize(
    "case",
    ["better", "worse", "infeasible", "undefined", "nonfinite", "failed", "linalg"],
)
def test_polish_keeps_only_valid_improvements(case, monkeypatch):
    initial = OptimizeResult(x=np.array([1.0]), nit=4, success=True, message="initial")
    endpoint = {"worse": 2.0, "infeasible": -0.5}.get(case, 0.5)
    constraints = [{"type": "ineq", "fun": lambda t: t, "jac": lambda t: np.eye(1)}]

    def score(t):
        if t[0] == 0.5 and case == "undefined":
            raise InfeasibleParameterError("undefined test likelihood")
        return np.nan if t[0] == 0.5 and case == "nonfinite" else float(t @ t)

    def solve(fun, x, **kwargs):
        assert kwargs["options"] == {"maxiter": 6, "ftol": 1e-12}
        if case == "linalg":
            raise np.linalg.LinAlgError("test failure")
        return OptimizeResult(
            x=np.array([endpoint]), nit=2, success=case != "failed", message="polished"
        )

    monkeypatch.setattr("mltpy._attempt.minimize", solve)
    result = opt._scipy_polish(
        initial,
        score,
        score,
        constraints,
        True,
        lambda t: {
            "verdict": "rejected",
            "primal_violation": max(0.0, -t[0]),
            "reason": "synthetic certificate",
        },
        solver="slsqp",
        polish=True,
        max_iter=10,
        tol=1e-12,
    )
    assert_allclose(result.x, [0.5 if case in ("better", "failed") else 1.0])
    assert result.nit == (4 if case == "linalg" else 6)
    assert (
        "polish" in result.message
        if case in ("better", "failed")
        else result.message == "initial"
    )


@pytest.mark.parametrize("case", ["disabled", "budget", "failed", "large"])
def test_polish_preserves_disabled_failed_and_budget_exits(case, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("polish exceeded the requested scope or budget")

    monkeypatch.setattr("mltpy._attempt.minimize", unexpected)
    initial = OptimizeResult(x=np.ones(1), nit=4, success=case != "failed")
    constraints = (
        [{"type": "ineq", "fun": lambda t: np.ones(1001)}] if case == "large" else []
    )
    assert (
        opt._scipy_polish(
            initial,
            unexpected,
            unexpected,
            constraints,
            True,
            unexpected,
            solver="slsqp",
            polish=case != "disabled",
            max_iter=4 if case == "budget" else 10,
            tol=1e-12,
        )
        is initial
    )
