"""Unsupported truncation combinations fail before likelihood evaluation."""

import numpy as np
import pytest

from mltpy import (
    BernsteinBasis,
    CensoredData,
    CensoringType,
    ConditionalTransformationModel,
    InteractionBasis,
    OptimizerConfig,
)
from mltpy.likelihood import (
    hessian,
    intercept_score,
    log_likelihood,
    negative_log_likelihood,
    score_matrix,
)
from mltpy.optimizer import optimize
from mltpy.tram import BoxCox, Colr, Coxph, Lm, Survreg


@pytest.fixture(
    params=["scaling", "scaling_no_shift", "interaction", "interaction_scaling"]
)
def problem(request):
    basis = BernsteinBasis(order=1, support=(0.1, 1.0))
    X = None if request.param == "scaling_no_shift" else np.array([[0.2], [0.8]])
    theta = np.array([-1.0, 1.0])
    if "interaction" in request.param:
        basis = InteractionBasis(
            y_basis=basis,
            x_basis=BernsteinBasis(order=1, support=(0.0, 1.0)),
        )
        theta = np.array([-1.0, -0.8, 1.0, 1.2])
    elif X is not None:
        theta = np.append(theta, 0.2)  # Additive shift.
    scaling = None
    if "scaling" in request.param:
        scaling = np.array([[0.4], [-0.5]])
        theta = np.append(theta, 0.4)
    return basis, X, theta, scaling


@pytest.fixture(params=["lower", "upper", "both", "unbounded"])
def truncated(request):
    y = np.array([0.3, 0.7])
    lower = np.array([0.1, 0.5]) if request.param in ("lower", "both") else None
    upper = np.array([0.5, 0.9]) if request.param in ("upper", "both") else None
    if request.param == "unbounded":
        lower, upper = np.full(2, -np.inf), np.full(2, np.inf)
    return CensoredData(
        exact=y,
        lower=y,
        upper=y,
        trunc_lower=lower,
        trunc_upper=upper,
    )


@pytest.mark.parametrize(
    "evaluate",
    [log_likelihood, negative_log_likelihood, hessian, score_matrix, intercept_score],
)
@pytest.mark.parametrize("zero_weight", [False, True])
def test_direct_evaluation_rejects_truncation(
    problem, truncated, evaluate, zero_weight
):
    basis, X, theta, scaling = problem
    weights = np.array([1.0, 0.0]) if zero_weight else None
    if zero_weight:
        # Finite truncation bounds on zero-weight rows still reject.
        if truncated.trunc_lower is not None:
            truncated.trunc_lower[0] = -np.inf
        if truncated.trunc_upper is not None:
            truncated.trunc_upper[0] = np.inf
    with pytest.raises(
        NotImplementedError, match="[Ss]caling.*truncation|InteractionBasis.*truncation"
    ):
        evaluate(theta, basis, truncated, X, scaling=scaling, weights=weights)


def test_gradient_rejects_truncation(problem, truncated):
    basis, X, theta, scaling = problem
    with pytest.raises(NotImplementedError, match="truncation"):
        negative_log_likelihood(
            theta, basis, truncated, X, gradient=True, scaling=scaling
        )


@pytest.mark.parametrize(
    "censoring", [CensoringType.RIGHT, CensoringType.LEFT, CensoringType.INTERVAL]
)
@pytest.mark.parametrize(
    "evaluate",
    [log_likelihood, negative_log_likelihood, hessian, score_matrix, intercept_score],
)
def test_censored_scaling_rejects_truncation(censoring, evaluate):
    data = CensoredData(
        exact=np.full(2, np.nan),
        lower=np.array([0.3, 0.7])
        if censoring is not CensoringType.LEFT
        else np.full(2, -np.inf),
        upper=np.array([0.4, 0.8])
        if censoring is not CensoringType.RIGHT
        else np.full(2, np.inf),
        trunc_lower=None if censoring is CensoringType.LEFT else np.full(2, 0.1),
        trunc_upper=None if censoring is CensoringType.RIGHT else np.full(2, 0.9),
    )
    with pytest.raises(NotImplementedError, match="[Ss]caling.*truncation"):
        evaluate(
            np.array([-1.0, 1.0, 0.4]),
            BernsteinBasis(order=1, support=(0.1, 1.0)),
            data,
            censoring=censoring,
            scaling=np.ones((2, 1)),
        )


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
@pytest.mark.parametrize("route", ["optimize", "fit"])
def test_fit_rejects_before_solver_setup(
    problem, truncated, solver, route, monkeypatch
):
    basis, X, _, scaling = problem
    config = OptimizerConfig(solver=solver, random_state=0)

    def unexpected_setup(*args, **kwargs):
        pytest.fail("Unsupported truncation reached solver setup")

    monkeypatch.setattr("mltpy.optimizer._initial_theta", unexpected_setup)
    monkeypatch.setattr("mltpy.optimizer._optimize_interaction", unexpected_setup)
    with pytest.raises(NotImplementedError, match="truncation"):
        if route == "optimize":
            optimize(basis, truncated, X, config=config, scaling=scaling)
        else:
            model = ConditionalTransformationModel(
                basis=basis, scaling=scaling, optimizer_config=config
            )
            model.fit(truncated, X)


@pytest.mark.parametrize("wrapper", [BoxCox, Coxph, Colr, Lm, Survreg])
def test_inherited_wrapper_fit_rejects_truncation(problem, truncated, wrapper):
    basis, X, _, scaling = problem
    interacting = basis.x_basis if isinstance(basis, InteractionBasis) else None
    model = wrapper(support=(0.1, 1.0), interacting=interacting, scaling=scaling)
    with pytest.raises(NotImplementedError, match="truncation"):
        model.fit(truncated, X)


def test_untruncated_evaluation_remains_supported(problem):
    basis, X, theta, scaling = problem
    y = np.array([0.3, 0.7])
    data = CensoredData.from_exact(y)
    for evaluate in (log_likelihood, negative_log_likelihood, hessian, score_matrix):
        expected = evaluate(theta, basis, y, X, scaling=scaling)
        actual = evaluate(theta, basis, data, X, scaling=scaling)
        np.testing.assert_allclose(actual, expected)


def test_unscaled_shift_truncation_remains_supported(truncated):
    basis = BernsteinBasis(order=1, support=(0.1, 1.0))
    theta = np.array([-1.0, 1.0])
    ll = log_likelihood(theta, basis, truncated)
    nll, gradient = negative_log_likelihood(theta, basis, truncated, gradient=True)
    np.testing.assert_allclose(nll, -ll)
    np.testing.assert_allclose(
        score_matrix(theta, basis, truncated).sum(axis=0), -gradient
    )
    assert np.all(np.isfinite(hessian(theta, basis, truncated)))
