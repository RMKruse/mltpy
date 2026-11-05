"""Declared censoring accounts for every row, including zero-weight rows."""

from functools import partial
from typing import cast

import _likelihood_oracle as O
import numpy as np
import pytest
from numpy.testing import assert_allclose

from mltpy import MLT, BoxCox, Colr, Coxph, Lehmann, Lm, Survreg
from mltpy.basis import BernsteinBasis
from mltpy.likelihood import (
    BaseDistribution,
    hessian,
    intercept_score,
    log_likelihood,
    negative_log_likelihood,
    score_matrix,
)
from mltpy.optimizer import OptimizerConfig, optimize
from mltpy.variables import CensoredData, CensoringType

EVALUATORS = [
    log_likelihood,
    negative_log_likelihood,
    partial(negative_log_likelihood, gradient=True),
    hessian,
    score_matrix,
    intercept_score,
]
COMPATIBLE = {
    CensoringType.NONE: {"exact"},
    CensoringType.RIGHT: {"exact", "right"},
    CensoringType.LEFT: {"exact", "left"},
    CensoringType.INTERVAL: {"exact", "right", "left", "interval", "mixed"},
}


def data(pattern: str) -> CensoredData:
    # Each single-pattern case also contains an explicitly exact row.
    rows = (
        [0, 1, 2, 3]
        if pattern == "mixed"
        else {"exact": [0], "right": [0, 1], "left": [0, 2], "interval": [0, 3]}[
            pattern
        ]
    )
    return CensoredData(
        np.array([0.3, np.nan, np.nan, np.nan])[rows],
        np.array([0.3, 0.4, -np.inf, 0.5])[rows],
        np.array([0.3, np.inf, 0.6, 0.7])[rows],
    )


@pytest.mark.parametrize("evaluate", EVALUATORS)
@pytest.mark.parametrize("declaration", CensoringType)
@pytest.mark.parametrize("pattern", ["exact", "right", "left", "interval", "mixed"])
@pytest.mark.parametrize("weight_mode", ["none", "positive", "zero"])
def test_direct_declaration_contract(evaluate, declaration, pattern, weight_mode):
    cd = data(pattern)
    weights = None if weight_mode == "none" else np.ones(cd.n)
    if weight_mode == "zero" and cd.n > 1:
        weights[1:] = 0.0
    args = (np.array([0.1, 1.1]), BernsteinBasis(1, (0.1, 1.0)), cd)
    if pattern not in COMPATIBLE[declaration]:
        with pytest.raises(
            ValueError, match=f"incompatible.*censoring={declaration.name}"
        ):
            evaluate(*args, censoring=declaration, weights=weights)
    else:
        expected = evaluate(*args, censoring=CensoringType.INTERVAL, weights=weights)
        actual = evaluate(*args, censoring=declaration, weights=weights)
        if isinstance(actual, tuple):
            assert_allclose(actual[0], expected[0])
            assert_allclose(actual[1], expected[1])
        else:
            assert_allclose(actual, expected)


@pytest.mark.parametrize("link", O.LINKS)
@pytest.mark.parametrize(
    "declaration,pattern",
    [
        (declaration, pattern)
        for declaration, patterns in COMPATIBLE.items()
        for pattern in sorted(patterns)
    ],
)
def test_compatible_likelihood_matches_oracle(link, declaration, pattern):
    cd = data(pattern)
    theta = np.array([0.1, 1.1, 0.2])
    design = O.Design(
        link,
        1,
        (0.1, 1.0),
        cd.exact,
        cd.lower,
        cd.upper,
        X=np.ones((cd.n, 1)),
        offset=np.full(cd.n, 0.1),
        weights=np.linspace(0.5, 2.0, cd.n),
    )
    actual = log_likelihood(
        theta,
        BernsteinBasis(1, design.support),
        cd,
        X=design.X,
        censoring=declaration,
        base_distribution=cast(BaseDistribution, link),
        weights=design.weights,
        offset=design.offset,
    )
    assert_allclose(actual / design.W, -O.mean_nll(design, theta), rtol=0, atol=1e-9)


@pytest.mark.parametrize("evaluate", EVALUATORS)
@pytest.mark.parametrize("declaration", CensoringType)
def test_plain_arrays_remain_exact(evaluate, declaration):
    args = (np.array([0.1, 1.1]), BernsteinBasis(1, (0.1, 1.0)))
    y = np.array([0.3, 0.6])
    expected = evaluate(*args, CensoredData.from_exact(y))
    actual = evaluate(*args, y, censoring=declaration)
    if isinstance(actual, tuple):
        assert_allclose(actual[0], expected[0])
        assert_allclose(actual[1], expected[1])
    else:
        assert_allclose(actual, expected)


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
@pytest.mark.parametrize(
    "declaration", [CensoringType.NONE, CensoringType.RIGHT, CensoringType.LEFT]
)
def test_reject_before_solver_dispatch(monkeypatch, solver, declaration):
    def unexpected(*args, **kwargs):
        pytest.fail("Incompatible data reached a solver")

    monkeypatch.setattr("mltpy.optimizer._optimize_auglag", unexpected)
    monkeypatch.setattr("mltpy.optimizer._optimize_scipy", unexpected)
    config = OptimizerConfig(solver=solver)
    cd = data("mixed")
    weights = np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match=f"incompatible.*censoring={declaration.name}"):
        optimize(
            BernsteinBasis(1, (0.1, 1.0)),
            cd,
            censoring=declaration,
            config=config,
            weights=weights,
        )
    with pytest.raises(ValueError, match=f"incompatible.*censoring={declaration.name}"):
        MLT(
            order=1, support=(0.1, 1.0), censoring=declaration, optimizer_config=config
        ).fit(cd, weights=weights)


@pytest.mark.parametrize("wrapper", [BoxCox, Colr, Coxph, Lehmann, Lm, Survreg])
def test_inherited_wrapper_rejects_mismatch(wrapper):
    model = wrapper(support=(0.1, 1.0))
    with pytest.raises(
        ValueError, match=f"incompatible.*censoring={model.censoring.name}"
    ):
        model.fit(data("mixed"), weights=np.array([1.0, 0.0, 0.0, 0.0]))


def test_zero_width_censored_encoding_rejected():
    with pytest.raises(ValueError, match="positive width"):
        CensoredData(
            np.array([0.3, np.nan]), np.array([0.3, 0.6]), np.array([0.3, 0.6])
        )


@pytest.mark.parametrize("evaluate", EVALUATORS)
@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_mutated_zero_width_rejected_before_masking(evaluate, weight):
    cd = data("interval")
    cd.upper[1] = cd.lower[1]
    with pytest.raises(ValueError, match="incompatible.*censoring=INTERVAL"):
        evaluate(
            np.array([0.1, 1.1]),
            BernsteinBasis(1, (0.1, 1.0)),
            cd,
            censoring=CensoringType.INTERVAL,
            weights=np.array([1.0, weight]),
        )


def test_narrow_interval_and_explicit_exact_match_oracle():
    cd = CensoredData(
        np.array([0.3, np.nan]),
        np.array([0.3, 0.5]),
        np.array([0.3, np.nextafter(0.5, np.inf)]),
    )
    theta = np.array([0.0, 1.0])
    actual = log_likelihood(
        theta, BernsteinBasis(1, (0.0, 1.0)), cd, censoring=CensoringType.INTERVAL
    )
    expected = O.logpdf(np.array([0.3, 0.5]), "normal").sum() + np.log(
        cd.upper[1] - cd.lower[1]
    )
    assert_allclose(actual, expected, rtol=0, atol=1e-12)
