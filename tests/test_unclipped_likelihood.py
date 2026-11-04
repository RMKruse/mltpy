"""Evaluation-domain contract (#194), through the public likelihood seams."""

from dataclasses import replace
from typing import cast

import _likelihood_oracle as O
import numpy as np
import pytest
from numpy.testing import assert_allclose
from test_interval_tail import LikelihoodArgs

from mltpy import MLT, Polr
from mltpy.basis import BernsteinBasis
from mltpy.likelihood import (
    BaseDistribution,
    InfeasibleParameterError,
    hessian,
    intercept_score,
    negative_log_likelihood,
    score_matrix,
)
from mltpy.variables import CensoredData, CensoringType


@pytest.mark.parametrize("link", O.LINKS)
@pytest.mark.parametrize("tail", [-100.0, -40.0, -30.0, 30.0, 40.0, 100.0])
@pytest.mark.parametrize("mode", ["exact", "right", "left", "interval"])
@pytest.mark.parametrize("variant", ["shift", "scaled", "truncated"])
def test_unclipped_oracle(link: str, tail: float, mode: str, variant: str) -> None:
    if link == "exponential" and tail < 0:
        pytest.skip("Outside exponential support; rejection is checked separately")
    y = np.array([0.4, 0.6])
    lo, hi = y.copy(), y.copy()
    if mode == "right":
        hi[:] = np.inf
    elif mode == "left":
        lo[:] = -np.inf
    elif mode == "interval":
        lo, hi = y - 0.1, y + 0.1
    d = O.Design(
        link,
        1,
        (0.0, 1.0),
        y if mode == "exact" else np.full(2, np.nan),
        lo,
        hi,
        X=np.ones((2, 1)),
        Xs=np.array([[-0.2], [0.3]]) if variant == "scaled" else None,
        offset=np.array([0.1, -0.1]),
        weights=np.array([0.3, 2.0]),
        tl=np.zeros(2) if variant == "truncated" and mode != "left" else None,
        tu=np.ones(2) if variant == "truncated" and mode != "right" else None,
    )
    theta = np.array(
        [tail - 0.5, tail + 0.5, 0.2] + ([0.1] if d.Xs is not None else [])
    )
    cd = CensoredData(d.exact, d.lower, d.upper, d.tl, d.tu)
    basis = BernsteinBasis(d.order, d.support)
    kwargs = LikelihoodArgs(
        X=d.X,
        censoring=CensoringType[mode.upper() if mode != "exact" else "NONE"],
        base_distribution=cast(BaseDistribution, link),
        weights=d.weights,
        offset=d.offset,
        scaling=d.Xs,
    )

    def fun(t: O.CArr) -> O.Scalar:
        return O.mean_nll(d, t)

    gfun = O.grad_complex_step if link in O.ANALYTIC else O.grad_richardson
    expected_g = gfun(fun, theta)
    expected_H = (
        O.hess_cs_richardson(fun, theta)
        if link in O.ANALYTIC
        else O.hess_richardson_of_grad(lambda t: gfun(fun, t), theta, h=1e-2)
    )
    result = negative_log_likelihood(theta, basis, cd, gradient=True, **kwargs)
    assert isinstance(result, tuple)
    value, grad = result
    assert negative_log_likelihood(theta, basis, cd, **kwargs) == value
    # At EV log-probabilities of order exp(100), an ulp exceeds 1e-9.
    assert_allclose(value / d.W, fun(theta), rtol=5e-14, atol=1e-9)
    assert_allclose(grad / d.W, expected_g, rtol=1e-6, atol=1e-7)
    assert_allclose(
        hessian(theta, basis, cd, **kwargs) / d.W, expected_H, rtol=1e-5, atol=1e-6
    )
    scores = score_matrix(theta, basis, cd, **kwargs)
    for i in range(d.n):
        # A one-row weight vector observes the oracle's row derivative.
        row = replace(d, weights=np.eye(d.n)[i])
        expected = -gfun(lambda t: O.mean_nll(row, t), theta) * d.weights[i]
        assert_allclose(scores[i], expected, rtol=1e-6, atol=1e-7)
    assert_allclose(scores.sum(axis=0), -grad, rtol=1e-12, atol=1e-9)
    assert_allclose(
        intercept_score(theta, basis, cd, **kwargs),
        scores[:, d.p],
        rtol=1e-12,
        atol=1e-9,
    )


def test_retained_logistic_ray() -> None:
    y = np.random.default_rng(0).uniform(0.05, 0.95, 50)
    basis = BernsteinBasis(3, (0.0, 1.0))
    d = O.Design("logistic", 3, (0.0, 1.0), y, y, y)
    values = []
    for c in (1.0, 10.0, 100.0, 1e4, 1e8, 1e12):
        theta = c * np.array([-2.0, -0.5, 0.5, 2.0])
        value = negative_log_likelihood(theta, basis, y, base_distribution="logistic")
        assert_allclose(value, d.W * O.mean_nll(d, theta), rtol=1e-14, atol=1e-9)
        values.append(value)
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize(
    "link,offset,mode,expected",
    [
        ("min_extreme_value", -1000.0, "left", 999.5),
        ("max_extreme_value", 1000.0, "right", 1000.5),
        ("cauchy", 1e200, "exact", np.log(np.pi) + 400 * np.log(10)),
        ("cauchy", 1e200, "right", np.log(np.pi) + 200 * np.log(10)),
        ("cauchy", -1e200, "left", np.log(np.pi) + 200 * np.log(10)),
    ],
)
def test_representable_extreme_tails(
    link: BaseDistribution, offset: float, mode: str, expected: float
) -> None:
    y = np.array([0.5])
    cd = (
        CensoredData.from_exact(y)
        if mode == "exact"
        else CensoredData(
            np.array([np.nan]),
            np.array([-np.inf]) if mode == "left" else y,
            np.array([np.inf]) if mode == "right" else y,
        )
    )
    value = negative_log_likelihood(
        np.array([0.0, 1.0]),
        BernsteinBasis(1, (0.0, 1.0)),
        cd,
        censoring=CensoringType.INTERVAL,
        base_distribution=link,
        offset=np.array([offset]),
    )
    assert_allclose(value, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("lo,hi", [(-1000.0, -999.0), (-1000.0, 1.0)])
def test_ev_intervals_beyond_exp_range(lo: float, hi: float) -> None:
    # min-EV F(h) ~ exp(h) in the lower tail; reflecting gives max-EV.
    for link, theta in (
        ("min_extreme_value", [lo, hi]),
        ("max_extreme_value", [-hi, -lo]),
    ):
        value = negative_log_likelihood(
            np.array(theta),
            BernsteinBasis(1, (0.0, 1.0)),
            CensoredData.interval_censored(np.array([0.0]), np.array([1.0])),
            censoring=CensoringType.INTERVAL,
            base_distribution=cast(BaseDistribution, link),
        )
        expected = (
            -hi - np.log(-np.expm1(lo - hi))
            if hi < -40
            else -np.log(-np.expm1(-np.exp(hi)))
        )
        assert_allclose(value, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("gradient", [False, True])
def test_nonfinite_transform_and_zero_probability_reject(gradient: bool) -> None:
    basis = BernsteinBasis(1, (0.0, 1.0))
    right = CensoredData.right_censored(np.array([0.5]), np.array([True]))
    # Overflow toward the high-probability side must not become log P = 0.
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(InfeasibleParameterError):
            negative_log_likelihood(
                np.array([-2.0, -1.0, 2000.0]),
                basis,
                right,
                censoring=CensoringType.RIGHT,
                scaling=np.ones((1, 1)),
                gradient=gradient,
            )
    with pytest.raises(InfeasibleParameterError):
        negative_log_likelihood(
            np.array([-2.0, -1.0]),
            basis,
            CensoredData.left_censored(np.array([0.5]), np.array([True])),
            censoring=CensoringType.LEFT,
            base_distribution="exponential",
            gradient=gradient,
        )


@pytest.mark.parametrize("link", ["normal", "logistic", "min_extreme_value"])
def test_polr_unclipped_probabilities(link: str) -> None:
    model = Polr(distribution=link).fit(np.tile([1, 2, 3], 10))
    model.theta_ = np.array([0.0, 1.0])
    for offset in [-100.0, -40.0, -30.0, 30.0, 40.0, 100.0]:
        d = O.OrdinalDesign(link, 3, np.array([1, 2, 3]), offset=np.full(3, offset))
        expected = np.exp(d.rows(model.theta_))
        assert_allclose(
            model.predict_proba(offset=np.array([offset]))[0],
            expected,
            rtol=1e-12,
            atol=0,
        )


def test_extreme_value_prediction_hazard() -> None:
    y = np.linspace(0.1, 0.9, 20)
    model = MLT(order=1, support=(0.0, 1.0), base_distribution="min_extreme_value").fit(
        y
    )
    model.theta_ = np.array([99.5, 100.5])
    assert_allclose(model.predict(np.array([0.5]), what="loghazard"), [100.0])
    assert_allclose(model.predict(np.array([0.5]), what="hazard"), [np.exp(100)])


@pytest.mark.parametrize("link", ["normal", "logistic", "min_extreme_value"])
def test_prediction_logcumhazard_underflow(link: BaseDistribution) -> None:
    model = MLT(order=1, support=(0.0, 1.0), base_distribution=link).fit(
        np.linspace(0.1, 0.9, 20)
    )
    model.theta_ = np.array([-1000.5, -999.5])
    expected = (
        float(O.logcdf(np.array([-1000.0]), "normal")[0])
        if link == "normal"
        else -1000.0
    )
    assert_allclose(model.predict(np.array([0.5]), what="logcumhazard"), [expected])


@pytest.mark.parametrize("tail", [1e4, 1e8, 1e10])
@pytest.mark.parametrize("side", ["right", "left", "interval"])
def test_normal_far_tail_derivatives(tail: float, side: str) -> None:
    basis = BernsteinBasis(1, (0.0, 1.0))
    if side == "left":
        cd = CensoredData.left_censored(np.array([0.5]), np.array([True]))
        offset = -tail - 0.5
        sign = -1
    elif side == "right":
        cd = CensoredData.right_censored(np.array([0.5]), np.array([True]))
        offset = tail - 0.5
        sign = 1
    else:
        cd = CensoredData.interval_censored(np.array([0.5]), np.array([0.9]))
        offset = tail - 0.5
        sign = 1
    kwargs = LikelihoodArgs(
        censoring=CensoringType[side.upper()], offset=np.array([offset])
    )
    theta = np.array([0.0, 1.0])
    value, grad = negative_log_likelihood(theta, basis, cd, gradient=True, **kwargs)
    # Mills ratio = h + 1/h + O(h^-3), curvature = 1 - 1/h² + O(h^-4).
    expected_g = sign * 0.5 * (tail + 1 / tail)
    expected_H = np.full((2, 2), 0.25 * (1 - 1 / tail**2))
    assert np.isfinite(value)
    assert_allclose(grad, [expected_g, expected_g], rtol=1e-12)
    assert_allclose(hessian(theta, basis, cd, **kwargs), expected_H, rtol=1e-10)
    assert_allclose(score_matrix(theta, basis, cd, **kwargs), [-grad], rtol=1e-12)
    assert_allclose(
        intercept_score(theta, basis, cd, **kwargs), [2 * -expected_g], rtol=1e-12
    )


@pytest.mark.parametrize("bounds", [(0.2, np.inf), (-np.inf, 0.8), (0.2, 0.8)])
def test_interval_intercept_score_rejects_overflow(bounds: tuple[float, float]) -> None:
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(InfeasibleParameterError):
            intercept_score(
                np.array([-2.0, -1.0, 2000.0]),
                BernsteinBasis(1, (0.0, 1.0)),
                CensoredData.interval_censored(
                    np.array([bounds[0]]), np.array([bounds[1]])
                ),
                censoring=CensoringType.INTERVAL,
                scaling=np.ones((1, 1)),
            )
