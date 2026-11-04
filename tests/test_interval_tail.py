"""F1/F8 acceptance against the independent, calibrated likelihood oracle."""

from __future__ import annotations

from typing import TypedDict, cast

import _likelihood_oracle as O
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from mltpy.basis import BernsteinBasis
from mltpy.likelihood import (
    BaseDistribution,
    _get_dist,
    _log_diff_ndtr,
    hessian,
    intercept_score,
    negative_log_likelihood,
    score_matrix,
)
from mltpy.variables import CensoredData, CensoringType


class LikelihoodArgs(TypedDict, total=False):
    X: O.Arr | None
    censoring: CensoringType
    base_distribution: BaseDistribution
    weights: O.Arr | None
    offset: O.Arr | None
    scaling: O.Arr | None


def latent(rng: np.random.Generator, link: str, n: int) -> O.Arr:
    """The mandatory corpus draws, including its initial uniform draw."""
    u = rng.uniform(size=n)
    if link == "normal":
        return rng.normal(size=n)
    if link == "logistic":
        return np.log(u) - np.log1p(-u)
    if link == "cauchy":
        return np.tan(np.pi * (u - 0.5))
    return np.log(-np.log1p(-u))


@pytest.mark.parametrize("a,b", [(-1.0, 1.0), (-1e-14, 2e-14), (-0.001, 0.002)])
def test_laplace_kink(a: float, b: float) -> None:
    # Integrate in unit coordinates so the quadrature tolerances remain
    # meaningful even when the probability itself is near machine epsilon.
    w = b - a
    integral = quad(
        lambda u: np.exp(-abs(a + w * u)) / 2,
        0,
        1,
        points=[-a / w],
        epsabs=0,
        epsrel=1e-13,
    )[0]
    assert_allclose(
        _log_diff_ndtr(np.array([a]), np.array([b]), _get_dist("laplace")),
        [np.log(w) + np.log(integral)],
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("link", O.LINKS)
def test_interval_grid(link: str) -> None:
    a: O.Arr
    widths: O.Arr
    a, widths = np.meshgrid(
        np.linspace(0.1 if link == "exponential" else -12, 12, 97),
        [1e-14, 1e-10, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 5, 10],
    )
    a, b = a.ravel(), (a + widths).ravel()
    # The GL reference is calibrated on smooth intervals; kink crossings have
    # their own independent quadrature checks below.
    if link == "laplace":
        keep = ~((a < 0) & (b > 0))
        a, b = a[keep], b[keep]
    assert_allclose(
        _log_diff_ndtr(a, b, _get_dist(link)),
        O.interval_reference(a, b, link),
        rtol=0,
        atol=1e-9,
    )


@pytest.mark.parametrize("link", O.LINKS)
def test_width_transition(link: str) -> None:
    a = np.repeat(np.linspace(0.1 if link == "exponential" else -12, 12, 97), 6)
    psi = np.abs(np.imag(O.logpdf(a + 1e-30j, link)) / 1e-30)
    width = np.tile([0.5, 0.99, 1, 1.01, 2, 10], 97) * 1e-4 / (1 + psi)
    b = a + width
    a, b = (
        np.tile(a, 3),
        np.concatenate([np.nextafter(b, a), b, np.nextafter(b, np.inf)]),
    )
    assert_allclose(
        _log_diff_ndtr(a, b, _get_dist(link)),
        O.interval_reference(a, b, link),
        rtol=0,
        atol=1e-9,
    )


def check_design(d: O.Design, theta: O.Arr, censoring: CensoringType) -> None:
    cd = CensoredData(
        exact=d.exact,
        lower=d.lower,
        upper=d.upper,
        trunc_lower=d.tl,
        trunc_upper=d.tu,
    )
    basis = BernsteinBasis(d.order, d.support)
    kwargs = LikelihoodArgs(
        X=d.X,
        censoring=censoring,
        base_distribution=cast(BaseDistribution, d.link),
        weights=d.weights,
        offset=d.offset,
        scaling=d.Xs,
    )
    result = negative_log_likelihood(theta, basis, cd, gradient=True, **kwargs)
    assert isinstance(result, tuple)
    value, grad = result
    assert negative_log_likelihood(theta, basis, cd, **kwargs) == value
    reference_g = O.grad_complex_step(lambda t: O.mean_nll(d, t), theta)
    reference_H = O.hess_cs_richardson(lambda t: O.mean_nll(d, t), theta)
    assert_allclose(value / d.W, O.mean_nll(d, theta), rtol=0, atol=1e-9)
    assert_allclose(grad / d.W, reference_g, rtol=1e-6, atol=1e-7)
    assert_allclose(
        hessian(theta, basis, cd, **kwargs) / d.W, reference_H, rtol=1e-5, atol=1e-6
    )
    scores = score_matrix(theta, basis, cd, **kwargs)
    assert_allclose(scores.sum(axis=0), -grad, rtol=1e-12, atol=1e-9)
    # A column of ones gives the independent common-shift derivative.
    if d.X is not None:
        assert_allclose(
            intercept_score(theta, basis, cd, **kwargs),
            scores[:, d.p],
            rtol=1e-12,
            atol=1e-9,
        )


@pytest.mark.parametrize(
    "link,theta",
    [
        ("normal", [5.0, 10.0, 0.3]),
        ("logistic", [15.0, 20.0, 0.3]),
        ("min_extreme_value", [3.0, 6.0, 0.3]),
    ],
)
@pytest.mark.parametrize("scaled", [False, True])
def test_upper_tail_derivatives(link: str, theta: list[float], scaled: bool) -> None:
    lo, hi = np.array([0.1, 0.3, 0.6]), np.array([0.2, 0.7, 0.9])
    d = O.Design(
        link,
        1,
        (0.0, 1.0),
        np.full(3, np.nan),
        lo,
        hi,
        X=np.ones((3, 1)),
        Xs=np.array([[-0.2], [0.1], [0.3]]) if scaled else None,
        offset=np.array([0.1, -0.1, 0.2]),
        weights=np.array([0.2, 2.0, 1.0]),
    )
    check_design(d, np.array(theta + ([0.2] if scaled else [])), CensoringType.INTERVAL)


@pytest.mark.parametrize("two_sided", [False, True])
def test_min_ev_truncation_derivatives(two_sided: bool) -> None:
    d = O.Design(
        "min_extreme_value",
        1,
        (0.0, 1.0),
        np.array([0.6, np.nan]),
        np.array([0.6, 0.7]),
        np.array([0.6, 0.9 if two_sided else np.inf]),
        X=np.ones((2, 1)),
        offset=np.array([0.1, -0.1]),
        weights=np.array([0.3, 2.0]),
        tl=np.array([0.1, 0.2]),
        tu=np.ones(2) if two_sided else None,
    )
    check_design(
        d,
        np.array([3.0, 7.0, 0.2]),
        CensoringType.INTERVAL if two_sided else CensoringType.RIGHT,
    )


@pytest.mark.parametrize("width", [1e-14, 1e-10, 1e-6])
def test_narrow_common_shift_derivatives(width: float) -> None:
    # An order-one transformation on the whole interval gives independent
    # exact limiting normal derivatives, including the common shift direction.
    lo, hi = np.array([0.0]), np.array([1.0])
    theta = np.array([2.0, 2.0 + width, 0.5])
    cd = CensoredData.interval_censored(lo, hi)
    basis = BernsteinBasis(1, (0.0, 1.0))
    X = np.ones((1, 1))
    w = theta[1] - theta[0]
    m = (theta[0] + theta[1]) / 2 + theta[2]
    jm = np.array([0.5, 0.5, 1.0])
    jw = np.array([-1.0, 1.0, 0.0]) / w
    result = negative_log_likelihood(
        theta, basis, cd, X=X, censoring=CensoringType.INTERVAL, gradient=True
    )
    assert isinstance(result, tuple)
    value, grad = result
    assert_allclose(grad, m * jm - jw, rtol=1e-12, atol=1e-10)
    assert_allclose(
        hessian(theta, basis, cd, X=X, censoring=CensoringType.INTERVAL),
        np.outer(jm, jm) + np.outer(jw, jw),
        rtol=1e-12,
        atol=1e-10,
    )
    assert_allclose(
        intercept_score(theta, basis, cd, X=X, censoring=CensoringType.INTERVAL),
        [-m],
        rtol=0,
        atol=1e-12,
    )
