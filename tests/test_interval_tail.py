"""F1/F8 acceptance against the independent, calibrated likelihood oracle."""

from __future__ import annotations

import contextlib
from typing import TypedDict, cast

import _likelihood_oracle as O
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.stats import chi2

from mltpy import (
    ConditionalTransformationModel,
    OptimizerConfig,
)
from mltpy.basis import BernsteinBasis
from mltpy.likelihood import (
    BaseDistribution,
    InfeasibleParameterError,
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


# Extreme-value intervals (min-EV orientation) where |log P| > 1e6 or the width
# is too large for decimal's default exponent range (#283).  Expected values are
# -exp(lo) (bc, 60 digits; the upper tail is negligible) or, in the light tail,
# hi + log(1 - exp(lo - hi)).
WIDE_EV = [
    (14.0, 2e6, -1202604.2841647768),
    (14.0, 3e6, -1202604.2841647768),
    (14.0, 1e300, -1202604.2841647768),
    (14.0, 1.7e308, -1202604.2841647768),
    (13.875, 3e6, -1061294.5558103801),
    (700.0, 3e6, -1.0142320547350045e304),
    (-5.0, 3e6, -0.006737946999085467),
    (-3e6, 14.0, 0.0),
    (-1.7e308, 14.0, 0.0),
    (-1000002.0, -1000001.0, -1000001.4586751454),
    (-3e6, -2e6, -2e6),
    (-1e308, -2e6, -2e6),
    (-1.1e300, -1e300, -1e300),
]


@pytest.mark.parametrize("lo,hi,expected", WIDE_EV)
def test_extreme_value_interval_at_any_width(
    lo: float, hi: float, expected: float
) -> None:
    for link, a, b in (("min_extreme_value", lo, hi), ("max_extreme_value", -hi, -lo)):
        aa, bb = np.array([a]), np.array([b])
        got = _log_diff_ndtr(aa, bb, _get_dist(link))
        assert_allclose(got, [expected], rtol=4e-16, atol=0)
        assert_allclose(got, O.interval_reference(aa, bb, link), rtol=4e-16, atol=0)


@pytest.mark.parametrize("link", ["min_extreme_value", "max_extreme_value"])
def test_extreme_value_interval_grid(link: str) -> None:
    """Every pair of endpoints from the whole float64 range."""
    tail = np.concatenate([np.geomspace(1e-3, 800.0, 40), np.geomspace(1e3, 8e307, 60)])
    ends = np.concatenate([-tail[::-1], [0.0], tail])
    i, j = np.triu_indices(len(ends), k=1)
    a, b = ends[i], ends[j]
    reference = O.interval_reference(a, b, link)
    got = _log_diff_ndtr(a, b, _get_dist(link))
    assert_allclose(got, reference, rtol=1e-13, atol=1e-12)
    # One value at a time gives the same result.
    k = np.arange(0, len(a), 97)
    single = [_log_diff_ndtr(a[m : m + 1], b[m : m + 1], _get_dist(link)) for m in k]
    np.testing.assert_array_equal(np.concatenate(single), got[k])


@pytest.mark.parametrize("width", [1e-9, 1e-3, 1.0, 1e3])
def test_extreme_value_light_tail(width: float) -> None:
    """log P passes -1e6 smoothly where P itself is about exp(hi)."""
    hi = -np.array([9.9e5, 1e6, 1.1e6, 1e7])
    lo = hi - width
    expected = hi + np.log(-np.expm1(lo - hi))
    assert_allclose(_log_diff_ndtr(lo, hi, _get_dist("min_extreme_value")), expected)
    assert_allclose(_log_diff_ndtr(-hi, -lo, _get_dist("max_extreme_value")), expected)


def test_extreme_value_value_outside_float64() -> None:
    """-exp(lo) below float64's range stays the explicit nonfinite likelihood."""
    basis = BernsteinBasis(1, (0.0, 1.0))
    cd = CensoredData.interval_censored(np.array([0.0]), np.array([1.0]))
    for link, theta in (
        ("min_extreme_value", [710.0, 3e6]),
        ("max_extreme_value", [-3e6, -710.0]),
    ):
        a, b = np.array(theta[:1]), np.array(theta[1:])
        assert _log_diff_ndtr(a, b, _get_dist(link))[0] == -np.inf
        with pytest.raises(InfeasibleParameterError):
            negative_log_likelihood(
                np.array(theta),
                basis,
                cd,
                censoring=CensoringType.INTERVAL,
                base_distribution=cast(BaseDistribution, link),
            )


@pytest.mark.parametrize(
    "link,theta",
    [
        ("min_extreme_value", [14.0, 3e6]),
        ("max_extreme_value", [-3e6, -14.0]),
        ("min_extreme_value", [-1000002.0, -1000001.0]),
        ("max_extreme_value", [1000001.0, 1000002.0]),
    ],
)
def test_extreme_value_derivatives_at_extreme_points(
    link: str, theta: list[float]
) -> None:
    """Value, gradient and Hessian agree at points that raised or gave -inf."""
    basis = BernsteinBasis(1, (0.0, 1.0))
    cd = CensoredData.interval_censored(np.array([0.0]), np.array([1.0]))
    kwargs = LikelihoodArgs(
        censoring=CensoringType.INTERVAL,
        base_distribution=cast(BaseDistribution, link),
    )
    t = np.array(theta)
    result = negative_log_likelihood(t, basis, cd, gradient=True, **kwargs)
    assert isinstance(result, tuple)
    value, grad = result
    # Textbook derivatives of -log P in the min-EV orientation (lo, hi).
    lo, hi = t if link == "min_extreme_value" else -t[::-1]
    if lo > 0:
        g, H = np.array([np.exp(lo), 0.0]), np.diag([np.exp(lo), 0.0])
        expected = np.exp(lo)
    else:
        r = 1 / np.expm1(hi - lo)
        g = np.array([r, -1 - r])
        H = r * (1 + r) * np.array([[1.0, -1.0], [-1.0, 1.0]])
        expected = -(hi + np.log(-np.expm1(lo - hi)))
    if link == "max_extreme_value":
        g, H = -g[::-1], H[::-1, ::-1]
    assert_allclose(value, expected, rtol=1e-15)
    assert_allclose(grad, g, rtol=1e-9, atol=1e-9)
    assert_allclose(hessian(t, basis, cd, **kwargs), H, rtol=1e-9, atol=1e-9)


def gumbel_interval_fit(
    seed: list[int], margin: float, reflect: bool
) -> ConditionalTransformationModel:
    """40 max-EV intervals, or the same likelihood reflected to min-EV."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(40, 1))
    y = 0.5 * x[:, 0] + rng.gumbel(size=40)
    sup = (float(y.min() - 1), float(y.max() + 1))
    w = rng.uniform(0.01, 0.5, size=40)
    lower, upper = np.maximum(y - w, sup[0] + 1e-9), np.minimum(y + w, sup[1] - margin)
    if reflect:
        lower, upper, sup = -upper, -lower, (-sup[1], -sup[0])
    return ConditionalTransformationModel(
        BernsteinBasis(order=4, support=sup),
        base_distribution="min_extreme_value" if reflect else "max_extreme_value",
        censoring=CensoringType.INTERVAL,
        optimizer_config=OptimizerConfig(random_state=0),
    ).fit(CensoredData(exact=np.full(40, np.nan), lower=lower, upper=upper), X=x)


@pytest.mark.parametrize(
    "seed,margin,reflect,parm,expected",
    [
        # The reflected fit never overflowed; it gives this interval, negated.
        ([40, 4, 2], 1e-9, False, 4, [3.19276504, 12.16518379]),
        # trust-constr never overflowed on the mirror image of this one.
        ([1, 3, 2], 0.0, True, 0, [-18.2273929, -3.0571145]),
    ],
)
def test_profile_confint_with_wide_trial_points(
    seed: list[int], margin: float, reflect: bool, parm: int, expected: list[float]
) -> None:
    """Refits whose trial intervals are wider than 2.3e6 complete (#283)."""
    model = gumbel_interval_fit(seed, margin, reflect)
    interval = model.confint(type="profile", parm=[parm])[0]
    assert_allclose(interval, expected, rtol=1e-5)
    assert model.result_ is not None
    for end in interval:
        ll = model._profile_loglik_at(parm, float(end))
        drop = 2 * (model.result_.log_likelihood - ll)
        assert_allclose(drop, chi2.ppf(0.95, 1), atol=1e-4)


def test_issue_283_call_raises_no_decimal_error() -> None:
    """The reported call; a refit without a solution may still be reported."""
    model = gumbel_interval_fit([1, 3, 2], 0.0, False)
    with contextlib.suppress(RuntimeError):
        model.confint(type="profile", parm=[4])
