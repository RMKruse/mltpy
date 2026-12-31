"""Right-censored quantile inversion on R's ``qmlt`` grid (issue #301).

One routine inverts every right-censored shift fit without scaling, ``Survreg``
included.  The grid is R's ``mkgrid``: 50 points from the survival lower bound
0 to ``b``, with ``F = 0`` at ``y = 0`` (R's ``h(0) = −Inf``).  ``h_0`` comes
from the response basis on ``[a, b]`` and, on ``(0, a)``, from R's linear
extrapolation in the basis's own coordinate (``y`` for ``BernsteinBasis``,
``log y`` for ``LogBernsteinBasis``).

The R references (``reference/generate_reference.R``, block "Right-censored
quantile grid") hold ``predict(type = "trafo")`` on that grid and
``predict(type = "quantile")`` for a ``Coxph`` (order 6, 8 grid points in
``(0, a)``) and a Weibull ``Survreg`` (order 1, 2 grid points in ``(0, a)``).
Both models are evaluated at R's coefficients, so the comparison does not
depend on where either optimiser stopped.

The grid is inverted as R's ``mlt:::.invf`` does (#303): a Hyman spline
through the grid (``mltpy._spline``), then R's ``approx`` of the swapped
pairs, with tied spline values merged by the mean of their ``q``.  The
``hyman_qmlt_*`` references (``reference/generate_hyman_reference.R``) cover
``p`` from 0.01 to 0.99.
"""

from __future__ import annotations

import inspect
import pathlib
import warnings

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.special import comb

import mltpy.tram
from mltpy._spline import hyman_spline, r_seq
from mltpy._transformation import fitted_transformation
from mltpy.basis import BernsteinBasis, LogBernsteinBasis, OrdinalBasis
from mltpy.likelihood import InfeasibleParameterError, _get_dist
from mltpy.model import (
    _QMLT_GRID_POINTS,
    ConditionalTransformationModel,
    _invert_shift_groups,
    _qmlt_grid_baseline,
    _qmlt_grid_cdf,
    _qmlt_inverse_curve,
)
from mltpy.tram import Coxph, Survreg
from mltpy.variables import CensoredData

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"

_SATURATION_MESSAGE = (
    "predict(what='quantile'): probability target lies outside "
    "the finite R-style inversion grid at one or more points; "
    "returning boundary-saturated quantiles."
)


def _load(tag: str) -> dict[str, NDArray[np.float64]]:
    keys = (
        "y",
        "event",
        "x",
        "support",
        "theta",
        "newdata_x",
        "q",
        "trafo",
        "prob",
        "quantile",
    )
    ref = {k: np.loadtxt(REF_DIR / f"predict_grid_{tag}_{k}.txt") for k in keys}
    m = ref["newdata_x"].size
    ref["trafo"] = ref["trafo"].reshape(m, _QMLT_GRID_POINTS)
    ref["quantile"] = ref["quantile"].reshape(m, ref["prob"].size)
    return ref


def _coxph_at_r_theta(ref: dict[str, NDArray[np.float64]]) -> Coxph:
    """``Coxph(order=6)`` with R's ``coef(as.mlt(fit))``: same layout and sign."""
    cd = CensoredData.right_censored(ref["y"], ref["event"] == 0)
    a, b = ref["support"]
    model = Coxph(support=(float(a), float(b)), order=6).fit(cd, X=ref["x"][:, None])
    model.theta_ = ref["theta"].copy()
    return model


def _survreg_at_r_theta(ref: dict[str, NDArray[np.float64]]) -> Survreg:
    """``Survreg(order=1)`` with R's ``c₀ + c₁·log y`` and ``h − x·β_R`` mapped."""
    cd = CensoredData.right_censored(ref["y"], ref["event"] == 0)
    a, b = ref["support"]
    model = Survreg(support=(float(a), float(b)), order=1).fit(cd, X=ref["x"][:, None])
    c0, c1, beta_r = ref["theta"]
    model.theta_ = np.array(
        [c0 + c1 * np.log(a), c0 + c1 * np.log(b), -beta_r], dtype=np.float64
    )
    return model


_BUILDERS = {"coxph": _coxph_at_r_theta, "survreg": _survreg_at_r_theta}


@pytest.fixture(scope="module", params=["coxph", "survreg"])
def at_r_theta(
    request: pytest.FixtureRequest,
) -> tuple[ConditionalTransformationModel, dict[str, NDArray[np.float64]]]:
    ref = _load(request.param)
    return _BUILDERS[request.param](ref), ref


class TestGridTrafoMatchesR:
    def test_grid_is_r_mkgrid(self, at_r_theta):
        model, ref = at_r_theta
        q, _ = _qmlt_grid_baseline(model._shift_transformation())
        assert q[0] == 0.0
        assert q[-1] == ref["support"][1]
        np.testing.assert_allclose(q, ref["q"], rtol=1e-6, atol=1e-10)

    def test_trafo_matches_r_at_every_positive_grid_point(self, at_r_theta):
        model, ref = at_r_theta
        beta = model.theta_[-1]
        q, h0 = _qmlt_grid_baseline(model._shift_transformation())
        a = ref["support"][0]
        assert np.count_nonzero((q > 0) & (q < a)) >= 2
        h = h0[None, 1:] + ref["newdata_x"][:, None] * beta
        np.testing.assert_allclose(h, ref["trafo"][:, 1:], rtol=1e-6, atol=1e-10)

    def test_zero_gets_minus_inf_and_zero_cdf(self, at_r_theta):
        model, ref = at_r_theta
        _, h0 = _qmlt_grid_baseline(model._shift_transformation())
        assert h0[0] == -np.inf
        assert np.all(ref["trafo"][:, 0] == -np.inf)
        dist = _get_dist(model.base_distribution)
        for s in (-3.0, 0.0, 2.5):
            cdf = _qmlt_grid_cdf(h0 + s, dist)
            assert cdf[0] == 0.0
            assert np.all(np.isfinite(cdf))
            assert np.all(np.diff(cdf) >= 0.0)


class TestQuantilesMatchR:
    def test_quantiles_match_r(self, at_r_theta):
        model, ref = at_r_theta
        probs = ref["prob"]
        got = np.vstack(
            [
                model.predict(
                    probs, X_new=np.full((probs.size, 1), xv), what="quantile"
                )
                for xv in ref["newdata_x"]
            ]
        )
        np.testing.assert_allclose(got, ref["quantile"], rtol=1e-6, atol=1e-10)

    def test_some_reference_quantiles_lie_below_a(self, at_r_theta):
        _, ref = at_r_theta
        assert np.any(ref["quantile"] < ref["support"][0])


class TestBasisValuesInsideSupport:
    def test_matches_inline_bernstein_formula(self):
        """On ``[a, b]`` the basis gives the old inline values (rtol 1e-12)."""
        model = _coxph_at_r_theta(_load("coxph"))
        a, b = model.basis.support
        k = model.basis.order
        theta_b = model.theta_[:-1]
        q, h0 = _qmlt_grid_baseline(model._shift_transformation())
        inside = q >= a
        # y = 0 and the 8 grid points in (0, a) lie outside the support.
        assert np.count_nonzero(inside) == _QMLT_GRID_POINTS - 9
        i_arr = np.arange(k + 1, dtype=float)
        t = (q[inside] - a) / (b - a)
        inline = (t[:, None] ** i_arr * (1.0 - t)[:, None] ** (k - i_arr)) @ (
            comb(k, i_arr, exact=False) * theta_b
        )
        np.testing.assert_allclose(h0[inside], inline, rtol=1e-12, atol=0.0)

    @pytest.mark.parametrize("log_basis", [False, True])
    def test_extrapolation_is_linear_in_basis_coordinate(self, log_basis):
        a, b = 2.0, 20.0
        theta_b = np.array([-3.0, -1.0, 0.5, 2.0])
        basis = (
            LogBernsteinBasis(order=3, support=(a, b))
            if log_basis
            else BernsteinBasis(order=3, support=(a, b))
        )
        q, h0 = _qmlt_grid_baseline(fitted_transformation(basis, theta_b, None))
        B_a, dB_a = basis.evaluate_with_derivative(np.array([a]))
        h_a, dh_a = float(B_a[0] @ theta_b), float(dB_a[0] @ theta_b)
        below = (q > 0) & (q < a)
        assert np.count_nonzero(below) == 4
        expected = (
            h_a + a * dh_a * (np.log(q[below]) - np.log(a))
            if log_basis
            else h_a + dh_a * (q[below] - a)
        )
        np.testing.assert_allclose(h0[below], expected, rtol=1e-12, atol=1e-12)

    def test_unsupported_response_basis_raises(self):
        with pytest.raises(TypeError, match="basis"):
            _qmlt_grid_baseline(
                fitted_transformation(OrdinalBasis(K=3), np.array([0.0, 1.0]), None)
            )


class TestEdgeCases:
    @pytest.fixture(scope="class")
    @classmethod
    def coxph(cls) -> Coxph:
        return _coxph_at_r_theta(_load("coxph"))

    def test_empty_probs(self, coxph):
        out = coxph.predict(np.empty(0), X_new=np.empty((0, 1)), what="quantile")
        assert out.shape == (0,)
        assert out.dtype == np.float64

    def test_one_probability(self, coxph):
        ref = _load("coxph")
        out = coxph.predict(np.array([0.5]), X_new=np.zeros((1, 1)), what="quantile")
        assert out.shape == (1,)
        j = int(np.flatnonzero(ref["prob"] == 0.5)[0])
        i = int(np.flatnonzero(ref["newdata_x"] == 0.0)[0])
        np.testing.assert_allclose(out[0], ref["quantile"][i, j], rtol=1e-6, atol=1e-10)

    @pytest.mark.parametrize("builder", ["coxph", "survreg"])
    def test_saturating_shift_returns_lower_end_with_warning(self, builder):
        model = _BUILDERS[builder](_load(builder))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            out = model.predict(
                np.array([0.2, 0.5]),
                X_new=np.zeros((2, 1)),
                offset_new=np.full(2, -1000.0),
                what="quantile",
            )
        np.testing.assert_array_equal(out, [0.0, 0.0])
        assert [(w.category, str(w.message)) for w in caught] == [
            (UserWarning, _SATURATION_MESSAGE)
        ]
        # The warning points at the caller of predict(), on every class.
        assert caught[0].filename == __file__

    def test_support_starting_at_first_positive_grid_point(self):
        b = 10.0
        a = float(np.linspace(0.0, b, _QMLT_GRID_POINTS)[1])
        rng = np.random.default_rng(301)
        y = rng.uniform(a, b, 80)
        cd = CensoredData.right_censored(y, rng.random(80) < 0.3)
        model = Coxph(support=(a, b), order=3).fit(cd)
        q, h0 = _qmlt_grid_baseline(model._shift_transformation())
        assert np.all(np.isfinite(h0[1:]))
        np.testing.assert_allclose(h0[1], model.theta_[0], rtol=1e-12, atol=1e-12)
        probs = np.linspace(0.001, 0.6, 7)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            out = model.predict(probs, what="quantile")
        assert np.all(np.isfinite(out))
        assert np.all(np.diff(out) > 0.0)


class TestSingleCopy:
    def test_tram_imports_no_model_quantile_privates(self):
        source = inspect.getsource(mltpy.tram)
        assert "_QMLT_GRID_POINTS" not in source
        assert "_invert_shift_groups" not in source

    def test_survreg_does_not_override_predict_quantile(self):
        assert "_predict_quantile" not in Survreg.__dict__


def _load_hyman(tag: str) -> dict[str, NDArray[np.float64]]:
    keys = ("y", "event", "x", "support", "theta", "newdata_x", "q", "prob")
    ref = {k: np.loadtxt(REF_DIR / f"hyman_qmlt_{tag}_{k}.txt", ndmin=1) for k in keys}
    quant = np.loadtxt(REF_DIR / f"hyman_qmlt_{tag}_quantile.txt")
    ref["quantile"] = quant.reshape(ref["newdata_x"].size, ref["prob"].size)
    return ref


class TestHymanQuantilesMatchR:
    """``predict(what="quantile")`` at R's coefficients, ``p`` 0.01 to 0.99.

    ``coxph_steep`` (#303's measured setting, ``p`` to 0.95) is the case
    that tells the splines apart: SciPy's not-a-knot cubic misses R there
    by up to 1.3e-2.  ``survreg`` agrees with it to 1e-6 even before #303.
    """

    @pytest.fixture(scope="class", params=["coxph", "coxph_steep", "survreg"])
    @classmethod
    def at_r_theta(
        cls, request: pytest.FixtureRequest
    ) -> tuple[ConditionalTransformationModel, dict[str, NDArray[np.float64]]]:
        ref = _load_hyman(request.param)
        return _BUILDERS[request.param.removesuffix("_steep")](ref), ref

    def test_grid_is_r_mkgrid(self, at_r_theta):
        model, ref = at_r_theta
        q, _ = _qmlt_grid_baseline(model._shift_transformation())
        np.testing.assert_allclose(q, ref["q"], rtol=1e-6, atol=1e-10)

    def test_quantiles_match_r(self, at_r_theta):
        model, ref = at_r_theta
        probs = ref["prob"]
        assert probs[0] == 0.01
        assert probs[-1] >= 0.95
        m = ref["newdata_x"].size
        X_new = np.repeat(ref["newdata_x"], probs.size)[:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            got = model.predict(np.tile(probs, m), X_new=X_new, what="quantile")
        np.testing.assert_allclose(
            got.reshape(m, probs.size), ref["quantile"], rtol=1e-6, atol=1e-10
        )


def _monotone_cdf_grid() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """A 20-point CDF grid from 0 to 9.5, strictly increasing inside."""
    q = np.linspace(0.0, 9.5, 20)
    cdf = 1.0 - np.exp(-((q / 4.0) ** 1.5))
    return q, cdf


class TestInverseCurve:
    def test_is_r_approx_table_of_the_hyman_spline(self):
        q, cdf = _monotone_cdf_grid()
        c_s, q_s = _qmlt_inverse_curve(q, cdf)
        xs, ys = hyman_spline(q, cdf)
        np.testing.assert_array_equal(c_s, ys)
        np.testing.assert_array_equal(q_s, xs)

    def test_tied_spline_values_merge_by_mean_q(self):
        """A flat CDF run gives a flat spline; its ``q`` merge by the mean."""
        q = np.arange(10.0)
        cdf = np.array([0.0, 0.1, 0.2, 0.4, 0.4, 0.4, 0.6, 0.8, 0.9, 1.0])
        c_s, q_s = _qmlt_inverse_curve(q, cdf)
        xs = r_seq(0.0, 9.0, 30)
        flat = (xs >= 3.0) & (xs <= 5.0)
        assert np.count_nonzero(flat) >= 3
        k = np.flatnonzero(c_s == 0.4)
        assert k.size == 1
        np.testing.assert_allclose(q_s[k[0]], np.mean(xs[flat]), rtol=1e-15)
        assert np.all(np.diff(c_s) > 0.0)
        out, saturated = _invert_one_curve(c_s, q_s, np.array([0.4]))
        assert not saturated
        np.testing.assert_allclose(out, np.mean(xs[flat]), rtol=1e-15)

    def test_flat_ends_keep_the_innermost_point(self):
        q = np.arange(8.0)
        cdf = np.array([0.0, 0.0, 0.0, 0.3, 0.6, 1.0, 1.0, 1.0])
        c_s, q_s = _qmlt_inverse_curve(q, cdf)
        assert q_s[0] == 2.0
        assert q_s[-1] == 5.0
        assert c_s[0] == 0.0
        # R evaluates the last node from the segment before it: to rounding.
        np.testing.assert_allclose(c_s[-1], 1.0, rtol=1e-15)

    def test_fewer_than_two_points_is_none(self):
        q = np.arange(5.0)
        assert _qmlt_inverse_curve(q, np.zeros(5)) is None
        assert _qmlt_inverse_curve(q, np.full(5, np.nan)) is None


def _invert_one_curve(
    c_s: NDArray[np.float64], q_s: NDArray[np.float64], probs: NDArray[np.float64]
) -> tuple[NDArray[np.float64], bool]:
    """Invert one fixed curve through the model's group inversion."""
    return _invert_shift_groups(
        probs,
        np.zeros(probs.size),
        lambda _s: (c_s, q_s),
        float(q_s[0]),
        float(q_s[-1]),
    )


class TestNonMonotoneGrid:
    """mltpy's departure from R, whose Hyman method stops on such grids."""

    def test_roundoff_decrease_is_removed_by_running_max(self):
        q, cdf = _monotone_cdf_grid()
        bumped = cdf.copy()
        bumped[7] = cdf[6] - 1e-9
        removed = cdf.copy()
        removed[7] = cdf[6]  # the decreasing step removed: F stays flat there
        got = _qmlt_inverse_curve(q, bumped)
        want = _qmlt_inverse_curve(q, removed)
        assert got is not None
        assert want is not None
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])

    def test_decrease_at_the_tolerance_is_removed(self):
        q, cdf = _monotone_cdf_grid()
        bumped = cdf.copy()
        bumped[12] = cdf[11] - 1e-7
        assert _qmlt_inverse_curve(q, bumped) is not None

    def test_large_decrease_raises(self):
        q, cdf = _monotone_cdf_grid()
        bumped = cdf.copy()
        bumped[7] = cdf[6] - 1e-3
        with pytest.raises(InfeasibleParameterError) as info:
            _qmlt_inverse_curve(q, bumped)
        msg = str(info.value)
        assert "theta_" in msg
        assert "0.001" in msg
        assert f"y = {q[7]:.6g}" in msg
        assert isinstance(info.value, ValueError)

    def test_cumulative_decrease_counts_against_the_running_max(self):
        """Two steps of 6e-8 leave the grid 1.2e-7 below its running max."""
        q, cdf = _monotone_cdf_grid()
        bumped = cdf.copy()
        bumped[7] = cdf[6] - 6e-8
        bumped[8] = cdf[6] - 1.2e-7
        with pytest.raises(InfeasibleParameterError, match="theta_"):
            _qmlt_inverse_curve(q, bumped)

    def test_predict_raises_on_non_monotone_theta(self):
        model = _coxph_at_r_theta(_load("coxph"))
        theta = model.theta_.copy()
        theta[:-1] = theta[:-1][::-1]  # a decreasing baseline h_0
        model.theta_ = theta
        with pytest.raises(InfeasibleParameterError, match="theta_"):
            model.predict(np.array([0.5]), X_new=np.zeros((1, 1)), what="quantile")
