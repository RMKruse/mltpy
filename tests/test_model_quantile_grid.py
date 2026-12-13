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
from mltpy.basis import BernsteinBasis, LogBernsteinBasis, OrdinalBasis
from mltpy.likelihood import _get_dist
from mltpy.model import (
    _QMLT_GRID_POINTS,
    ConditionalTransformationModel,
    _qmlt_grid_baseline,
    _qmlt_grid_cdf,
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
        q, _ = _qmlt_grid_baseline(model.basis, model.theta_[:-1])
        assert q[0] == 0.0
        assert q[-1] == ref["support"][1]
        np.testing.assert_allclose(q, ref["q"], rtol=1e-6, atol=1e-10)

    def test_trafo_matches_r_at_every_positive_grid_point(self, at_r_theta):
        model, ref = at_r_theta
        theta_b, beta = model.theta_[:-1], model.theta_[-1]
        q, h0 = _qmlt_grid_baseline(model.basis, theta_b)
        a = ref["support"][0]
        assert np.count_nonzero((q > 0) & (q < a)) >= 2
        h = h0[None, 1:] + ref["newdata_x"][:, None] * beta
        np.testing.assert_allclose(h, ref["trafo"][:, 1:], rtol=1e-6, atol=1e-10)

    def test_zero_gets_minus_inf_and_zero_cdf(self, at_r_theta):
        model, ref = at_r_theta
        _, h0 = _qmlt_grid_baseline(model.basis, model.theta_[:-1])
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
        # R's Hyman spline against SciPy's not-a-knot cubic: the existing
        # right-censored band (TestCoxphPredictQuantileReference).
        np.testing.assert_allclose(got, ref["quantile"], rtol=1e-3, atol=7e-4)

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
        q, h0 = _qmlt_grid_baseline(model.basis, theta_b)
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
        q, h0 = _qmlt_grid_baseline(basis, theta_b)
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
            _qmlt_grid_baseline(OrdinalBasis(K=3), np.array([0.0, 1.0]))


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
        np.testing.assert_allclose(out[0], ref["quantile"][i, j], rtol=1e-3)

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
        q, h0 = _qmlt_grid_baseline(model.basis, model.theta_)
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
