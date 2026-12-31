"""Tests for mltpy.tram — BoxCox, Coxph, Colr, Lm."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import _survreg_residual_ref
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import gumbel_l, gumbel_r, norm
from scipy.stats import logistic as _logistic

import mltpy
from mltpy.model import MLT
from mltpy.tram import (
    BoxCox,
    Colr,
    Coxph,
    Lehmann,
    Lm,
    Polr,
    Survreg,
    _format_wald_table,
    _TramModel,
)
from mltpy.variables import CensoredData, CensoringType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def simple_y(n: int = 80, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.05, 0.95, n)


def simple_survival(n: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    times = rng.exponential(scale=0.4, size=n).clip(0.01, 0.99)
    censored = rng.random(n) < 0.3
    return times, censored


# ---------------------------------------------------------------------------
# Smoke tests — fit + predict, no errors, correct shapes
# ---------------------------------------------------------------------------


class TestBoxCoxSmoke:
    def test_instantiate(self):
        model = BoxCox(support=(0.0, 1.0))
        assert isinstance(model, BoxCox)
        assert isinstance(model, _TramModel)

    def test_fit_predict(self):
        y = simple_y()
        model = BoxCox(support=(0.0, 1.0))
        model.fit(y)
        cdf = model.predict(y, what="distribution")
        assert cdf.shape == (len(y),)
        assert np.all(cdf >= 0.0) and np.all(cdf <= 1.0)

    def test_censoring_is_none(self):
        model = BoxCox(support=(0.0, 1.0))
        assert model.censoring is CensoringType.NONE

    def test_base_distribution_normal(self):
        model = BoxCox(support=(0.0, 1.0))
        assert model.base_distribution == "normal"

    def test_fitted_transformation_shape(self):
        y = simple_y()
        model = BoxCox(support=(0.0, 1.0)).fit(y)
        h = model.fitted_transformation(y)
        assert h.shape == (len(y),)

    def test_fitted_transformation_before_fit_raises(self):
        from mltpy.model import NotFittedError

        model = BoxCox(support=(0.0, 1.0))
        with pytest.raises(NotFittedError):
            model.fitted_transformation(simple_y())


class TestCoxphSmoke:
    def test_instantiate(self):
        model = Coxph(support=(0.0, 1.0))
        assert isinstance(model, Coxph)

    def test_censoring_is_right(self):
        model = Coxph(support=(0.0, 1.0))
        assert model.censoring is CensoringType.RIGHT

    def test_fit_with_censored_data(self):
        times, censored = simple_survival()
        cd = CensoredData.right_censored(times, censored)
        model = Coxph(support=(0.01, 1.0))
        model.fit(cd)
        assert model.is_fitted_

    def test_survival_shape_and_range(self):
        times, censored = simple_survival()
        cd = CensoredData.right_censored(times, censored)
        model = Coxph(support=(0.01, 1.0)).fit(cd)
        grid = np.linspace(0.05, 0.95, 30)
        s = model.survival(grid)
        assert s.shape == (30,)
        assert np.all(s >= 0.0) and np.all(s <= 1.0)

    def test_hazard_shape(self):
        times, censored = simple_survival()
        cd = CensoredData.right_censored(times, censored)
        model = Coxph(support=(0.01, 1.0)).fit(cd)
        grid = np.linspace(0.05, 0.95, 20)
        h = model.hazard(grid)
        assert h.shape == (20,)
        assert np.all(h >= 0.0)


class TestNonFiniteResponse:
    """The tram wrappers share fit()'s rejection of a NaN response (#308)."""

    @pytest.mark.parametrize(
        "cls", [BoxCox, Colr, Coxph, Lehmann, Lm, Survreg], ids=lambda c: c.__name__
    )
    def test_nan_in_plain_response_raises(self, no_optimize, cls):
        y = simple_y(n=10)
        y[3] = np.nan
        model = cls(support=(0.01, 1.0))
        with pytest.raises(
            ValueError,
            match=r"^y must be finite \(expected finite exact observations\); "
            r"got 1 NaN entry at index 3\.",
        ):
            model.fit(y)

    def test_nan_in_censored_bound_raises(self, no_optimize):
        times, censored = simple_survival(n=10)
        times[4] = np.nan
        cd = CensoredData.right_censored(times, censored)
        with pytest.raises(
            ValueError,
            match=r"^CensoredData\.lower must not contain NaN .*"
            r"got 1 NaN entry at index 4\.",
        ):
            Coxph(support=(0.01, 1.0)).fit(cd)


class TestColrSmoke:
    def test_instantiate(self):
        model = Colr(support=(0.0, 1.0))
        assert isinstance(model, Colr)

    def test_base_distribution_logistic(self):
        model = Colr(support=(0.0, 1.0))
        assert model.base_distribution == "logistic"

    def test_censoring_is_none(self):
        model = Colr(support=(0.0, 1.0))
        assert model.censoring is CensoringType.NONE

    def test_fit_predict_distribution(self):
        y = simple_y()
        model = Colr(support=(0.0, 1.0)).fit(y)
        cdf = model.predict(y, what="distribution")
        assert cdf.shape == (len(y),)
        assert np.all(cdf >= 0.0) and np.all(cdf <= 1.0)

    def test_fit_predict_density_non_negative(self):
        y = simple_y()
        model = Colr(support=(0.0, 1.0)).fit(y)
        pdf = model.predict(y, what="density")
        assert np.all(pdf >= 0.0)


# ---------------------------------------------------------------------------
# BoxCox: fitted_transformation is monotone (Hypothesis)
# ---------------------------------------------------------------------------


@settings(max_examples=15, deadline=8000)
@given(seed=st.integers(min_value=0, max_value=99))
def test_boxcox_fitted_transformation_monotone(seed: int):
    """h(y) must be non-decreasing — the core monotonicity guarantee."""
    y = np.random.default_rng(seed).uniform(0.05, 0.95, 60)
    model = BoxCox(support=(0.0, 1.0), order=4).fit(y)
    grid = np.linspace(0.05, 0.95, 50)
    h = model.fitted_transformation(grid)
    assert np.all(np.diff(h) >= -1e-6), f"seed={seed}: min diff={np.diff(h).min():.2e}"


@pytest.mark.parametrize("cls", [BoxCox, Colr, Coxph, Lehmann, Lm])
@pytest.mark.parametrize(
    "y",
    [
        np.zeros(0),
        CensoredData.right_censored(np.zeros(0), np.zeros(0, dtype=bool)),
    ],
    ids=["array", "right"],
)
def test_empty_y_raises_value_error(cls, y):
    """tram fits inherit MLT.fit's empty-input check; censored y too (#250)."""
    with pytest.raises(ValueError, match="at least one observation"):
        cls(support=(0.1, 2.0)).fit(y)


# ---------------------------------------------------------------------------
# Coxph: survival properties
# ---------------------------------------------------------------------------


class TestCoxphSurvival:
    def setup_method(self):
        times, censored = simple_survival(seed=7)
        cd = CensoredData.right_censored(times, censored)
        self.model = Coxph(support=(0.01, 1.0), order=3).fit(cd)
        self.grid = np.linspace(0.05, 0.95, 40)

    def test_survival_is_complement_of_cdf(self):
        s = self.model.survival(self.grid)
        cdf = self.model.predict(self.grid, what="distribution")
        np.testing.assert_allclose(s, 1.0 - cdf, atol=1e-10)

    def test_survival_monotone_decreasing(self):
        s = self.model.survival(self.grid)
        assert np.all(np.diff(s) <= 1e-6), (
            f"survival not monotone: {np.diff(s).max():.2e}"
        )

    def test_hazard_matches_predict(self):
        h1 = self.model.hazard(self.grid)
        h2 = self.model.predict(self.grid, what="hazard")
        np.testing.assert_array_equal(h1, h2)


# ---------------------------------------------------------------------------
# Lehmann — proportional reverse-time hazards
# ---------------------------------------------------------------------------


class TestLehmannSmoke:
    def test_instantiate(self):
        model = Lehmann(support=(0.0, 1.0))
        assert isinstance(model, Lehmann)

    def test_base_distribution_max_extreme_value(self):
        model = Lehmann(support=(0.0, 1.0))
        assert model.base_distribution == "max_extreme_value"

    def test_censoring_is_right(self):
        model = Lehmann(support=(0.0, 1.0))
        assert model.censoring is CensoringType.RIGHT

    def test_fit_with_censored_data(self):
        times, censored = simple_survival()
        cd = CensoredData.right_censored(times, censored)
        model = Lehmann(support=(0.01, 1.0))
        model.fit(cd)
        assert model.is_fitted_

    def test_survival_shape_and_range(self):
        times, censored = simple_survival()
        cd = CensoredData.right_censored(times, censored)
        model = Lehmann(support=(0.01, 1.0)).fit(cd)
        grid = np.linspace(0.05, 0.95, 30)
        s = model.survival(grid)
        assert s.shape == (30,)
        assert np.all(s >= 0.0) and np.all(s <= 1.0)

    def test_hazard_shape(self):
        times, censored = simple_survival()
        cd = CensoredData.right_censored(times, censored)
        model = Lehmann(support=(0.01, 1.0)).fit(cd)
        grid = np.linspace(0.05, 0.95, 20)
        h = model.hazard(grid)
        assert h.shape == (20,)
        assert np.all(h >= 0.0)


class TestLehmannSurvival:
    def setup_method(self):
        times, censored = simple_survival(seed=7)
        cd = CensoredData.right_censored(times, censored)
        self.model = Lehmann(support=(0.01, 1.0), order=3).fit(cd)
        self.grid = np.linspace(0.05, 0.95, 40)

    def test_survival_is_complement_of_cdf(self):
        s = self.model.survival(self.grid)
        cdf = self.model.predict(self.grid, what="distribution")
        np.testing.assert_allclose(s, 1.0 - cdf, atol=1e-10)

    def test_survival_monotone_decreasing(self):
        s = self.model.survival(self.grid)
        assert np.all(np.diff(s) <= 1e-6), (
            f"survival not monotone: {np.diff(s).max():.2e}"
        )

    def test_hazard_matches_predict(self):
        h1 = self.model.hazard(self.grid)
        h2 = self.model.predict(self.grid, what="hazard")
        np.testing.assert_array_equal(h1, h2)


def test_lehmann_differs_from_coxph():
    """Lehmann and Coxph on the same data must produce different theta_."""
    times, censored = simple_survival(seed=42)
    cd = CensoredData.right_censored(times, censored)
    lehmann = Lehmann(support=(0.01, 1.0), order=4).fit(cd)
    coxph = Coxph(support=(0.01, 1.0), order=4).fit(cd)
    assert not np.allclose(lehmann.theta_, coxph.theta_, atol=1e-3), (
        "Lehmann and Coxph produced identical theta — max_extreme_value not applied"
    )


# ---------------------------------------------------------------------------
# Colr uses logistic distribution (different theta from BoxCox)
# ---------------------------------------------------------------------------


def test_colr_uses_logistic_distribution():
    """Colr and BoxCox on the same data must produce different theta_."""
    y = simple_y(seed=42)
    boxcox = BoxCox(support=(0.0, 1.0), order=4).fit(y)
    colr = Colr(support=(0.0, 1.0), order=4).fit(y)
    # Theta vectors differ because base distributions differ
    assert not np.allclose(boxcox.theta_, colr.theta_, atol=1e-3), (
        "BoxCox and Colr produced identical theta — logistic distribution not applied"
    )


# ---------------------------------------------------------------------------
# Colr: prediction uses logistic distribution
# ---------------------------------------------------------------------------


class TestColrPredictLogistic:
    """Colr.predict() must use the logistic distribution, not normal."""

    def setup_method(self):
        rng = np.random.default_rng(17)
        self.y = np.sort(rng.uniform(0.05, 0.95, 120))
        self.model = Colr(support=(0.0, 1.0), order=5).fit(self.y)
        self.grid = np.linspace(0.1, 0.9, 30)

    def _h(self, y_vals: np.ndarray) -> np.ndarray:
        p = self.model.basis.order + 1
        return self.model.basis.evaluate(y_vals) @ self.model.theta_[:p]

    def test_quantile_h_equals_logistic_ppf(self):
        """h(quantile(p)) must equal logistic.ppf(p), not norm.ppf(p)."""
        probs = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
        q = self.model.predict(probs, what="quantile")
        h_at_q = self._h(q)
        np.testing.assert_allclose(h_at_q, _logistic.ppf(probs), atol=1e-4)
        assert not np.allclose(h_at_q, norm.ppf(probs), atol=1e-4), (
            "h(quantile(p)) matches norm.ppf — logistic.ppf not used as inversion target"
        )

    def test_median_near_data_median(self):
        """Fitted median quantile should be close to the data median."""
        q50 = self.model.predict(np.array([0.5]), what="quantile")
        np.testing.assert_allclose(q50[0], np.median(self.y), atol=0.05)

    def test_colr_cdf_differs_from_boxcox(self):
        """Same data, different base distribution → different CDF values."""
        boxcox = BoxCox(support=(0.0, 1.0), order=5).fit(self.y)
        cdf_colr = self.model.predict(self.grid, what="distribution")
        cdf_boxcox = boxcox.predict(self.grid, what="distribution")
        assert not np.allclose(cdf_colr, cdf_boxcox, atol=1e-3), (
            "Colr and BoxCox CDF predictions are identical — logistic distribution not applied"
        )


# ---------------------------------------------------------------------------
# Logistic hazard — base_distribution="logistic" with RIGHT censoring
# ---------------------------------------------------------------------------


class TestLogisticHazard:
    """predict(what='hazard') must use logistic pdf/sf for logistic-family models.

    Colr hard-codes censoring=NONE so hazard is not available on it directly.
    This class uses an MLT with base_distribution="logistic" and censoring=RIGHT,
    which exercises the same code path.
    """

    def setup_method(self):
        rng = np.random.default_rng(55)
        y = rng.uniform(0.05, 0.95, 100)
        censored = rng.random(100) < 0.3
        cd = CensoredData.right_censored(y, censored)
        self.model = MLT(
            order=5,
            support=(0.0, 1.0),
            base_distribution="logistic",
            censoring=CensoringType.RIGHT,
        ).fit(cd)
        self.grid = np.linspace(0.1, 0.9, 25)

    def _h(self, y_vals: np.ndarray) -> np.ndarray:
        p = self.model.basis.order + 1
        return self.model.basis.evaluate(y_vals) @ self.model.theta_[:p]

    def _hp(self, y_vals: np.ndarray) -> np.ndarray:
        p = self.model.basis.order + 1
        return self.model.basis.derivative(y_vals, order=1) @ self.model.theta_[:p]

    def test_hazard_matches_logistic_ratio(self):
        """predict(hazard) == logistic.pdf(h) * h' / logistic.sf(h)."""
        h = self._h(self.grid)
        hp = self._hp(self.grid)
        expected = (
            _logistic.pdf(h) * np.maximum(hp, 0.0) / np.maximum(_logistic.sf(h), 1e-300)
        )
        np.testing.assert_allclose(
            self.model.predict(self.grid, what="hazard"), expected
        )

    def test_hazard_not_norm_ratio(self):
        """Regression guard: hazard must not equal the normal-based ratio."""
        h = self._h(self.grid)
        hp = self._hp(self.grid)
        wrong = norm.pdf(h) * np.maximum(hp, 0.0) / np.maximum(norm.sf(h), 1e-300)
        actual = self.model.predict(self.grid, what="hazard")
        assert not np.allclose(actual, wrong, atol=1e-6), (
            "logistic hazard returned norm-based values"
        )


# ---------------------------------------------------------------------------
# summary()
# ---------------------------------------------------------------------------


class TestSummary:
    def test_summary_before_fit(self):
        model = BoxCox(support=(0.0, 1.0))
        s = model.summary()
        assert isinstance(s, str)
        assert "Fitted:       No" in s

    def test_summary_after_fit(self):
        model = BoxCox(support=(0.0, 1.0)).fit(simple_y())
        s = model.summary()
        assert "Log-lik" in s
        assert "AIC:" in s
        assert "BIC:" in s
        assert "Fitted:       Yes" in s
        assert "Converged" in s

    def test_summary_coxph(self):
        times, censored = simple_survival()
        cd = CensoredData.right_censored(times, censored)
        model = Coxph(support=(0.01, 1.0)).fit(cd)
        s = model.summary()
        assert "Coxph" in s
        assert "Log-lik" in s

    def test_summary_colr(self):
        model = Colr(support=(0.0, 1.0)).fit(simple_y())
        s = model.summary()
        assert "Colr" in s


# ---------------------------------------------------------------------------
# _format_wald_table — zero / non-finite SE handling
# ---------------------------------------------------------------------------


class TestFormatWaldTableDegenerateSE:
    """Zero or non-finite SEs render as ``NA`` without RuntimeWarnings."""

    def test_zero_se_renders_na_quietly(self):
        names = ["X1", "X2"]
        estimates = np.array([0.5, 1.2])
        ses = np.array([0.0, 0.3])
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            table = _format_wald_table(names, estimates, ses)

        rows = table.splitlines()
        assert "NA" in rows[1]
        assert "inf" not in rows[1]
        # The valid row still has numeric z and p columns.
        assert "NA" not in rows[2]

    def test_nonfinite_se_renders_na(self):
        names = ["X1"]
        estimates = np.array([0.5])
        ses = np.array([np.nan])
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            table = _format_wald_table(names, estimates, ses)
        assert "NA" in table.splitlines()[1]

    def test_all_positive_se_unchanged(self):
        names = ["X1", "X2"]
        estimates = np.array([0.5, -1.0])
        ses = np.array([0.25, 0.5])
        table = _format_wald_table(names, estimates, ses)
        assert "NA" not in table


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------


class TestRepr:
    def test_repr_shows_boxcox(self):
        assert "BoxCox" in repr(BoxCox(support=(0.0, 1.0)))

    def test_repr_shows_coxph(self):
        assert "Coxph" in repr(Coxph(support=(0.0, 1.0)))

    def test_repr_shows_colr(self):
        assert "Colr" in repr(Colr(support=(0.0, 1.0)))

    def test_repr_not_mlt(self):
        r = repr(BoxCox(support=(0.0, 1.0)))
        assert "MLT" not in r

    def test_repr_after_fit_has_ll(self):
        model = BoxCox(support=(0.0, 1.0)).fit(simple_y())
        assert "ll=" in repr(model)


# ---------------------------------------------------------------------------
# plot()
# ---------------------------------------------------------------------------


class TestPlot:
    def setup_method(self):
        pytest.importorskip("matplotlib")
        self.model = BoxCox(support=(0.0, 1.0)).fit(simple_y())
        self.y = simple_y()

    def teardown_method(self):
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_plot_no_ax_returns_two_axes(self):
        result = self.model.plot(self.y)
        assert isinstance(result, list)
        assert len(result) == 2

    def test_plot_no_ax_both_panels_have_data(self):
        ax_cdf, ax_pdf = self.model.plot(self.y)
        assert len(ax_cdf.lines) > 0, "CDF panel has no lines"
        assert len(ax_pdf.lines) > 0, "density panel has no lines"

    def test_plot_with_axes_tuple_returns_list(self):
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2)
        result = self.model.plot(self.y, ax=(ax1, ax2))
        assert result == [ax1, ax2]
        plt.close(fig)

    def test_plot_with_axes_tuple_plots_both(self):
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2)
        self.model.plot(self.y, ax=(ax1, ax2))
        assert len(ax1.lines) > 0, "CDF axis has no lines"
        assert len(ax2.lines) > 0, "density axis has no lines"
        plt.close(fig)

    def test_plot_single_axes_plots_cdf_only(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ret = self.model.plot(self.y, ax=ax)
        assert ret is ax
        assert len(ax.lines) == 1
        assert "CDF" in ax.get_title()
        plt.close(fig)

    def test_plot_one_tuple_raises_type_error(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        with pytest.raises(TypeError, match="2-tuple"):
            self.model.plot(self.y, ax=(ax,))
        plt.close(fig)

    def test_plot_three_tuple_raises_type_error(self):
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3)
        with pytest.raises(TypeError, match="2-tuple"):
            self.model.plot(self.y, ax=tuple(axes))
        plt.close(fig)

    def test_plot_raises_import_error_when_no_matplotlib(self):
        model = BoxCox(support=(0.0, 1.0)).fit(simple_y())
        with patch.dict(sys.modules, {"matplotlib": None, "matplotlib.pyplot": None}):
            with pytest.raises(ImportError, match="matplotlib"):
                model.plot(simple_y())


# ---------------------------------------------------------------------------
# Top-level mltpy import
# ---------------------------------------------------------------------------


def test_mltpy_top_level_import():
    assert hasattr(mltpy, "BoxCox")
    assert hasattr(mltpy, "Coxph")
    assert hasattr(mltpy, "Colr")
    assert hasattr(mltpy, "Lm")
    model = mltpy.BoxCox(support=(0.0, 1.0))
    assert isinstance(model, BoxCox)


# ---------------------------------------------------------------------------
# Lm — linear model as a CTM
# ---------------------------------------------------------------------------

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"


def _support_from_y(y: np.ndarray, pad: float = 0.1) -> tuple[float, float]:
    return (float(y.min()) - pad, float(y.max()) + pad)


class TestLmSmoke:
    def test_instantiate(self):
        model = Lm(support=(0.0, 1.0))
        assert isinstance(model, Lm)
        assert isinstance(model, _TramModel)

    def test_censoring_is_none(self):
        assert Lm(support=(0.0, 1.0)).censoring is CensoringType.NONE

    def test_base_distribution_normal(self):
        assert Lm(support=(0.0, 1.0)).base_distribution == "normal"

    def test_order_is_one(self):
        model = Lm(support=(0.0, 1.0))
        assert model.basis.order == 1

    def test_order_kwarg_rejected(self):
        with pytest.raises(TypeError):
            Lm(support=(0.0, 1.0), order=2)  # type: ignore[call-arg]

    def test_fit_predict_shape_and_range(self):
        rng = np.random.default_rng(0)
        y = rng.normal(loc=1.0, scale=0.3, size=120)
        model = Lm(support=_support_from_y(y)).fit(y)
        cdf = model.predict(y, what="distribution")
        assert cdf.shape == (len(y),)
        assert np.all(cdf >= 0.0) and np.all(cdf <= 1.0)

    def test_theta_is_monotone(self):
        rng = np.random.default_rng(1)
        y = rng.normal(size=80)
        model = Lm(support=_support_from_y(y)).fit(y)
        assert model.theta_ is not None
        assert model.theta_[1] > model.theta_[0]

    def test_fitted_transformation_shape(self):
        rng = np.random.default_rng(2)
        y = rng.normal(size=60)
        model = Lm(support=_support_from_y(y)).fit(y)
        h = model.fitted_transformation(y)
        assert h.shape == (len(y),)


class TestLmAccessors:
    def setup_method(self):
        rng = np.random.default_rng(3)
        self.x = rng.normal(size=200)
        self.y = 2.0 + 3.0 * self.x + rng.normal(scale=0.5, size=200)
        self.support = _support_from_y(self.y)

    def test_sigma_positive_and_finite(self):
        model = Lm(support=self.support).fit(self.y)
        assert np.isfinite(model.sigma_)
        assert model.sigma_ > 0.0

    def test_intercept_finite(self):
        model = Lm(support=self.support).fit(self.y)
        assert np.isfinite(model.intercept_)

    def test_coef_empty_without_covariates(self):
        model = Lm(support=self.support).fit(self.y)
        assert model.coef_.shape == (0,)

    def test_coef_shape_with_covariate(self):
        model = Lm(support=self.support).fit(self.y, X=self.x.reshape(-1, 1))
        assert model.coef_.shape == (1,)

    def test_accessors_before_fit_raise(self):
        model = Lm(support=(0.0, 1.0))
        with pytest.raises(mltpy.NotFittedError):
            _ = model.sigma_
        with pytest.raises(mltpy.NotFittedError):
            _ = model.intercept_
        with pytest.raises(mltpy.NotFittedError):
            _ = model.coef_
        with pytest.raises(mltpy.NotFittedError):
            model.fitted_transformation(self.y)

    def test_degenerate_theta_raises(self):
        model = Lm(support=self.support).fit(self.y, X=self.x.reshape(-1, 1))
        model.theta_[1] = model.theta_[0]
        with pytest.raises(RuntimeError, match="Degenerate"):
            _ = model.sigma_
        with pytest.raises(RuntimeError, match="Degenerate"):
            _ = model.intercept_
        with pytest.raises(RuntimeError, match="Degenerate"):
            _ = model.coef_

    def test_accessors_support_invariant(self):
        a, b = self.support
        s1 = (a, b)
        s2 = (a - 1.0, b + 1.0)
        m1 = Lm(support=s1).fit(self.y, X=self.x.reshape(-1, 1))
        m2 = Lm(support=s2).fit(self.y, X=self.x.reshape(-1, 1))
        # theta_ is support-dependent
        assert not np.allclose(m1.theta_[:2], m2.theta_[:2], atol=1e-3)
        # Derived quantities are support-invariant
        np.testing.assert_allclose(m1.sigma_, m2.sigma_, atol=1e-4)
        np.testing.assert_allclose(m1.intercept_, m2.intercept_, atol=1e-4)
        np.testing.assert_allclose(m1.coef_, m2.coef_, atol=1e-4)


@pytest.mark.skipif(
    not (REFERENCE_DIR / "lm_uni_theta.txt").exists(),
    reason="R reference data not generated; run Rscript reference/generate_reference.R",
)
class TestLmReference:
    """Validate Lm against R tram::Lm() and base R lm() output."""

    def test_univariate_matches_r(self):
        y = np.loadtxt(REFERENCE_DIR / "lm_uni_y.txt")
        a, b = np.loadtxt(REFERENCE_DIR / "lm_uni_support.txt")
        intercept_r, sigma_r_ols = np.loadtxt(REFERENCE_DIR / "lm_uni_lm_coef.txt")

        model = Lm(support=(float(a), float(b))).fit(y)

        n, p = len(y), 1
        sigma_r_mle = float(sigma_r_ols) * np.sqrt((n - p) / n)

        np.testing.assert_allclose(model.intercept_, intercept_r, atol=1e-4)
        np.testing.assert_allclose(model.sigma_, sigma_r_mle, atol=1e-4)

    def test_covariate_matches_r(self):
        y = np.loadtxt(REFERENCE_DIR / "lm_cov_y.txt")
        x = np.loadtxt(REFERENCE_DIR / "lm_cov_x.txt")
        a, b = np.loadtxt(REFERENCE_DIR / "lm_cov_support.txt")
        intercept_r, slope_r, sigma_r_ols = np.loadtxt(
            REFERENCE_DIR / "lm_cov_lm_coef.txt"
        )

        model = Lm(support=(float(a), float(b))).fit(y, X=x.reshape(-1, 1))

        n, p = len(y), 2
        sigma_r_mle = float(sigma_r_ols) * np.sqrt((n - p) / n)

        np.testing.assert_allclose(model.intercept_, intercept_r, atol=1e-4)
        np.testing.assert_allclose(model.sigma_, sigma_r_mle, atol=1e-4)
        np.testing.assert_allclose(model.coef_[0], slope_r, atol=1e-4)


class TestLmEquivalence:
    """Cross-check Lm accessors against numpy.linalg.lstsq on synthetic data."""

    def test_matches_ols_lstsq(self):
        rng = np.random.default_rng(2026)
        n = 400
        x = rng.normal(size=n)
        y = 2.0 + 3.0 * x + rng.normal(scale=0.5, size=n)
        support = _support_from_y(y)

        model = Lm(support=support).fit(y, X=x.reshape(-1, 1))

        A = np.c_[np.ones(n), x]
        beta_ols, *_ = np.linalg.lstsq(A, y, rcond=None)
        residuals = y - A @ beta_ols
        # MLE sigma (divide by n), not OLS (divide by n-p) — CTM is MLE-based
        sigma_mle = float(np.sqrt(residuals @ residuals / n))

        np.testing.assert_allclose(model.intercept_, beta_ols[0], atol=0.02)
        np.testing.assert_allclose(model.coef_[0], beta_ols[1], atol=0.02)
        np.testing.assert_allclose(model.sigma_, sigma_mle, atol=0.02)


def _fit_vcov_coxph_reference() -> Coxph:
    """mltpy's Coxph on the data of R's ``vcov_coxph_*`` fixture."""
    y = np.loadtxt(REFERENCE_DIR / "vcov_coxph_y.txt")
    event = np.loadtxt(REFERENCE_DIR / "vcov_coxph_event.txt").astype(bool)
    x = np.loadtxt(REFERENCE_DIR / "vcov_coxph_x.txt")
    a, b = np.loadtxt(REFERENCE_DIR / "vcov_coxph_support.txt")
    # CensoredData uses censored-mask (True = censored), complement of event.
    cd = CensoredData.right_censored(y, ~event)
    return Coxph(support=(float(a), float(b)), order=4).fit(cd, X=x.reshape(-1, 1))


@pytest.mark.skipif(
    not (REFERENCE_DIR / "predict_quantile_coxph_expected.txt").exists(),
    reason="R reference data not generated; run Rscript reference/generate_reference.R",
)
class TestCoxphPredictQuantileReference:
    """Validate conditional quantile prediction against R tram::Coxph."""

    @pytest.fixture(scope="class")
    @classmethod
    def fitted(cls) -> Coxph:
        return _fit_vcov_coxph_reference()

    @staticmethod
    def _quantiles_and_expected(model: Coxph) -> tuple[np.ndarray, np.ndarray]:
        """Quantiles at R's (X, prob) grid, one row per X, and R's matrix."""
        X_grid = np.loadtxt(REFERENCE_DIR / "predict_quantile_coxph_X.txt")
        probs = np.loadtxt(REFERENCE_DIR / "predict_quantile_coxph_probs.txt")
        expected = np.loadtxt(
            REFERENCE_DIR / "predict_quantile_coxph_expected.txt"
        ).reshape(len(X_grid), len(probs))
        got = np.empty_like(expected)
        for i, xv in enumerate(X_grid):
            X_new = np.full((len(probs), 1), float(xv))
            got[i] = model.predict(probs, X_new=X_new, what="quantile")
        return got, expected

    def test_conditional_quantile_matches_r(self, fitted):
        got, expected = self._quantiles_and_expected(fitted)
        # At R's coefficients the inversion matches R (next test), so this
        # band is set by coefficient parity alone (#304).  Measured at 6cabed4:
        # mltpy's θ is within 7.2e-6 of R's (2.6e-5 relative) and its
        # log-likelihood is 8.2e-7 nats higher, so R's optimiser stops
        # slightly short of the maximum.  The quantile gaps that result are at
        # most 2.1e-5 absolute and 3.7e-5 relative and use 49% of this bound.
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=2e-5)

    def test_quantiles_at_r_coefficients_match_r(self, fitted):
        """With R's θ the R qmlt grid and Hyman spline (#303) leave no gap."""
        model = copy.deepcopy(fitted)
        model.theta_ = np.loadtxt(REFERENCE_DIR / "vcov_coxph_theta.txt")
        got, expected = self._quantiles_and_expected(model)
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-10)


# ---------------------------------------------------------------------------
# survival() is the stable survivor function, not 1 − F (#314)
# ---------------------------------------------------------------------------


def _survival_wrapper_fit(
    cls: type[Coxph | Lehmann | Survreg], scaled: bool = False
) -> Coxph | Lehmann | Survreg:
    """A survival wrapper fitted on right-censored data with one covariate.

    With ``scaled``, the model also has one scaling covariate.
    """
    times, censored = simple_survival(seed=3)
    rng = np.random.default_rng(4)
    x = rng.normal(size=(times.shape[0], 1))
    # Lehmann takes no scaling= argument, so pass it only when asked for.
    kwargs = {"scaling": rng.normal(size=(times.shape[0], 1))} if scaled else {}
    cd = CensoredData.right_censored(times, censored)
    return cls(support=(0.005, 1.0), order=3, **kwargs).fit(cd, X=x)


class TestSurvivalIsSurvivor:
    """``survival()`` returns ``predict(what="survivor")`` on every wrapper."""

    @pytest.mark.parametrize("cls", [Coxph, Lehmann, Survreg])
    @pytest.mark.parametrize("with_offset", [False, True])
    def test_equals_predict_survivor(self, cls, with_offset):
        model = _survival_wrapper_fit(cls)
        # Covariates far out on both sides put h in both tails.
        x = np.array([-40.0, -3.0, 0.0, 1.0, 3.0, 40.0])
        y = np.linspace(0.05, 0.95, x.shape[0])
        X = x.reshape(-1, 1)
        offset = np.linspace(-1.0, 1.0, x.shape[0]) if with_offset else None
        np.testing.assert_array_equal(
            model.survival(y, X=X, offset=offset),
            model.predict(y, X_new=X, what="survivor", offset_new=offset),
        )

    def test_equals_predict_survivor_with_scaling(self):
        model = _survival_wrapper_fit(Coxph, scaled=True)
        y = np.array([0.1, 0.5, 0.9])
        X = np.array([[0.0], [2.0], [30.0]])
        X_s = np.array([[-1.0], [0.0], [1.0]])
        np.testing.assert_array_equal(
            model.survival(y, X=X, X_scale=X_s),
            model.predict(y, X_new=X, what="survivor", X_scale_new=X_s),
        )

    def test_upper_tail_is_exp_of_minus_exp_h(self):
        """Coxph: ``log S = −exp(h)`` exactly where ``1 − F`` rounds to 0."""
        model = _survival_wrapper_fit(Coxph)
        y = np.array([0.9])
        beta = model.theta_[model.basis.order + 1]  # [θ_b | β], R's sign
        h_0 = model.predict(y, X_new=np.zeros((1, 1)), what="trafo")[0]
        X = np.array([[(4.5 - h_0) / beta]])  # h = 4.5, S ≈ 1e-39
        h = model.predict(y, X_new=X, what="trafo")
        np.testing.assert_allclose(h, 4.5, rtol=1e-12)
        assert model.predict(y, X_new=X, what="distribution")[0] == 1.0
        s = model.survival(y, X=X)
        assert s[0] > 0.0
        np.testing.assert_allclose(np.log(s), -np.exp(h), rtol=1e-13)

    def test_empty_input(self):
        model = _survival_wrapper_fit(Coxph)
        assert model.survival(np.empty(0), X=np.empty((0, 1))).shape == (0,)

    def test_one_observation(self):
        model = _survival_wrapper_fit(Lehmann)
        s = model.survival(np.array([0.5]), X=np.zeros((1, 1)))
        assert s.shape == (1,)
        assert 0.0 < s[0] < 1.0

    def test_unfitted_raises(self):
        with pytest.raises(mltpy.NotFittedError):
            Coxph(support=(0.005, 1.0)).survival(np.array([0.5]))


@pytest.mark.skipif(
    not (REFERENCE_DIR / "survival_tail_coxph_expected.txt").exists(),
    reason="R reference data not generated; run Rscript reference/generate_reference.R",
)
def test_survival_upper_tail_matches_r_on_log_scale():
    """R's survivor at h ≈ 4.13, where ``1 − F`` is exactly 0.

    Compared on the log scale: R's survivor there is about 9.6e-28, so the
    probability-scale check ``rtol=1e-6, atol=1e-10`` would also pass a
    survivor of 0, the value ``1 − predict(what="distribution")`` returns.
    The model is evaluated at R's θ, as R's reference is.
    """
    model = copy.deepcopy(_fit_vcov_coxph_reference())
    model.theta_ = np.loadtxt(REFERENCE_DIR / "vcov_coxph_theta.txt")
    x_new, q = np.loadtxt(REFERENCE_DIR / "survival_tail_coxph_point.txt")
    _, log_s_r = np.loadtxt(REFERENCE_DIR / "survival_tail_coxph_expected.txt")
    s = model.survival(np.array([q]), X=np.array([[x_new]]))
    assert s[0] > 0.0
    np.testing.assert_allclose(np.log(s), log_s_r, rtol=1e-6, atol=1e-10)


# ---------------------------------------------------------------------------
# Coxph(interacting=...) — non-proportional Cox via tensor-product basis (#66)
# ---------------------------------------------------------------------------


class TestCoxphInteracting:
    """``Coxph(interacting=BernsteinBasis(...))`` wires the tensor-product path."""

    @staticmethod
    def _exact_data(n: int = 80, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        x = rng.uniform(0.0, 1.0, n)
        y = rng.uniform(0.05, 0.95, n)
        return y, x

    def test_matches_mlt_with_interaction_basis(self):
        """Coxph(interacting=...) reproduces MLT(InteractionBasis(...))."""
        from mltpy import (
            ConditionalTransformationModel,
            InteractionBasis,
            OptimizerConfig,
        )
        from mltpy.basis import BernsteinBasis

        y, x = self._exact_data()
        y_basis = BernsteinBasis(order=3, support=(0.0, 1.0))
        x_basis = BernsteinBasis(order=2, support=(0.0, 1.0))
        ib = InteractionBasis(y_basis=y_basis, x_basis=x_basis)

        ref = ConditionalTransformationModel(
            basis=ib,
            censoring=CensoringType.RIGHT,
            optimizer_config=OptimizerConfig(random_state=0),
            base_distribution="min_extreme_value",
        )
        ref.fit(y, X=x)

        model = Coxph(
            support=(0.0, 1.0),
            order=3,
            optimizer_config=OptimizerConfig(random_state=0),
            interacting=x_basis,
        ).fit(y, X=x)

        assert model.theta_ is not None
        np.testing.assert_allclose(model.theta_, ref.theta_, rtol=1e-6, atol=1e-8)

    def test_survival_and_hazard_monotone_on_grid(self):
        """survival(y) is monotone non-increasing and hazard(y) is non-negative."""
        from mltpy import OptimizerConfig
        from mltpy.basis import BernsteinBasis

        y, x = self._exact_data(seed=1)
        x_basis = BernsteinBasis(order=2, support=(0.0, 1.0))
        model = Coxph(
            support=(0.0, 1.0),
            order=3,
            optimizer_config=OptimizerConfig(random_state=0),
            interacting=x_basis,
        ).fit(y, X=x)

        y_grid = np.linspace(0.05, 0.95, 30)
        x_grid = np.full_like(y_grid, 0.5)
        s = model.survival(y_grid, X=x_grid)
        h = model.hazard(y_grid, X=x_grid)
        assert s.shape == (30,)
        assert np.all(s >= 0.0) and np.all(s <= 1.0)
        assert np.all(np.diff(s) <= 1e-6), (
            f"survival not monotone: max diff={np.diff(s).max():.2e}"
        )
        assert np.all(h >= 0.0)

    def test_stores_interaction_basis_on_self(self):
        """The model's basis attribute is the constructed InteractionBasis."""
        from mltpy import InteractionBasis
        from mltpy.basis import BernsteinBasis

        x_basis = BernsteinBasis(order=2, support=(0.0, 1.0))
        model = Coxph(support=(0.0, 1.0), order=3, interacting=x_basis)
        assert isinstance(model.basis, InteractionBasis)
        assert model.basis.x_basis is x_basis


# ---------------------------------------------------------------------------
# Survreg: fitted_transformation on the log-time shift basis (#291)
# ---------------------------------------------------------------------------


class TestSurvregFittedTransformation:
    def test_matches_r_baseline_trafo_at_r_theta(self, survreg_residual_ref):
        """h₀(y) = c₀ + c₁·log y, R's trafo at x = 0."""
        m = _survreg_residual_ref.survreg_at_r_theta(survreg_residual_ref)
        np.testing.assert_allclose(
            m.fitted_transformation(survreg_residual_ref["trafo_grid"]),
            survreg_residual_ref["trafo_expected"],
            rtol=1e-6,
            atol=1e-10,
        )

    def test_is_basis_times_theta_b(self, survreg_residual_ref):
        """No shift, no scaling: B(log y)·θ_b at mltpy's own fit."""
        m = _survreg_residual_ref.fit_survreg(survreg_residual_ref)
        grid = survreg_residual_ref["trafo_grid"]
        p = m.basis.order + 1
        np.testing.assert_allclose(
            m.fitted_transformation(grid),
            m.basis.evaluate(grid) @ m.theta_[:p],
            rtol=1e-12,
            atol=0.0,
        )

    @pytest.mark.parametrize("order", [1, 6])
    def test_monotone_any_order(self, order):
        times, censored = simple_survival()
        cd = CensoredData.right_censored(times, censored=censored)
        m = Survreg(support=(0.005, 1.0), order=order).fit(cd)
        grid = np.linspace(0.01, 0.99, 50)
        h = m.fitted_transformation(grid)
        assert h.shape == grid.shape
        assert np.all(np.diff(h) >= 0.0)

    def test_empty_input(self):
        times, censored = simple_survival()
        cd = CensoredData.right_censored(times, censored=censored)
        m = Survreg(support=(0.005, 1.0), order=1).fit(cd)
        assert m.fitted_transformation(np.empty(0)).shape == (0,)


# ---------------------------------------------------------------------------
# Documented model statement and coefficient signs (docs/theory.md, #305)
# ---------------------------------------------------------------------------
# docs/theory.md states P(Y ≤ y | x) = F(a(y)ᵀθ + xᵀβ) for every model and
# tabulates F per model.  Each case rebuilds that formula from public
# attributes only and compares it with the model's own CDF.  The data rise
# with x, so a negative β moves the distribution to larger y in every model:
# that pins the "+ xᵀβ" sign.  R's coefficient is −β for BoxCox, Lm, Survreg,
# Lehmann and Polr (tram's h − xᵀβ) and β for Coxph, Colr and mlt::ctm.

_SIGN_BASE_CDF = {
    "normal": norm.cdf,
    "logistic": _logistic.cdf,
    "min_extreme_value": gumbel_l.cdf,  # 1 − exp(−exp(z))
    "max_extreme_value": gumbel_r.cdf,  # exp(−exp(−z))
}


@pytest.fixture(scope="module")
def sign_data() -> dict[str, np.ndarray]:
    """Positive responses that increase with one covariate, and a grid."""
    rng = np.random.default_rng(305)
    n = 80
    x = rng.normal(size=n)
    y = np.exp(0.8 * x + 0.4 * rng.normal(size=n))
    censored = rng.random(n) < 0.2
    m = 7
    return {
        "X": x[:, None],
        "y": y,
        "censored": censored,
        "y_eval": np.quantile(y, np.linspace(0.1, 0.9, m)),
        "X_eval": np.linspace(-1.5, 1.5, m)[:, None],
    }


def _right(d: dict[str, np.ndarray]) -> CensoredData:
    return CensoredData.right_censored(d["y"], censored=d["censored"])


def _upper(d: dict[str, np.ndarray]) -> float:
    return float(d["y"].max()) * 1.1


_SIGN_CASES = {
    "BoxCox": (
        "normal",
        lambda d: BoxCox(support=(0.0, _upper(d)), order=4).fit(d["y"], X=d["X"]),
    ),
    "Coxph": (
        "min_extreme_value",
        lambda d: Coxph(support=(0.0, _upper(d)), order=4).fit(_right(d), X=d["X"]),
    ),
    "Lehmann": (
        "max_extreme_value",
        lambda d: Lehmann(support=(0.0, _upper(d)), order=4).fit(_right(d), X=d["X"]),
    ),
    "Colr": (
        "logistic",
        lambda d: Colr(support=(0.0, _upper(d)), order=4).fit(d["y"], X=d["X"]),
    ),
    "Survreg": (
        "min_extreme_value",
        lambda d: Survreg(support=(float(d["y"].min()) * 0.9, _upper(d))).fit(
            _right(d), X=d["X"]
        ),
    ),
    "MLT": (
        "normal",
        lambda d: MLT(order=4, support=(0.0, _upper(d))).fit(d["y"], X=d["X"]),
    ),
}


@pytest.mark.parametrize("name", list(_SIGN_CASES))
def test_documented_shift_formula_and_sign(name, sign_data):
    """F(a(y)ᵀθ + xᵀβ), θ = theta_[:p], β = theta_[p:], equals the model CDF."""
    base, build = _SIGN_CASES[name]
    model = build(sign_data)
    assert model.base_distribution == base
    y_eval, X_eval = sign_data["y_eval"], sign_data["X_eval"]
    A = model.basis.evaluate(y_eval)
    p = A.shape[1]
    theta, beta = model.theta_[:p], model.theta_[p:]
    expected = _SIGN_BASE_CDF[base](A @ theta + X_eval @ beta)
    got = model.predict(y_eval, X_new=X_eval, what="distribution")
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)
    assert beta.shape == (1,)
    assert beta[0] < 0.0


def test_documented_lm_formula_and_sign(sign_data):
    """Φ((y − intercept_ − xᵀcoef_) / sigma_), with coef_ = −sigma_·β."""
    y = np.log(sign_data["y"])
    model = Lm(support=_support_from_y(y)).fit(y, X=sign_data["X"])
    y_eval = np.log(sign_data["y_eval"])
    X_eval = sign_data["X_eval"]
    z = (y_eval - model.intercept_ - X_eval @ model.coef_) / model.sigma_
    got = model.predict(y_eval, X_new=X_eval, what="distribution")
    np.testing.assert_allclose(got, norm.cdf(z), rtol=1e-10, atol=1e-12)
    beta = model.theta_[2:]
    np.testing.assert_allclose(model.coef_, -model.sigma_ * beta, rtol=1e-12)
    assert beta[0] < 0.0
    assert model.coef_[0] > 0.0


def test_documented_polr_formula_and_sign(sign_data):
    """P(Y ≤ k | x) = F(cutpoints_[k] + xᵀcoef_), from predict_proba."""
    y = np.digitize(sign_data["y"], np.quantile(sign_data["y"], [1 / 3, 2 / 3]))
    model = Polr().fit(y, X=sign_data["X"])
    X_eval = sign_data["X_eval"]
    eta = model.cutpoints_[None, :] + (X_eval @ model.coef_)[:, None]
    got = np.cumsum(model.predict_proba(X_eval), axis=1)[:, :-1]
    np.testing.assert_allclose(got, _logistic.cdf(eta), rtol=1e-10, atol=1e-12)
    assert model.coef_[0] < 0.0


# ---------------------------------------------------------------------------
# The wrappers read theta_ through the fitted-transformation module (#321)
# ---------------------------------------------------------------------------


class _FactoryCalled(Exception):
    """Raised by the patched factory: proves a wrapper went through it."""


def _routed_readers() -> list[tuple[str, Any]]:
    rng = np.random.default_rng(21)
    X = rng.standard_normal((60, 1))
    y = np.clip(0.5 + 0.1 * X[:, 0] + rng.normal(scale=0.1, size=60), 0.02, 0.98)
    boxcox = BoxCox(support=(0.0, 1.0)).fit(y, X=X)
    lm = Lm(support=(-0.5, 1.5)).fit(y, X=X)
    polr = Polr().fit(np.digitize(y, [0.45, 0.55]), X=X)
    return [
        ("fitted_transformation", lambda: boxcox.fitted_transformation(y[:3])),
        ("tram summary", boxcox.summary),
        ("Lm.sigma_", lambda: lm.sigma_),
        ("Lm.intercept_", lambda: lm.intercept_),
        ("Lm.coef_", lambda: lm.coef_),
        ("Polr.cutpoints_", lambda: polr.cutpoints_),
        ("Polr.coef_", lambda: polr.coef_),
        ("Polr.predict_proba", lambda: polr.predict_proba(X[:3])),
        ("Polr.summary", polr.summary),
    ]


def test_wrappers_read_theta_through_the_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No tram wrapper slices ``theta_`` itself: each builds the fitted
    transformation (#321)."""
    import mltpy.model as model_mod

    readers = _routed_readers()

    def factory(*args: Any) -> Any:
        raise _FactoryCalled

    monkeypatch.setattr(model_mod, "fitted_transformation", factory)
    for name, read in readers:
        with pytest.raises(_FactoryCalled):
            read()
            pytest.fail(f"{name} did not build the fitted transformation")
