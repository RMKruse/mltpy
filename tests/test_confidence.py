"""Tests for ``confint`` and ``confband`` on :class:`mltpy.ConditionalTransformationModel`.

Covers:

* R parity — ``confband`` on a baseline (no-covariate) MLT normal fit against
  a hand-computed delta-method band in R (``confband_baseline_*.txt``);
  ``confint`` against R's ``±z·sqrt(diag(vcov))`` for the three tram fits
  already used by :mod:`tests.test_vcov`.
* Algebraic self-consistency — ``confint`` equals the same formula applied to
  ``standard_errors``; ``confband(..., what="survivor")`` equals the
  distribution band with endpoints mirrored.
* Edge / error cases — bad ``level``/``what``/``X``, pre-fit guard, narrower
  band at a smaller confidence level.
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pytest
from scipy.stats import norm

from mltpy import MLT, CensoredData, ConvergenceWarning, NotFittedError
from mltpy._covariance import Covariance
from mltpy.constraints import ConstantRowError
from mltpy.tram import BoxCox, Colr, Coxph

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"


# ---------------------------------------------------------------------------
# R parity: confband on the baseline (no-covariate) MLT normal fit
# ---------------------------------------------------------------------------


def _load_confband_baseline():
    required = [
        REF_DIR / "confband_baseline_theta.txt",
        REF_DIR / "confband_baseline_vcov.txt",
        REF_DIR / "confband_baseline_y_grid.txt",
        REF_DIR / "mlt_normal_y.txt",
    ]
    if not all(p.exists() for p in required):
        pytest.skip(
            "confband_baseline_* or mlt_normal_y.txt not yet generated — "
            "run Rscript reference/generate_reference.R"
        )
    theta = np.loadtxt(required[0])
    p = len(theta)
    vcov = np.loadtxt(required[1]).reshape(p, p)
    y_grid = np.loadtxt(required[2])
    y_fit = np.loadtxt(required[3])
    return {"theta": theta, "vcov": vcov, "y_grid": y_grid, "y": y_fit}


@pytest.mark.parametrize(
    "what",
    ["trafo", "distribution", "survivor", "density", "hazard"],
)
def test_confband_baseline_matches_R(what):
    """Mltpy's confband on the order-4 MLT normal baseline matches R."""
    ref = _load_confband_baseline()
    ref_band_path = REF_DIR / f"confband_baseline_{what}.txt"
    if not ref_band_path.exists():
        pytest.skip(f"{ref_band_path.name} not yet generated")

    m = len(ref["y_grid"])
    ref_band = np.loadtxt(ref_band_path).reshape(m, 3)

    # Fit mltpy on the same y, order=4, support=(0,1).  The MLE converges to
    # the same theta as R (verified by tests/test_mlt.py), so vcov and the
    # resulting band match by construction.
    model = MLT(order=4, support=(0.0, 1.0)).fit(ref["y"])
    np.testing.assert_allclose(model.theta_, ref["theta"], rtol=1e-4, atol=1e-6)

    band = model.confband(ref["y_grid"], level=0.95, what=what)
    assert band.shape == (m, 3)
    # Tolerance is loose enough to absorb the small residual between mltpy's
    # MLE and R's (≈1e-6 per-coefficient difference from the two optimisers
    # converging to the same point from different starting simplices).
    np.testing.assert_allclose(band, ref_band, rtol=5e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# R parity: confint for tram fits (BoxCox, Colr, Coxph)
# ---------------------------------------------------------------------------


def _load_confint_reference(model_name: str):
    """Return dict with y, x, event (Coxph only), support, theta_R, CI_R."""
    required = [
        REF_DIR / f"vcov_{model_name}_y.txt",
        REF_DIR / f"vcov_{model_name}_x.txt",
        REF_DIR / f"vcov_{model_name}_support.txt",
        REF_DIR / f"vcov_{model_name}_theta.txt",
        REF_DIR / f"confint_{model_name}.txt",
    ]
    if not all(p.exists() for p in required):
        pytest.skip(
            f"confint_{model_name}.txt / vcov_{model_name}_* not yet "
            "generated — run Rscript reference/generate_reference.R"
        )
    theta = np.loadtxt(required[3])
    k = len(theta)
    data = {
        "y": np.loadtxt(required[0]),
        "x": np.loadtxt(required[1]).reshape(-1, 1),
        "support": tuple(np.loadtxt(required[2])),
        "theta_R": theta,
        "ci_R": np.loadtxt(required[4]).reshape(k, 2),
    }
    event_path = REF_DIR / f"vcov_{model_name}_event.txt"
    if event_path.exists():
        data["event"] = np.loadtxt(event_path).astype(int)
    return data


def _apply_mltpy_sign(ci_R: np.ndarray, p: int, beta_sign: float) -> np.ndarray:
    """Convert an R-convention CI table to mltpy's sign convention.

    mltpy always uses ``h = h_b + x'β``.  tram's ``BoxCox`` uses
    ``negative=TRUE`` (``h = h_b - x'β``), so its β is the negative of
    mltpy's.  For those rows, flip sign and swap (lower, upper).
    """
    if beta_sign == 1.0:
        return ci_R.copy()
    out = ci_R.copy()
    # For β rows: mltpy_lower = -R_upper, mltpy_upper = -R_lower
    out[p:, :] = -ci_R[p:, ::-1]
    return out


def test_confint_boxcox_matches_R():
    ref = _load_confint_reference("boxcox")
    a, b = ref["support"]
    m = BoxCox(support=(float(a), float(b)), order=4).fit(ref["y"], X=ref["x"])
    ci_mltpy = m.confint(level=0.95)
    ci_expected = _apply_mltpy_sign(ref["ci_R"], p=5, beta_sign=-1.0)
    # Require fitted theta to match R (verified elsewhere) so CI matches.
    # Tolerance accounts for the small difference between R's and mltpy's
    # optimiser-returned MLEs (the vcov formula itself is validated tighter
    # in tests/test_vcov.py).
    np.testing.assert_allclose(ci_mltpy, ci_expected, rtol=1e-3, atol=1e-3)


def test_confint_colr_matches_R():
    ref = _load_confint_reference("colr")
    a, b = ref["support"]
    m = Colr(support=(float(a), float(b)), order=4).fit(ref["y"], X=ref["x"])
    ci_mltpy = m.confint(level=0.95)
    np.testing.assert_allclose(ci_mltpy, ref["ci_R"], rtol=1e-3, atol=1e-3)


def test_confint_coxph_matches_R():
    ref = _load_confint_reference("coxph")
    a, b = ref["support"]
    cd = CensoredData.right_censored(ref["y"], censored=ref["event"] == 0)
    m = Coxph(support=(float(a), float(b)), order=4).fit(cd, X=ref["x"])
    ci_mltpy = m.confint(level=0.95)
    np.testing.assert_allclose(ci_mltpy, ref["ci_R"], rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# R parity: profile-likelihood confint for tram fits (BoxCox, Colr, Coxph)
#
# Issue #88 — extends the Wald-CI parity block above by inverting the χ²_1
# LR test in both R and mltpy and comparing the resulting (k, 2) tables on
# the same three tram fixtures.  R-side reference is emitted by
# ``.write_profile_ci_ref`` in ``reference/generate_reference.R``; the
# mltpy side calls ``confint(level=0.95, type="profile")`` from #87.
#
# Tolerance is looser than the Wald block (rtol=1e-3, atol=1e-6 vs 1e-3)
# because each side runs its own root finder over an iteratively-refit
# constrained likelihood — bracket choice and the inner auglag's tolerance
# combine into ~1e-5 noise on log-likelihood-flat coordinates.  Coxph's
# Bernstein MLE sits on the monotonicity boundary (Bs2=Bs3=Bs4); both
# implementations land on the same constrained-refit fallback there, so
# parity still holds.
# ---------------------------------------------------------------------------


def _load_profile_ci_reference(model_name: str):
    """Return y, x, support, theta_R, profile_CI_R for one tram model.

    Parallels ``_load_confint_reference`` but loads
    ``profile_ci_<model>.txt`` instead of ``confint_<model>.txt``.
    """
    required = [
        REF_DIR / f"vcov_{model_name}_y.txt",
        REF_DIR / f"vcov_{model_name}_x.txt",
        REF_DIR / f"vcov_{model_name}_support.txt",
        REF_DIR / f"vcov_{model_name}_theta.txt",
        REF_DIR / f"profile_ci_{model_name}.txt",
    ]
    if not all(p.exists() for p in required):
        pytest.skip(
            f"profile_ci_{model_name}.txt / vcov_{model_name}_* not yet "
            "generated — run Rscript reference/generate_reference.R"
        )
    theta = np.loadtxt(required[3])
    k = len(theta)
    data = {
        "y": np.loadtxt(required[0]),
        "x": np.loadtxt(required[1]).reshape(-1, 1),
        "support": tuple(np.loadtxt(required[2])),
        "theta_R": theta,
        "ci_R": np.loadtxt(required[4]).reshape(k, 2),
    }
    event_path = REF_DIR / f"vcov_{model_name}_event.txt"
    if event_path.exists():
        data["event"] = np.loadtxt(event_path).astype(int)
    return data


def test_confint_profile_boxcox_matches_R():
    """Profile CI on BoxCox(y ~ x) matches R after the β sign flip.

    mltpy parameterises ``h + x'β``; tram's ``BoxCox(negative=TRUE)`` uses
    ``h - x'β``, so its β is the negative of mltpy's.  ``_apply_mltpy_sign``
    flips the β row (here row p=5, the single covariate) before comparing.
    """
    ref = _load_profile_ci_reference("boxcox")
    a, b = ref["support"]
    m = BoxCox(support=(float(a), float(b)), order=4).fit(ref["y"], X=ref["x"])
    ci_mltpy = m.confint(level=0.95, type="profile")
    ci_expected = _apply_mltpy_sign(ref["ci_R"], p=5, beta_sign=-1.0)
    np.testing.assert_allclose(ci_mltpy, ci_expected, rtol=1e-3, atol=1e-6)


def test_confint_profile_colr_matches_R():
    """Profile CI on Colr(y ~ x) matches R (no sign flip — β is aligned)."""
    ref = _load_profile_ci_reference("colr")
    a, b = ref["support"]
    m = Colr(support=(float(a), float(b)), order=4).fit(ref["y"], X=ref["x"])
    ci_mltpy = m.confint(level=0.95, type="profile")
    np.testing.assert_allclose(ci_mltpy, ref["ci_R"], rtol=1e-3, atol=1e-6)


def test_confint_profile_coxph_matches_R():
    """Profile CI on Coxph(Surv(y, event) ~ x) matches R.

    Right-censored fit, no sign flip.  The Bernstein MLE has Bs2=Bs3=Bs4
    stacked on the monotonicity boundary — both R and mltpy land on the
    same constrained-refit fallback there, so parity still holds at the
    standard tolerance.
    """
    ref = _load_profile_ci_reference("coxph")
    a, b = ref["support"]
    cd = CensoredData.right_censored(ref["y"], censored=ref["event"] == 0)
    m = Coxph(support=(float(a), float(b)), order=4).fit(cd, X=ref["x"])
    ci_mltpy = m.confint(level=0.95, type="profile")
    np.testing.assert_allclose(ci_mltpy, ref["ci_R"], rtol=1e-3, atol=1e-6)


# ---------------------------------------------------------------------------
# Algebraic self-consistency
# ---------------------------------------------------------------------------


@pytest.fixture
def fitted_mlt():
    rng = np.random.default_rng(17)
    n = 150
    X = rng.normal(0, 1, (n, 2))
    y = 0.4 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(0, 1, n)
    return (
        MLT(order=5, support=(float(y.min() - 0.1), float(y.max() + 0.1))).fit(y, X=X),
        X,
        y,
    )


@pytest.fixture
def fitted_boxcox():
    rng = np.random.default_rng(23)
    y = rng.lognormal(size=200)
    return BoxCox(support=(float(y.min() - 0.05), float(y.max() + 0.05))).fit(y), y


def test_confint_equals_wald_formula(fitted_mlt):
    model, _, _ = fitted_mlt
    se = model.standard_errors()
    z = norm.ppf(0.975)
    expected = np.column_stack((model.theta_ - z * se, model.theta_ + z * se))
    np.testing.assert_allclose(model.confint(level=0.95), expected, atol=1e-12)


def test_confint_parm_subset(fitted_mlt):
    model, _, _ = fitted_mlt
    full = model.confint(level=0.9)
    idx = [0, 2, model.theta_.size - 1]
    subset = model.confint(level=0.9, parm=idx)
    np.testing.assert_allclose(subset, full[idx, :], atol=1e-12)


def test_confint_narrower_at_lower_level(fitted_mlt):
    model, _, _ = fitted_mlt
    ci_50 = model.confint(level=0.5)
    ci_95 = model.confint(level=0.95)
    widths_50 = ci_50[:, 1] - ci_50[:, 0]
    widths_95 = ci_95[:, 1] - ci_95[:, 0]
    assert np.all(widths_50 < widths_95)


def test_confband_distribution_vs_survivor(fitted_boxcox):
    model, y = fitted_boxcox
    a, b = model.basis.support
    grid = np.linspace(a + 0.05 * (b - a), b - 0.05 * (b - a), 40)
    band_F = model.confband(grid, what="distribution", level=0.95)
    band_S = model.confband(grid, what="survivor", level=0.95)
    # S estimate = 1 - F estimate, endpoints mirror (1-F monotone decreasing).
    np.testing.assert_allclose(band_S[:, 0], 1.0 - band_F[:, 0], atol=1e-12)
    np.testing.assert_allclose(band_S[:, 1], 1.0 - band_F[:, 2], atol=1e-12)
    np.testing.assert_allclose(band_S[:, 2], 1.0 - band_F[:, 1], atol=1e-12)


def test_confband_distribution_in_unit_interval(fitted_boxcox):
    model, y = fitted_boxcox
    a, b = model.basis.support
    grid = np.linspace(a + 1e-3, b - 1e-3, 50)
    band = model.confband(grid, what="distribution", level=0.99)
    assert np.all(band >= 0.0)
    assert np.all(band <= 1.0)
    # Lower ≤ estimate ≤ upper everywhere.
    assert np.all(band[:, 1] <= band[:, 0] + 1e-12)
    assert np.all(band[:, 0] <= band[:, 2] + 1e-12)


def test_confband_narrower_at_lower_level(fitted_boxcox):
    model, y = fitted_boxcox
    a, b = model.basis.support
    grid = np.linspace(a + 0.1, b - 0.1, 15)
    b50 = model.confband(grid, what="distribution", level=0.5)
    b95 = model.confband(grid, what="distribution", level=0.95)
    w50 = b50[:, 2] - b50[:, 1]
    w95 = b95[:, 2] - b95[:, 1]
    assert np.all(w50 < w95)


def test_confband_density_positive(fitted_boxcox):
    model, y = fitted_boxcox
    a, b = model.basis.support
    grid = np.linspace(a + 0.05 * (b - a), b - 0.05 * (b - a), 30)
    band = model.confband(grid, what="density", level=0.95)
    assert np.all(band > 0.0)
    assert np.all(band[:, 1] <= band[:, 0] + 1e-12)
    assert np.all(band[:, 0] <= band[:, 2] + 1e-12)


def test_confband_estimate_matches_predict(fitted_mlt):
    """Estimate column equals model.predict at the same grid / covariate."""
    model, X, _ = fitted_mlt
    a, b = model.basis.support
    grid = np.linspace(a + 0.1, b - 0.1, 20)
    x_row = X[0:1, :]
    for what in ("trafo", "distribution", "survivor", "density", "hazard"):
        band = model.confband(grid, X=x_row, what=what, level=0.95)
        # predict broadcasts a single covariate row by tiling.
        expected = model.predict(
            grid, X_new=np.repeat(x_row, grid.size, axis=0), what=what
        )
        np.testing.assert_allclose(band[:, 0], expected, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# Error / edge cases
# ---------------------------------------------------------------------------


class TestUnfittedGuards:
    def test_unfitted_confint_raises(self):
        m = MLT(order=3, support=(0.0, 1.0))
        with pytest.raises(NotFittedError):
            m.confint()

    def test_unfitted_confband_raises(self):
        m = MLT(order=3, support=(0.0, 1.0))
        with pytest.raises(NotFittedError):
            m.confband(np.array([0.5]))


class TestInvalidInputs:
    def setup_method(self):
        rng = np.random.default_rng(0)
        self.y = rng.uniform(0.1, 0.9, 80)
        self.model = MLT(order=4, support=(0.0, 1.0)).fit(self.y)

    @pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.5])
    def test_confint_bad_level(self, level):
        with pytest.raises(ValueError, match="level"):
            self.model.confint(level=level)

    @pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.5])
    def test_confband_bad_level(self, level):
        with pytest.raises(ValueError, match="level"):
            self.model.confband(np.array([0.5]), level=level)

    def test_confband_bad_what(self):
        with pytest.raises(ValueError, match="what"):
            self.model.confband(np.array([0.5]), what="logdistribution")

    def test_confint_bad_parm(self):
        with pytest.raises(ValueError, match="parm"):
            self.model.confint(parm=[0, 999])

    def test_confband_unexpected_X(self):
        with pytest.raises(ValueError, match="without shift covariates"):
            self.model.confband(np.array([0.5]), X=np.array([1.0]))


class TestXShapeValidation:
    def setup_method(self):
        rng = np.random.default_rng(3)
        n = 100
        self.X = rng.normal(0, 1, (n, 2))
        self.y = 0.3 * self.X[:, 0] + rng.normal(0, 1, n)
        self.model = MLT(
            order=4,
            support=(float(self.y.min() - 0.1), float(self.y.max() + 0.1)),
        ).fit(self.y, X=self.X)

    def test_missing_X_raises(self):
        with pytest.raises(ValueError, match="covariates"):
            self.model.confband(np.array([0.5]), X=None)

    def test_wrong_X_shape_raises(self):
        with pytest.raises(ValueError, match="shape"):
            self.model.confband(np.array([0.5]), X=np.zeros((1, 3)))

    def test_multi_row_X_raises(self):
        with pytest.raises(ValueError, match="shape"):
            self.model.confband(np.array([0.5, 0.6]), X=np.zeros((2, 2)))

    def test_1d_X_accepted(self):
        grid = np.linspace(self.y.min() + 0.1, self.y.max() - 0.1, 5)
        band = self.model.confband(grid, X=np.array([0.0, 0.0]))
        assert band.shape == (5, 3)


def test_confband_intercept_only_no_X():
    rng = np.random.default_rng(5)
    y = rng.uniform(0.1, 0.9, 120)
    model = MLT(order=3, support=(0.0, 1.0)).fit(y)
    grid = np.linspace(0.1, 0.9, 10)
    # X=None works when the model was fit without covariates.
    band = model.confband(grid, X=None, what="distribution")
    assert band.shape == (10, 3)


# ---------------------------------------------------------------------------
# Profile-likelihood confidence intervals (issue #87)
#
# Inverts the χ²_1 likelihood-ratio test for each requested parameter to get
# a CI that respects the curvature of the log-likelihood (unlike the Wald
# interval, which assumes quadratic behaviour at the MLE).
# ---------------------------------------------------------------------------


def _load_profile_ci_baseline():
    required = [
        REF_DIR / "profile_ci_baseline.txt",
        REF_DIR / "mlt_normal_y.txt",
    ]
    if not all(p.exists() for p in required):
        pytest.skip(
            "profile_ci_baseline.txt or mlt_normal_y.txt not yet generated — "
            "run Rscript reference/generate_reference.R"
        )
    y_fit = np.loadtxt(required[1])
    ci_ref = np.loadtxt(required[0]).reshape(-1, 2)
    return {"y": y_fit, "ci": ci_ref}


def test_confint_type_wald_matches_default():
    """type='wald' must reproduce today's default Wald CI bit-for-bit."""
    ref = _load_profile_ci_baseline()  # reuses mlt_normal_y for the baseline fit
    model = MLT(order=4, support=(0.0, 1.0)).fit(ref["y"])
    ci_default = model.confint(level=0.95)
    ci_wald = model.confint(level=0.95, type="wald")
    np.testing.assert_array_equal(ci_wald, ci_default)


def test_confint_invalid_type_raises():
    """Unknown type values raise ValueError listing the accepted set."""
    ref = _load_profile_ci_baseline()
    model = MLT(order=4, support=(0.0, 1.0)).fit(ref["y"])
    with pytest.raises(ValueError, match=r"\{'wald', 'profile'\}"):
        model.confint(type="garbage")  # type: ignore[arg-type]


def test_confint_profile_baseline_matches_R():
    """Profile-CI on the order-4 no-covariate baseline matches R mlt.

    Reference is produced by inverting the χ²_1 LR test in R via
    ``mlt(..., fixed = c(name = value))`` re-fits — see the
    ``profile_ci_baseline`` block in ``reference/generate_reference.R``.
    """
    ref = _load_profile_ci_baseline()
    model = MLT(order=4, support=(0.0, 1.0)).fit(ref["y"])
    ci = model.confint(level=0.95, type="profile")
    assert ci.shape == ref["ci"].shape
    np.testing.assert_allclose(ci, ref["ci"], rtol=1e-3, atol=1e-6)


def test_confint_profile_bracket_failure_raises():
    """Bracket search that cannot widen far enough must raise actionably.

    Shrinks the initial bracket multiplier to a tiny value and caps the
    doubling budget at 1 so the search has no realistic chance of seeing
    a sign change.  The error message must name the parameter index and
    report the largest ``|f|`` value seen — both are needed for users to
    diagnose whether the issue is a vanishingly small SE or a parameter
    pinned against the monotonicity boundary.
    """
    ref = _load_profile_ci_baseline()
    model = MLT(order=4, support=(0.0, 1.0)).fit(ref["y"])
    # Squeeze the bracket so f never crosses zero within the budget.
    model._PROFILE_BRACKET_INIT = 1e-12
    model._PROFILE_BRACKET_MAX_DOUBLINGS = 1
    with pytest.raises(RuntimeError, match=r"parameter 0.*\|f\|"):
        model.confint(level=0.95, parm=[0], type="profile")


def test_confint_profile_parm_subset():
    """parm= restricts the (k, 2) output to the requested indices only.

    Cuts the 5-parameter baseline down to indices [0, 2] — the resulting
    rows must match the full profile-CI at those same indices, both in
    shape and value.
    """
    ref = _load_profile_ci_baseline()
    model = MLT(order=4, support=(0.0, 1.0)).fit(ref["y"])
    subset = model.confint(level=0.95, parm=[0, 2], type="profile")
    assert subset.shape == (2, 2)
    # The R fixture covers all p=5 parameters; rows 0 and 2 are what we
    # asked for.  Tolerance matches the full-parity test.
    np.testing.assert_allclose(subset, ref["ci"][[0, 2], :], rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("what", ["density", "hazard"])
def test_confband_density_hazard_unclipped(what):
    """Bands and predictions evaluate the same normal model beyond ±30."""
    rng = np.random.default_rng(11)
    model = MLT(order=4, support=(0.0, 1.0)).fit(rng.uniform(0.1, 0.9, 100))
    model.theta_ = np.linspace(-50.0, 50.0, model.theta_.size)
    grid = np.linspace(0.01, 0.99, 25)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        band = model.confband(grid, what=what, level=0.95)
    assert np.all(np.isfinite(band))
    h = model.predict(grid, what="trafo")
    expected = norm.logpdf(h) + np.log(100.0)
    if what == "hazard":
        expected -= norm.logsf(h)
    np.testing.assert_allclose(band[:, 0], np.exp(expected), rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        model.predict(grid, what="log" + what), expected, rtol=1e-12
    )


@pytest.mark.parametrize("tail", [1e8, 1e10])
def test_normal_hazard_band_retains_tail_sensitivity(tail, monkeypatch):
    y = np.linspace(0.1, 0.9, 20)
    X = np.tile([[-1.0], [1.0]], (10, 1))
    model = MLT(order=1, support=(0.0, 1.0)).fit(y, X=X)
    model.theta_ = np.array([0.0, 1.0, 0.0])
    # Isolate shift uncertainty: d log(hazard)/d beta ~ 1/h, Var(beta)=h².
    # The covariance module's result is scripted: as a Hessian, diag(1e20,
    # 1e20, 1/tail²) is computationally singular for R's solve() even after
    # vcov.mlt's ridge (ADR 0014), and this test is about the band's tail
    # arithmetic, not about inverting H.
    cov = np.diag([1e-20, 1e-20, tail**2])
    scripted = Covariance(matrix=cov, form="inverse", ridge_message=None, refused=False)
    monkeypatch.setattr("mltpy.model.covariance", lambda *a, **k: scripted)
    band = model.confband(
        np.array([0.5]), X=np.array([1.0]), what="hazard", offset=np.array([tail - 0.5])
    )
    z = norm.ppf(0.975)
    np.testing.assert_allclose(band[0], tail * np.exp([0.0, -z, z]), rtol=1e-12)


# ---------------------------------------------------------------------------
# Profile-CI robustness (issue #89): bracket diagnostics and inner-fit
# failure handling.
#
# Issue #89 made ``parm=None`` calls survive the failure of any single
# parameter (warn + ±inf for an unbracketable side, NaN for an inner-fit
# failure), while explicit ``parm=[j]`` calls still raise so the caller can
# debug the one parameter they asked for.  #207 removed #89's separate
# "boundary" kind (±inf on pin drift): an unhonoured pin is a gate failure
# like any other unverified refit, identically on every solver.
# ---------------------------------------------------------------------------


@pytest.fixture
def small_mlt_for_profile():
    """A small BoxCox fit used as the host for monkey-patched profile-loglik
    experiments.  BoxCox on lognormal data with N=120 converges interior
    (Wald + profile both succeed without any boundary or KKT issues), so
    the un-patched inner refits stay finite — letting the tests below
    isolate the patched-index failure path from background noise.
    Order-4 yields a 5-row theta_ vector before any covariate β.
    """
    rng = np.random.default_rng(8917)
    y = rng.lognormal(size=120)
    return BoxCox(
        order=4,
        support=(float(y.min() - 0.05), float(y.max() + 0.05)),
    ).fit(y)


def test_profile_ci_parm_none_warns_and_returns_inf_when_one_param_unbracketable(
    small_mlt_for_profile, monkeypatch
):
    """parm=None with one un-bracketable parameter → warn + ±inf row;
    finite endpoints in the other rows; call does not raise.

    Manufactures the failure by patching ``_profile_loglik_at`` to return
    the unrestricted MLE log-likelihood whenever ``j == 0`` (perfectly flat
    profile → f(v) = -χ²_crit < 0 for every v → bracket-search exhausts).
    The other indices use the genuine pinned refit and bracket normally.
    """
    model = small_mlt_for_profile
    ll_hat = float(model.result_.log_likelihood)
    real_loglik_at = model._profile_loglik_at

    def patched(j, v):
        if j == 0:
            return ll_hat  # perfectly flat → never crosses the LR threshold
        return real_loglik_at(j, v)

    monkeypatch.setattr(model, "_profile_loglik_at", patched)

    with pytest.warns(ConvergenceWarning, match=r"parameter 0\b"):
        ci = model.confint(level=0.95, type="profile")

    assert ci.shape == (model.theta_.size, 2)
    # The flat-profile row should be unbounded on both sides; explicit ±inf
    # (not NaN) per #89 because the failure mode is "no bracket", not
    # "inner fit non-convergent".
    assert ci[0, 0] == -np.inf
    assert ci[0, 1] == np.inf
    # Remaining rows finite — proves the call did not abort on the failure.
    assert np.all(np.isfinite(ci[1:, :]))


def test_profile_ci_parm_explicit_unbracketable_raises_with_diagnostic(
    small_mlt_for_profile, monkeypatch
):
    """parm=[j] singleton + un-bracketable parameter → RuntimeError whose
    message names j, the largest |f| observed, and the widest bracket
    multiplier tried.  Matches #89 acceptance criterion 3: explicit
    parm requests get the hard failure so the caller can debug.
    """
    model = small_mlt_for_profile
    ll_hat = float(model.result_.log_likelihood)
    real_loglik_at = model._profile_loglik_at

    def patched(j, v):
        if j == 0:
            return ll_hat
        return real_loglik_at(j, v)

    monkeypatch.setattr(model, "_profile_loglik_at", patched)

    with pytest.raises(RuntimeError) as excinfo:
        model.confint(level=0.95, type="profile", parm=[0])
    msg = str(excinfo.value)
    assert "parameter 0" in msg
    # Largest |f| reported (already in the MVP message).
    assert "largest |f|" in msg
    # New per-#89: widest bracket multiplier surfaced for caller to widen.
    assert "widest bracket multiplier" in msg


@pytest.mark.parametrize("failing_index", [0, 2])
def test_profile_ci_convergence_warning_names_parameter_index(
    small_mlt_for_profile, monkeypatch, failing_index
):
    """Every ConvergenceWarning emitted on the parm=None path must include
    the literal parameter index in its message — #89 acceptance criterion 5.

    Captures all warnings and checks that for the chosen failing index
    both the lower- and upper-side warnings name it.  Parametrized so the
    assertion does not pass vacuously when ``failing_index == 0`` happens
    to match an unrelated zero literal elsewhere in the text.
    """
    model = small_mlt_for_profile
    ll_hat = float(model.result_.log_likelihood)
    real_loglik_at = model._profile_loglik_at

    def patched(j, v):
        if j == failing_index:
            return ll_hat
        return real_loglik_at(j, v)

    monkeypatch.setattr(model, "_profile_loglik_at", patched)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.confint(level=0.95, type="profile")

    relevant = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    # Two warnings (lower + upper) for the failing parameter; none for
    # the others (otherwise the test would not isolate the assertion).
    assert len(relevant) == 2, (
        f"expected 2 warnings for parameter {failing_index}, got "
        f"{[str(w.message) for w in relevant]}"
    )
    needle = f"parameter {failing_index}"
    for w in relevant:
        assert needle in str(w.message), (
            f"warning did not name parameter {failing_index}: {w.message}"
        )


def test_profile_ci_inner_failure_under_parm_explicit_raises(
    small_mlt_for_profile, monkeypatch
):
    """An inner-fit failure under parm=[j] re-raises RuntimeError naming the
    parameter — #89 acceptance criterion 1, strict side: an explicit caller
    gets the hard failure to inspect.
    """
    from mltpy.model import _ProfileInnerFailure

    model = small_mlt_for_profile
    real_loglik_at = model._profile_loglik_at

    def patched(j, v):
        if j == 0:
            raise _ProfileInnerFailure(j=j, diagnostic="synthetic unverified refit")
        return real_loglik_at(j, v)

    monkeypatch.setattr(model, "_profile_loglik_at", patched)

    with pytest.raises(RuntimeError, match=r"inner-fit failure for parameter 0"):
        model.confint(level=0.95, type="profile", parm=[0])


# ---------------------------------------------------------------------------
# Profile refits pass the gate (issue #207, package P8 of the optimizer
# remediation plan).
#
# Contract: §5 of #179 (every fixed-parameter refit passes the finite-
# likelihood, feasibility and first-order gates with the pin in the checked
# problem, on every solver; a missing or inconclusive certificate is a
# failure) and decision 10 of #184 (warm starts, no multistart, endpoints are
# local, "better solution found" when a verified refit beats the MLE).
#
# Refit results are manipulated by wrapping ``mltpy.model._optimize``: the
# real refit runs, then a transform rewrites the fields under test.  Refits
# are recognised by their ``theta_start`` keyword (only profile refits pass
# one).  The 1e-4 nats-per-unit-weight tolerance was agreed on #207.
# ---------------------------------------------------------------------------

PROFILE_SOLVERS = ["auglag", "slsqp", "trust-constr"]
KINK_REASON = "kink certificate: pass/fail depends on activity threshold"


def _boxcox_for_profile(solver):
    """The ``small_mlt_for_profile`` data, fitted with ``solver``."""
    from mltpy import OptimizerConfig

    rng = np.random.default_rng(8917)
    y = rng.lognormal(size=120)
    return BoxCox(
        order=4,
        support=(float(y.min() - 0.05), float(y.max() + 0.05)),
        optimizer_config=OptimizerConfig(solver=solver, random_state=0),
    ).fit(y)


def _patch_refits(monkeypatch, transform, *, only_j=None):
    """Rewrite profile-refit results with ``transform(result, j, v)``.

    Returns the list of ``(j, v, theta_start)`` seen, so tests can inspect
    what the refits were asked to do.
    """
    import mltpy.model as pm

    real = pm._optimize
    seen = []

    def wrapped(*args, **kwargs):
        result = real(*args, **kwargs)
        start = kwargs.get("theta_start")
        if start is None:
            return result
        ((j, v),) = kwargs["config"].fixed_params.items()
        seen.append((j, v, start.copy()))
        if only_j is None or j == only_j:
            return transform(result, j, v)
        return result

    monkeypatch.setattr(pm, "_optimize", wrapped)
    return seen


def _forbid_brentq(monkeypatch):
    """Fail if any interval root search starts (it would use refit values)."""
    import mltpy.model as pm

    def no_brentq(*args, **kwargs):
        raise AssertionError("interval construction started")

    monkeypatch.setattr(pm, "brentq", no_brentq)


def _with_certificate(kind):
    """Transform giving a refit a failed, missing or nonfinite certificate."""

    def transform(result, j, v):
        if kind == "rejected":
            result.verification = {
                "verdict": "rejected",
                "reason": "first-order gates fail at every activity threshold",
            }
            result.converged = False
        elif kind == "inconclusive_kink":
            result.verification = {"verdict": "inconclusive", "reason": KINK_REASON}
            result.converged = False
        elif kind == "unhonoured_pin":
            # A pin the refit could not honour violates its equality row.
            result.theta = result.theta.copy()
            result.theta[j] = v + 1.0
            result.verification = {
                "verdict": "rejected",
                "reason": "primal violation > 1e-8",
            }
            result.converged = False
        elif kind == "missing":
            result.verification = None
            result.converged = False
        elif kind == "missing_but_converged":
            # A converged flag without a certificate is still not evidence.
            result.verification = None
        elif kind == "nonfinite_likelihood":
            result.log_likelihood = -np.inf
        else:
            raise ValueError(kind)
        return result

    return transform


CERTIFICATE_FAILURES = [
    "rejected",
    "inconclusive_kink",
    "unhonoured_pin",
    "missing",
    "missing_but_converged",
    "nonfinite_likelihood",
]


@pytest.mark.parametrize("kind", CERTIFICATE_FAILURES)
@pytest.mark.parametrize("solver", PROFILE_SOLVERS)
def test_profile_unverified_refit_raises_before_interval(solver, kind, monkeypatch):
    """Every backend: a failed or missing refit certificate raises the
    inner-fit failure before any interval is built (§5 of #179)."""
    model = _boxcox_for_profile(solver)
    _patch_refits(monkeypatch, _with_certificate(kind), only_j=0)
    _forbid_brentq(monkeypatch)
    with pytest.raises(RuntimeError, match=r"inner-fit failure for parameter 0"):
        model.confint(level=0.95, type="profile", parm=[0])


@pytest.mark.parametrize("solver", PROFILE_SOLVERS)
def test_profile_unverified_refit_gives_nan_row_under_parm_none(solver, monkeypatch):
    """Under parm=None an unverified refit warns and writes NaN — never an
    endpoint, and never ±inf, on every solver (pin drift included)."""
    model = _boxcox_for_profile(solver)
    _patch_refits(monkeypatch, _with_certificate("unhonoured_pin"), only_j=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        ci = model.confint(level=0.95, type="profile")
    assert np.isnan(ci[0]).all()
    assert np.isfinite(ci[1:]).all()
    texts = [str(w.message) for w in caught if w.category is ConvergenceWarning]
    assert len(texts) == 2
    for text in texts:
        assert "inner-fit failure for parameter 0" in text
        assert "unverified" in text
        assert "primal violation" in text


def test_profile_inner_failure_message_carries_verdict_and_solver_message(
    monkeypatch,
):
    """The raised failure names the pin, the verdict, the reason and the
    backend message, so an unverified refit can be diagnosed."""
    model = _boxcox_for_profile("slsqp")
    _patch_refits(monkeypatch, _with_certificate("inconclusive_kink"))
    from mltpy.model import _ProfileInnerFailure

    with pytest.raises(_ProfileInnerFailure) as excinfo:
        model._profile_loglik_at(1, float(model.theta_[1]))
    text = str(excinfo.value)
    assert excinfo.value.j == 1
    assert "verdict 'inconclusive'" in text
    assert "kink certificate: pass/fail depends" in text
    assert "solver message:" in text


@pytest.mark.parametrize("parm", [None, [1]])
@pytest.mark.parametrize("solver", PROFILE_SOLVERS)
def test_profile_better_solution_found_raises(solver, parm, monkeypatch):
    """A verified refit beating the MLE beyond 1e-4 nats per unit weight
    raises "better solution found" for any parm (decision 10 of #184): the
    reference likelihood of every interval would be wrong."""
    model = _boxcox_for_profile(solver)
    ll_hat = float(model.result_.log_likelihood)
    W = float(model.n_obs_)

    def better(result, j, v):
        assert result.converged
        result.log_likelihood = ll_hat + 2e-4 * W
        return result

    # Every refit is "better", so the first one evaluated must raise: under
    # parm=None that is parameter 0, and it is not turned into a NaN row.
    _patch_refits(monkeypatch, better)
    _forbid_brentq(monkeypatch)
    first = 0 if parm is None else 1
    with pytest.raises(
        RuntimeError, match=rf"better solution found for parameter {first}"
    ):
        model.confint(level=0.95, type="profile", parm=parm)


@pytest.mark.parametrize(
    ("excess", "raises"),
    [(0.0, False), (0.5e-4, False), (0.99e-4, False), (1.01e-4, True), (1.0, True)],
)
def test_profile_better_solution_threshold(excess, raises, monkeypatch):
    """Excesses up to 1e-4 nats per unit weight are same-basin noise and
    are returned as computed; beyond it the refit raises."""
    model = _boxcox_for_profile("auglag")
    ll_hat = float(model.result_.log_likelihood)
    target = ll_hat + excess * float(model.n_obs_)

    def shifted(result, j, v):
        result.log_likelihood = target
        return result

    _patch_refits(monkeypatch, shifted)
    v = float(model.theta_[1])
    if raises:
        with pytest.raises(RuntimeError, match="better solution found"):
            model._profile_loglik_at(1, v)
    else:
        assert model._profile_loglik_at(1, v) == target


def test_profile_better_solution_threshold_uses_total_weight(monkeypatch):
    """The tolerance is per unit of *total weight*: tripling every weight
    triples the allowed excess in nats (original likelihood units)."""
    rng = np.random.default_rng(8917)
    y = rng.lognormal(size=120)
    model = BoxCox(order=4, support=(float(y.min() - 0.05), float(y.max() + 0.05))).fit(
        y, weights=np.full(y.size, 3.0)
    )
    ll_hat = float(model.result_.log_likelihood)
    W = 3.0 * y.size

    def shifted(excess):
        def transform(result, j, v):
            result.log_likelihood = ll_hat + excess
            return result

        return transform

    _patch_refits(monkeypatch, shifted(0.9e-4 * W))
    model._profile_loglik_at(1, float(model.theta_[1]))
    _patch_refits(monkeypatch, shifted(1.1e-4 * W))
    with pytest.raises(RuntimeError, match="better solution found"):
        model._profile_loglik_at(1, float(model.theta_[1]))


@pytest.mark.parametrize("solver", PROFILE_SOLVERS)
def test_profile_verified_refit_with_raw_failure_gives_interval(solver, monkeypatch):
    """Raw backend failure at a verified point does not disqualify the
    refit: the interval equals the one built without the raw failure."""
    model = _boxcox_for_profile(solver)
    expected = model.confint(level=0.95, type="profile", parm=[0, 1])

    def raw_failure(result, j, v):
        assert result.converged
        result.raw_success = False
        result.raw_status = 9
        result.solver_message = "synthetic raw backend failure"
        return result

    seen = _patch_refits(monkeypatch, raw_failure)
    ci = model.confint(level=0.95, type="profile", parm=[0, 1])
    assert seen
    np.testing.assert_array_equal(ci, expected)


@pytest.mark.parametrize("solver", PROFILE_SOLVERS)
def test_profile_boundary_mle_gives_r_interval_on_every_solver(solver, monkeypatch):
    """Valid boundary case: Coxph's MLE has Bs2=Bs3=Bs4 on the monotonicity
    boundary, so pinned refits carry active inequality rows.  Every refit
    passes the gate and the intervals match R on all three solvers."""
    from mltpy import OptimizerConfig

    ref = _load_profile_ci_reference("coxph")
    a, b = ref["support"]
    cd = CensoredData.right_censored(ref["y"], censored=ref["event"] == 0)
    m = Coxph(
        support=(float(a), float(b)),
        order=4,
        optimizer_config=OptimizerConfig(solver=solver, random_state=0),
    ).fit(cd, X=ref["x"])
    verdicts = []

    def record(result, j, v):
        verdicts.append(result.verification["verdict"])
        return result

    _patch_refits(monkeypatch, record)
    ci = m.confint(level=0.95, type="profile")
    assert verdicts and set(verdicts) == {"verified"}
    np.testing.assert_allclose(ci, ref["ci_R"], rtol=1e-3, atol=1e-6)


def test_profile_pinned_fit_gives_interval():
    """Valid pinned case: a fit with ``lower`` pinning theta_[0] profiles a
    free coefficient through refits that carry both pins.  On every solver
    the endpoints solve 2(ℓ̂ − ℓ_p(v)) = χ²₁(0.95), and the solvers agree."""
    from scipy.stats import chi2

    from mltpy import OptimizerConfig

    rng = np.random.default_rng(8917)
    y = rng.lognormal(size=120)
    crit = float(chi2.ppf(0.95, df=1))
    intervals = []
    for solver in PROFILE_SOLVERS:
        model = BoxCox(
            order=4,
            support=(float(y.min() - 0.05), float(y.max() + 0.05)),
            optimizer_config=OptimizerConfig(solver=solver, random_state=0, lower=-3.0),
        ).fit(y)
        assert model.result_.converged
        ci = model.confint(level=0.95, type="profile", parm=[2])
        assert ci[0, 0] < model.theta_[2] < ci[0, 1]
        ll_hat = float(model.result_.log_likelihood)
        for v in ci[0]:
            lr = 2.0 * (ll_hat - model._profile_loglik_at(2, float(v)))
            assert lr == pytest.approx(crit, abs=1e-4)
        intervals.append(ci)
    for ci in intervals[1:]:
        np.testing.assert_allclose(ci, intervals[0], rtol=1e-6)


@pytest.mark.filterwarnings("ignore:Hessian is not invertible:UserWarning")
@pytest.mark.parametrize("solver", PROFILE_SOLVERS)
def test_profile_laplace_kink_refits_give_an_interval(solver):
    """Laplace on five exact points: pinned refits land on an exact-row kink,
    where the kink certificate verifies them (ADR 0018, Decision 8). The
    endpoints solve 2(ℓ̂ − ℓ_p(v)) = χ²₁(0.95) for a profile likelihood
    computed here from the closed form h = θ₀(1 − y) + θ₁ y."""
    from scipy.optimize import minimize_scalar
    from scipy.stats import chi2

    from mltpy import OptimizerConfig

    y = np.array([0.1, 0.3, 0.45, 0.7, 0.9])
    model = MLT(
        order=1,
        support=(0.0, 1.0),
        base_distribution="laplace",
        optimizer_config=OptimizerConfig(solver=solver, random_state=0),
    ).fit(y)
    assert model.result_.verification["certificate"] == "kink"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        ci = model.confint(level=0.95, type="profile")

    def profile(j, v):
        # Convex in the free coefficient: θ₀ < θ₁ bounds it on one side.
        def nll(t):
            lo, hi = (v, t) if j == 0 else (t, v)
            h = lo * (1 - y) + hi * y
            return float(np.sum(np.log(2) + np.abs(h)) - y.size * np.log(hi - lo))

        span = (v + 1e-9, v + 60.0) if j == 0 else (v - 60.0, v - 1e-9)
        # The minimum may sit on a kink, so search the breakpoints too.
        kinks = -v * (1 - y) / y if j == 0 else -v * y / (1 - y)
        breaks = [t for t in kinks if span[0] < t < span[1]]
        smooth = minimize_scalar(
            nll, bounds=span, method="bounded", options={"xatol": 1e-12}
        )
        return -min([smooth.fun, *map(nll, breaks)])

    crit = float(chi2.ppf(0.95, df=1))
    ll_hat = float(model.result_.log_likelihood)
    for j in (0, 1):
        assert ci[j, 0] < model.theta_[j] < ci[j, 1]
        for v in ci[j]:
            assert 2 * (ll_hat - profile(j, float(v))) == pytest.approx(crit, abs=1e-6)


def test_profile_refits_warm_start_from_mle_with_pin(monkeypatch):
    """Refits start at theta_ with entry j replaced by the pin (decision 10
    of #184) and run no multistart beyond the configured failure retries."""
    model = _boxcox_for_profile("auglag")
    seen = _patch_refits(monkeypatch, lambda result, j, v: result)
    model.confint(level=0.95, type="profile", parm=[2])
    assert seen
    for j, v, start in seen:
        expected = model.theta_.copy()
        expected[j] = v
        np.testing.assert_array_equal(start, expected)


# ---------------------------------------------------------------------------
# Profile refits with no usable candidate are inner-fit failures (issue #230).
#
# Since #217, ``_optimize`` raises RuntimeError("... no finite, feasible
# candidate ...") when no attempt is usable.  A RuntimeError from the
# optimiser is a convergence failure, so such a refit is an inner-fit failure
# for (j, v) under the #207 contract.  ValueError, TypeError and
# NotImplementedError (unsupported configurations) are not converted.
#
# ``_no_usable_candidate`` forces the failure through the real restart loop:
# during the targeted refits every candidate ranks as unusable, so the
# optimiser raises its own error on every solver.
# ---------------------------------------------------------------------------

NO_CANDIDATE = "no finite, feasible candidate"


def _no_usable_candidate(monkeypatch, model, *, j, side):
    """Make the refits of ``theta_[j]`` on ``side`` find no usable candidate."""
    import mltpy.model as pm
    import mltpy.optimizer as po

    real_optimize = pm._optimize
    real_rank = po._candidate_rank
    theta_hat = float(model.theta_[j])
    forced = False

    def rank(nll, evidence):
        return (2, np.inf) if forced else real_rank(nll, evidence)

    def wrapped(*args, **kwargs):
        nonlocal forced
        start = kwargs.get("theta_start")
        if start is not None:
            ((jj, v),) = kwargs["config"].fixed_params.items()
            on_side = v < theta_hat if side == "lower" else v > theta_hat
            if jj == j and on_side:
                forced = True
                try:
                    return real_optimize(*args, **kwargs)
                finally:
                    forced = False
        return real_optimize(*args, **kwargs)

    monkeypatch.setattr(po, "_candidate_rank", rank)
    monkeypatch.setattr("mltpy._attempt._candidate_rank", rank)
    monkeypatch.setattr(pm, "_optimize", wrapped)


@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize("solver", PROFILE_SOLVERS)
def test_profile_no_usable_candidate_gives_nan_side_under_parm_none(
    solver, side, monkeypatch
):
    """Under parm=None a refit with no usable candidate writes NaN on that
    side only and warns naming the parameter and side, on every solver."""
    model = _boxcox_for_profile(solver)
    _no_usable_candidate(monkeypatch, model, j=0, side=side)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        ci = model.confint(level=0.95, type="profile")
    failed = 0 if side == "lower" else 1
    assert np.isnan(ci[0, failed])
    assert np.isfinite(ci[0, 1 - failed])
    assert np.isfinite(ci[1:]).all()
    texts = [str(w.message) for w in caught if w.category is ConvergenceWarning]
    assert len(texts) == 1
    assert f"inner-fit failure for parameter 0 on the {side} side" in texts[0]
    assert NO_CANDIDATE in texts[0]


@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize("solver", PROFILE_SOLVERS)
def test_profile_no_usable_candidate_raises_under_explicit_parm(
    solver, side, monkeypatch
):
    """An explicit parm raises RuntimeError naming the parameter and side,
    with the optimiser's own error as ``__cause__``."""
    model = _boxcox_for_profile(solver)
    _no_usable_candidate(monkeypatch, model, j=1, side=side)
    with pytest.raises(
        RuntimeError, match=rf"inner-fit failure for parameter 1 on the {side} side"
    ) as excinfo:
        model.confint(level=0.95, type="profile", parm=[1])
    assert NO_CANDIDATE in str(excinfo.value)
    cause = excinfo.value.__cause__
    # The optimiser's explicit failure: a RuntimeError (its private
    # _NoUsableCandidate subclass on the restart-loop path, ADR 0016).
    assert isinstance(cause, RuntimeError)
    assert NO_CANDIDATE in str(cause)


def test_profile_loglik_at_chains_optimiser_runtime_error(monkeypatch):
    """The inner failure is for (j, v), chained from the optimiser's error,
    and its diagnostic carries the pin and the original message."""
    from mltpy.model import _ProfileInnerFailure

    model = _boxcox_for_profile("slsqp")
    v = float(model.theta_[1]) - 1.0
    _no_usable_candidate(monkeypatch, model, j=1, side="lower")
    with pytest.raises(_ProfileInnerFailure) as excinfo:
        model._profile_loglik_at(1, v)
    assert excinfo.value.j == 1
    original = excinfo.value.__cause__
    assert isinstance(original, RuntimeError)
    assert NO_CANDIDATE in str(original)
    assert str(original) in excinfo.value.diagnostic
    assert f"theta[1]={v:.6g}" in excinfo.value.diagnostic


@pytest.mark.parametrize("parm", [None, [0]])
@pytest.mark.parametrize("exc_type", [ValueError, TypeError])
def test_profile_refit_value_and_type_errors_propagate(exc_type, parm, monkeypatch):
    """Bad input from a refit (a pin conflict, a wrong type) is not an
    inner-fit failure: it propagates unchanged for any parm."""
    import mltpy.model as pm

    model = _boxcox_for_profile("auglag")
    error = exc_type("fixed_params conflicts with lower; got 0: 1.0")

    def raising(*args, **kwargs):
        raise error

    monkeypatch.setattr(pm, "_optimize", raising)
    with pytest.raises(exc_type) as excinfo:
        model.confint(level=0.95, type="profile", parm=parm)
    assert excinfo.value is error


@pytest.mark.parametrize("parm", [None, [0]])
def test_profile_interaction_model_still_raises_not_implemented(parm):
    """NotImplementedError subclasses RuntimeError but means an unsupported
    configuration, not a convergence failure: profile intervals on an
    interaction model raise it for any parm instead of writing NaN rows."""
    from mltpy import ConditionalTransformationModel, OptimizerConfig
    from mltpy.basis import BernsteinBasis, InteractionBasis

    rng = np.random.default_rng(146)
    model = ConditionalTransformationModel(
        basis=InteractionBasis(
            BernsteinBasis(order=2, support=(0.1, 5.0)),
            BernsteinBasis(order=1, support=(0.0, 1.0)),
        ),
        optimizer_config=OptimizerConfig(random_state=0),
    ).fit(rng.uniform(0.2, 4.9, 100), rng.uniform(size=(100, 1)))
    assert model.result_.converged
    with pytest.raises(NotImplementedError, match="not supported with Interaction"):
        model.confint(level=0.95, type="profile", parm=parm)


def _support_floor_fit(solver: str, X: np.ndarray | None = None) -> MLT:
    from mltpy import OptimizerConfig

    y = np.random.default_rng(0).exponential(size=40)
    if X is not None:
        y = np.random.default_rng(1).exponential(scale=np.where(X[:, 0] == 1, 0.5, 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return MLT(
            order=3,
            support=(0.0, float(y.max() + 0.1)),
            base_distribution="exponential",
            optimizer_config=OptimizerConfig(solver=solver, random_state=0),
        ).fit(y, X)


@pytest.fixture(scope="module", params=["auglag", "slsqp", "trust-constr"])
def support_floor_witness(request):
    """The #257 witness: an unconditional exponential fit (n = 40, order 3)
    whose θ̂₀ sits on the support floor θ₀ ≥ 0, with a singular Hessian.

    Before #262 a ridge SE of about 500 put the first lower bracket point
    near −1500, past the floor that θ₀ ≥ 0 and monotonicity impose on every
    basis coefficient: slsqp and trust-constr gave ``nan`` with a warning on
    each lower side (θ₀'s refit raised ``ConstantRowError``), and auglag,
    whose active-set SE for θ₀ is exactly 0, raised. Two tests pinned that
    ``nan`` and that error; ADR 0010 Decision 11 replaces both on purpose.
    """
    return _support_floor_fit(request.param)


@pytest.fixture(scope="module", params=["auglag", "slsqp", "trust-constr"])
def binary_floor_witness(request):
    """A conditional binary-x witness: both support rows θ₀ ≥ 0 and
    θ₀ + β ≥ 0 are active at θ̂ = (0, …, β̂ = 0)."""
    X = np.repeat([0.0, 1.0], 30)[:, None]
    return _support_floor_fit(request.param, X)


def _profile_quietly(model, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # SciPy warnings in refits
        warnings.simplefilter("error", ConvergenceWarning)
        return model.confint(level=0.95, type="profile", **kwargs)


def test_profile_witness_theta0_interval_is_floor_to_analytic(support_floor_witness):
    """ℓ_p is linear in θ₀ on the exponential base: shifting θ_b by v in
    parallel keeps every h′ and lowers every h by v, so ℓ_p(v) = ℓ̂ − W·v and
    the interval is [floor, χ²₁/(2W)] with W = 40."""
    from scipy.stats import chi2

    model = support_floor_witness
    assert model.result_.verification["verdict"] == "verified"
    assert abs(model.theta_[0]) < 1e-8
    ci = _profile_quietly(model, parm=[0])
    assert ci[0, 0] == 0.0
    np.testing.assert_allclose(ci[0, 1], chi2.ppf(0.95, df=1) / 80, rtol=0, atol=1e-6)


def test_profile_witness_every_basis_coefficient_is_finite(support_floor_witness):
    """θ₁–θ₃ have finite lower sides inside [0, θ̂_j], with no warning."""
    model = support_floor_witness
    ci = _profile_quietly(model)
    assert np.isfinite(ci).all()
    assert np.all(ci[1:, 0] > 0.0)
    assert np.all(ci[:, 0] <= model.theta_ + 1e-8)
    assert np.all(ci[:, 1] >= model.theta_)


def test_profile_witness_intervals_agree_across_solvers():
    cis = [_profile_quietly(_support_floor_fit(s)) for s in ("auglag", "slsqp")]
    np.testing.assert_allclose(cis[0], cis[1], rtol=0, atol=1e-5)


def test_profile_witness_auglag_zero_se_seeds_the_far_side():
    """auglag's active-set covariance holds θ₀ on the floor: its SE is
    exactly 0, which the bracket search used to refuse."""
    model = _support_floor_fit("auglag")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        se = model.standard_errors("active")
    assert se[0] == 0.0
    assert np.isfinite(_profile_quietly(model, parm=[0])).all()


def test_profile_witness_bisects_inward_from_a_failed_end(monkeypatch):
    """A seed on the scale of slsqp's ridge SE (about 500) clips θ₃'s first
    lower bracket point to the end 0. Pinned there, θ₃ forces every
    coefficient to 0, where h′ ≡ 0 and the likelihood is −∞, so that refit
    fails. The search bisects inward, and the root satisfies the
    likelihood-ratio equation. Since #266 a ridged fit starts from the small
    seed and no longer reaches the end (ADR 0014, Decision 12), so the
    large seed is supplied here."""
    from scipy.stats import chi2

    model = _support_floor_fit("slsqp")
    assert model._profile_bounds(3) == (0.0, None)
    monkeypatch.setattr(
        model, "_profile_seed_se", lambda: np.full(model.theta_.size, 500.0)
    )
    tried = []
    real = model._profile_loglik_at

    def logged(j, v):
        tried.append(v)
        return real(j, v)

    monkeypatch.setattr(model, "_profile_loglik_at", logged)
    lo = _profile_quietly(model, parm=[3])[0, 0]
    assert 0.0 in tried  # the end was tried, and the search bisected inward
    ll = model._profile_loglik_at(3, lo)
    lr = 2.0 * (model.result_.log_likelihood - ll)
    np.testing.assert_allclose(lr, chi2.ppf(0.95, df=1), rtol=1e-4)


@pytest.mark.parametrize("parm", [[3], None])
def test_profile_failure_at_every_bisection_point_is_an_inner_fit_failure(
    monkeypatch, parm
):
    """If the refits inside the range fail too, the side is an inner-fit
    failure: no endpoint is built from an unverified refit."""
    from mltpy.model import _ProfileInnerFailure

    model = _support_floor_fit("slsqp")
    real = model._profile_loglik_at

    def failing(j, v):
        if j == 3 and v < model.theta_[3]:
            raise _ProfileInnerFailure(j=j, diagnostic="injected")
        return real(j, v)

    monkeypatch.setattr(model, "_profile_loglik_at", failing)
    if parm is not None:
        with pytest.raises(RuntimeError, match="parameter 3 on the lower side"):
            model.confint(level=0.95, type="profile", parm=parm)
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ci = model.confint(level=0.95, type="profile")
    assert np.isnan(ci[3, 0])
    assert any("parameter 3 on the lower side" in str(w.message) for w in caught)


def test_profile_witness_rounding_past_the_floor_starts_from_it():
    """slsqp returns θ̂₀ = −8.5e-17: past the floor by rounding, so θ₀'s
    lower side is the floor and its upper side is searched from it."""
    model = _support_floor_fit("slsqp")
    assert -1e-8 <= model.theta_[0] < 0.0
    ci = _profile_quietly(model, parm=[0])
    assert ci[0, 0] == 0.0 and np.isfinite(ci[0, 1])


@pytest.mark.parametrize("parm", [[0], None])
def test_profile_theta_hat_far_past_the_floor_is_an_inner_fit_failure(parm):
    """Further out than 1e-8, θ̂_j outside its feasible range is an inner-fit
    failure on the side facing the end, without a refit. (The far side's
    ``brentq`` evaluates the infeasible θ̂_j itself, so it fails too. slsqp is
    used because its ``vcov()`` is R's ridge, so the seed is the small step
    (ADR 0014, Decision 12), while auglag's SE for θ₀ is exactly 0, which off
    the end is refused first.)"""
    import copy

    model = copy.copy(_support_floor_fit("slsqp"))
    model.theta_ = model.theta_.copy()
    model.theta_[0] = -1e-6
    if parm is not None:
        with pytest.raises(RuntimeError, match="past the lower end"):
            model.confint(level=0.95, type="profile", parm=parm)
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ci = model.confint(level=0.95, type="profile")
    assert np.isnan(ci[0, 0])
    assert any("past the lower end" in str(w.message) for w in caught)


def test_profile_binary_witness_is_finite(binary_floor_witness):
    """Both support rows are active; every interval is finite, θ₀'s starts
    at the floor, and β's range is unbounded (θ₀ is free)."""
    model = binary_floor_witness
    assert model.result_.verification["verdict"] == "verified"
    assert model._profile_bounds(4) == (None, None)
    ci = _profile_quietly(model)
    assert np.isfinite(ci).all()
    assert ci[0, 0] == 0.0
    assert ci[4, 0] < 0.0 < ci[4, 1]


@pytest.mark.filterwarnings("ignore:Hessian is not invertible:UserWarning")
def test_profile_pin_past_a_constant_row_is_an_inner_fit_failure(monkeypatch):
    """A refit pinned below the floor breaks a row it fixes entirely
    (``ConstantRowError``, ADR 0010 Decision 7); that stays an inner-fit
    failure. The feasible range now keeps the bracket off such pins, so the
    old bounds are restored here to reach it."""
    model = _support_floor_fit("slsqp")
    monkeypatch.setattr(model, "_profile_bounds", lambda j: (None, None))
    with pytest.raises(
        RuntimeError, match=r"inner-fit failure for parameter 0 on the lower side"
    ) as excinfo:
        model.confint(level=0.95, type="profile", parm=[0])
    assert "is infeasible" in str(excinfo.value)
    cause = excinfo.value.__cause__
    assert type(cause) is ConstantRowError
    assert "exponential support row 0" in str(cause)
