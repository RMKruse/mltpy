"""Behaviour tests for the shared _TramModel / _SurvivalMixin surface.

These pin the public behaviour that the tram convenience subclasses share
after hoisting the previously copy-pasted gamma_, feature_names_scaling_,
fitted_transformation, survival and hazard members. They exercise the
classes through their public API only, so they survive the internal
move from per-subclass copies to the shared base/mixin.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from mltpy.basis import BernsteinBasis
from mltpy.model import NotFittedError
from mltpy.tram import BoxCox, Colr, Coxph, Lehmann, Lm, Polr, Survreg
from mltpy.variables import CensoredData

REF_DIR = Path(__file__).parent.parent / "reference"


def _survival_data(n: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    times = rng.exponential(scale=0.4, size=n).clip(0.01, 0.99)
    censored = rng.random(n) < 0.3
    return times, censored


# ---------------------------------------------------------------------------
# fitted_transformation is available on every shift-basis tram model
# ---------------------------------------------------------------------------


class TestFittedTransformationShared:
    def test_coxph_exposes_fitted_transformation(self):
        times, censored = _survival_data()
        cd = CensoredData.right_censored(times, censored)
        model = Coxph(support=(0.01, 1.0)).fit(cd)
        grid = np.linspace(0.05, 0.95, 30)
        h = model.fitted_transformation(grid)
        assert h.shape == (30,)
        # baseline transformation is monotone non-decreasing in y
        assert np.all(np.diff(h) >= -1e-8)


# ---------------------------------------------------------------------------
# gamma_ is defined on every _TramModel; non-scaling models raise ValueError
# ---------------------------------------------------------------------------


class TestGammaShared:
    def test_lehmann_gamma_raises_value_error_when_no_scaling(self):
        times, censored = _survival_data()
        cd = CensoredData.right_censored(times, censored)
        model = Lehmann(support=(0.01, 1.0)).fit(cd)
        with pytest.raises(ValueError, match="scaling="):
            _ = model.gamma_

    def test_lehmann_feature_names_scaling_raises_when_no_scaling(self):
        times, censored = _survival_data()
        cd = CensoredData.right_censored(times, censored)
        model = Lehmann(support=(0.01, 1.0)).fit(cd)
        with pytest.raises(ValueError, match="scaling="):
            _ = model.feature_names_scaling_


# ---------------------------------------------------------------------------
# survival()/hazard() share one X_scale-aware signature (_SurvivalMixin)
# ---------------------------------------------------------------------------


class TestSurvivalMixinSignature:
    def test_lehmann_survival_accepts_and_rejects_x_scale(self):
        times, censored = _survival_data()
        cd = CensoredData.right_censored(times, censored)
        model = Lehmann(support=(0.01, 1.0)).fit(cd)
        grid = np.linspace(0.05, 0.95, 10)
        # X_scale= is now an accepted keyword (was an unexpected-kwarg TypeError)
        # and, since Lehmann has no scaling, a non-None value is rejected.
        with pytest.raises(ValueError, match="X_scale_new must be None"):
            model.survival(grid, X_scale=np.ones((10, 1)))

    def test_lehmann_survival_default_still_works(self):
        times, censored = _survival_data()
        cd = CensoredData.right_censored(times, censored)
        model = Lehmann(support=(0.01, 1.0)).fit(cd)
        grid = np.linspace(0.05, 0.95, 10)
        s = model.survival(grid)
        assert s.shape == (10,)
        assert np.all((s >= 0.0) & (s <= 1.0))


# ---------------------------------------------------------------------------
# beta_ is β with R tram's sign on every wrapper (#330)
# ---------------------------------------------------------------------------

# R tram 1.4.7's `negative` argument per wrapper (read from each function's
# body): TRUE fits h(y) − x·β, so R's coefficient is −β of mltpy's h + x·β.
_R_TRAM_NEGATIVE = {
    "BoxCox": True,
    "Coxph": False,
    "Lehmann": True,
    "Colr": False,
    "Lm": True,
    "Survreg": True,
    "Polr": True,
}


@pytest.fixture(scope="module")
def shift_data() -> dict[str, np.ndarray]:
    """Positive responses rising with the first of two covariates."""
    rng = np.random.default_rng(330)
    n = 60
    X = rng.normal(size=(n, 2))
    y = np.exp(0.5 * X[:, 0] + 0.4 * rng.normal(size=n))
    return {"X": X, "y": y, "censored": rng.random(n) < 0.2}


def _right(d: dict[str, np.ndarray]) -> CensoredData:
    return CensoredData.right_censored(d["y"], censored=d["censored"])


def _support(d: dict[str, np.ndarray]) -> tuple[float, float]:
    return 0.9 * float(d["y"].min()), 1.1 * float(d["y"].max())


def _ordinal(d: dict[str, np.ndarray]) -> np.ndarray:
    return np.digitize(d["y"], np.quantile(d["y"], [0.25, 0.5, 0.75]))


_FITS: dict[str, Callable[[dict[str, np.ndarray], bool], object]] = {
    "BoxCox": lambda d, x: BoxCox(support=_support(d), order=3).fit(
        d["y"], X=d["X"] if x else None
    ),
    "Coxph": lambda d, x: Coxph(support=_support(d), order=3).fit(
        _right(d), X=d["X"] if x else None
    ),
    "Lehmann": lambda d, x: Lehmann(support=_support(d), order=3).fit(
        _right(d), X=d["X"] if x else None
    ),
    "Colr": lambda d, x: Colr(support=_support(d), order=3).fit(
        d["y"], X=d["X"] if x else None
    ),
    "Lm": lambda d, x: Lm(support=_support(d)).fit(d["y"], X=d["X"] if x else None),
    "Survreg": lambda d, x: Survreg(support=_support(d), order=1).fit(
        _right(d), X=d["X"] if x else None
    ),
    "Polr": lambda d, x: Polr().fit(_ordinal(d), X=d["X"] if x else None),
}


class TestBetaShared:
    @pytest.mark.parametrize("name", list(_FITS))
    def test_beta_has_r_tram_sign(self, shift_data, name):
        """``beta_`` is mltpy's β, negated where R tram has ``negative = TRUE``."""
        model = _FITS[name](shift_data, True)
        q_d = shift_data["X"].shape[1]
        p = model.theta_.size - q_d
        sign = -1.0 if _R_TRAM_NEGATIVE[name] else 1.0
        np.testing.assert_array_equal(model.beta_, sign * model.theta_[p:])
        assert model.beta_.shape == (q_d,)
        assert model.beta_.dtype == np.float64

    @pytest.mark.parametrize("name", list(_FITS))
    def test_beta_is_read_only(self, shift_data, name):
        model = _FITS[name](shift_data, True)
        beta = model.beta_
        with pytest.raises(ValueError, match="read-only"):
            beta[0] = 0.0
        np.testing.assert_array_equal(model.beta_, beta)

    @pytest.mark.parametrize("name", list(_FITS))
    def test_beta_is_empty_without_covariates(self, shift_data, name):
        model = _FITS[name](shift_data, False)
        assert model.beta_.shape == (0,)

    @pytest.mark.parametrize(
        "model",
        [
            BoxCox(support=(0.0, 1.0)),
            Coxph(support=(0.01, 1.0)),
            Lehmann(support=(0.01, 1.0)),
            Colr(support=(0.0, 1.0)),
            Lm(support=(0.0, 1.0)),
            Survreg(support=(0.01, 1.0)),
            Polr(),
        ],
        ids=list(_FITS),
    )
    def test_beta_before_fit_raises(self, model):
        with pytest.raises(NotFittedError):
            _ = model.beta_

    def test_beta_on_interacting_model_raises(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(0.0, 1.0, size=60)
        y = rng.logistic(loc=x, scale=0.5, size=60)
        model = Colr(
            support=(y.min() - 0.1, y.max() + 0.1),
            order=2,
            interacting=BernsteinBasis(order=1, support=(0.0, 1.0)),
        ).fit(y, X=x)
        with pytest.raises(NotImplementedError, match=r"interacting=.*Theta_"):
            _ = model.beta_

    def test_polr_coef_keeps_mltpy_sign(self, shift_data):
        """``Polr.coef_`` is unchanged: mltpy's sign, the negative of ``beta_``."""
        model = _FITS["Polr"](shift_data, True)
        np.testing.assert_array_equal(model.coef_, -model.beta_)

    def test_lm_scaling_message_names_beta(self, shift_data):
        """Lm's closed-form refusal names ``beta_``, which exists on that fit."""
        model = Lm(support=_support(shift_data), scaling=shift_data["X"][:, 1:])
        model.fit(shift_data["y"], X=shift_data["X"][:, :1])
        with pytest.raises(NotImplementedError, match="beta_") as info:
            _ = model.coef_
        assert "beta_coef_" not in str(info.value)
        assert model.beta_.shape == (1,)


def _lehmann_ref() -> dict[str, np.ndarray]:
    names = ["y", "event", "x", "support", "coef", "loglik"]
    paths = {n: REF_DIR / f"lehmann_beta_{n}.txt" for n in names}
    if not all(p.exists() for p in paths.values()):
        pytest.skip(
            "lehmann_beta_* reference files not yet generated — "
            "run Rscript reference/generate_reference.R"
        )
    return {n: np.atleast_1d(np.loadtxt(p)) for n, p in paths.items()}


@pytest.mark.parametrize("solver", ["auglag", "trust-constr"])
def test_lehmann_beta_matches_r(solver):
    """``Lehmann.beta_`` equals R ``coef(tram::Lehmann(...))`` (``negative = TRUE``).

    The R fit is interior and run at tolerance 1e-12 (``generate_reference.R``),
    so β agrees at the repository's R tolerance.
    """
    from mltpy.optimizer import OptimizerConfig

    ref = _lehmann_ref()
    cd = CensoredData.right_censored(ref["y"], censored=ref["event"] == 0)
    model = Lehmann(
        support=(float(ref["support"][0]), float(ref["support"][1])),
        order=3,
        optimizer_config=OptimizerConfig(solver=solver),
    ).fit(cd, X=ref["x"][:, None])
    np.testing.assert_allclose(model.beta_, ref["coef"], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(
        model.result_.log_likelihood, ref["loglik"][0], rtol=1e-6, atol=1e-10
    )
