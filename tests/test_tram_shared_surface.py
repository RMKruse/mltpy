"""Behaviour tests for the shared _TramModel / _SurvivalMixin surface.

These pin the public behaviour that the tram convenience subclasses share
after hoisting the previously copy-pasted gamma_, feature_names_scaling_,
fitted_transformation, survival and hazard members. They exercise the
classes through their public API only, so they survive the internal
move from per-subclass copies to the shared base/mixin.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from mltpy.basis import BernsteinBasis, InteractionBasis, LogBernsteinBasis
from mltpy.model import ConditionalTransformationModel, NotFittedError
from mltpy.optimizer import OptimizerConfig
from mltpy.tram import (
    BoxCox,
    Colr,
    Coxph,
    Lehmann,
    Lm,
    Polr,
    Survreg,
    _TramModel,
)
from mltpy.variables import CensoredData, CensoringType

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


# Construction: each wrapper is the CTM its recipe names (#331)
# ---------------------------------------------------------------------------

_SUPPORT = (0.01, 1.0)
_ORDER = 3


@dataclass(frozen=True)
class _Recipe:
    """A tram wrapper and the model its constructor documents."""

    cls: type[_TramModel]
    order_kwargs: dict[str, int]  # Lm fixes order=1 and takes no order=
    y_basis: BernsteinBasis | LogBernsteinBasis
    censoring: CensoringType
    base_distribution: str
    takes_interacting: bool
    takes_scaling: bool
    own_attributes: dict[str, Any] = field(default_factory=dict)

    def wrapper(
        self,
        interacting: bool,
        scaling: np.ndarray | None,
        config: OptimizerConfig | None = None,
    ) -> _TramModel:
        """Construct the wrapper through its public constructor."""
        kwargs: dict[str, Any] = {"support": _SUPPORT, "optimizer_config": config}
        kwargs.update(self.order_kwargs)
        if interacting:
            kwargs["interacting"] = _x_basis()
        if scaling is not None:
            kwargs["scaling"] = scaling
        return self.cls(**kwargs)

    def reference(
        self,
        interacting: bool,
        scaling: np.ndarray | None,
        config: OptimizerConfig | None = None,
    ) -> ConditionalTransformationModel:
        """Build the model the recipe describes by hand."""
        basis = (
            InteractionBasis(y_basis=self.y_basis, x_basis=_x_basis())
            if interacting
            else self.y_basis
        )
        return ConditionalTransformationModel(
            basis=basis,  # type: ignore[arg-type]
            censoring=self.censoring,
            optimizer_config=config,
            base_distribution=self.base_distribution,  # type: ignore[arg-type]
            scaling=scaling,
        )

    def expected_attributes(
        self, reference: ConditionalTransformationModel
    ) -> dict[str, Any]:
        """The reference's attributes plus what the wrapper stores itself."""
        return {
            **vars(reference),
            "_order": self.y_basis.order,
            "_support": _SUPPORT,
            **self.own_attributes,
        }


def _x_basis() -> BernsteinBasis:
    return BernsteinBasis(order=1, support=(0.0, 1.0))


_BERNSTEIN = BernsteinBasis(order=_ORDER, support=_SUPPORT)
_RECIPES: dict[str, _Recipe] = {
    "BoxCox": _Recipe(
        BoxCox, {"order": _ORDER}, _BERNSTEIN, CensoringType.NONE, "normal",
        takes_interacting=True, takes_scaling=True,
    ),
    "Coxph": _Recipe(
        Coxph, {"order": _ORDER}, _BERNSTEIN, CensoringType.RIGHT,
        "min_extreme_value", takes_interacting=True, takes_scaling=True,
    ),
    "Lehmann": _Recipe(
        Lehmann, {"order": _ORDER}, _BERNSTEIN, CensoringType.RIGHT,
        "max_extreme_value", takes_interacting=False, takes_scaling=False,
    ),
    "Colr": _Recipe(
        Colr, {"order": _ORDER}, _BERNSTEIN, CensoringType.NONE, "logistic",
        takes_interacting=True, takes_scaling=True,
    ),
    "Lm": _Recipe(
        Lm, {}, BernsteinBasis(order=1, support=_SUPPORT), CensoringType.NONE,
        "normal", takes_interacting=True, takes_scaling=True,
    ),
    "Survreg": _Recipe(
        Survreg, {"order": _ORDER},
        LogBernsteinBasis(order=_ORDER, support=_SUPPORT), CensoringType.RIGHT,
        "min_extreme_value", takes_interacting=True, takes_scaling=True,
        own_attributes={"_distribution": "weibull"},
    ),
}  # fmt: skip

_CASES = [
    pytest.param(name, interacting, scaled, id=f"{name}-{label}")
    for name, recipe in _RECIPES.items()
    for interacting, scaled, label in [
        (False, False, "shift"),
        (False, True, "shift-scaled"),
        (True, False, "interacting"),
        (True, True, "interacting-scaled"),
    ]
    if recipe.takes_interacting or not interacting
    if recipe.takes_scaling or not scaled
]


def _assert_same_attributes(got: dict[str, Any], expected: dict[str, Any]) -> None:
    assert sorted(got) == sorted(expected)
    for key, value in expected.items():
        if isinstance(value, np.ndarray):
            assert_array_equal(got[key], value, err_msg=key)
        else:
            assert got[key] == value, key


@pytest.fixture(scope="module")
def construction_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact responses in the support, an x in [0, 1] and a scaling column."""
    rng = np.random.default_rng(3)
    n = 60
    y = rng.uniform(0.05, 0.95, n)
    x = rng.uniform(0.0, 1.0, (n, 1))
    x_s = rng.normal(size=(n, 1))
    return y, x, x_s


class TestWrapperConstruction:
    @pytest.mark.parametrize(("name", "interacting", "scaled"), _CASES)
    def test_attributes_match_recipe(
        self, construction_data, name: str, interacting: bool, scaled: bool
    ) -> None:
        scaling = construction_data[2] if scaled else None
        recipe = _RECIPES[name]
        model = recipe.wrapper(interacting, scaling)
        reference = recipe.reference(interacting, scaling)
        _assert_same_attributes(vars(model), recipe.expected_attributes(reference))

    @pytest.mark.filterwarnings("ignore:scaling= with InteractionBasis:UserWarning")
    @pytest.mark.parametrize(("name", "interacting", "scaled"), _CASES)
    def test_fits_the_recipe_theta(
        self, construction_data, name: str, interacting: bool, scaled: bool
    ) -> None:
        y, x, x_s = construction_data
        scaling = x_s if scaled else None
        recipe = _RECIPES[name]
        config = OptimizerConfig(random_state=0)
        model = recipe.wrapper(interacting, scaling, config).fit(y, X=x)
        reference = recipe.reference(interacting, scaling, config).fit(y, X=x)
        assert_array_equal(model.theta_, reference.theta_)


# ---------------------------------------------------------------------------
# plot() draws the model's CDF and density at the sorted y (#331)
# ---------------------------------------------------------------------------


class TestWrapperPlotData:
    @pytest.fixture(autouse=True)
    def _matplotlib(self):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        yield
        import matplotlib.pyplot as plt

        plt.close("all")

    @pytest.mark.parametrize("name", list(_RECIPES))
    def test_two_panels_carry_cdf_and_density(
        self, construction_data, name: str
    ) -> None:
        y = construction_data[0]
        model = _RECIPES[name].wrapper(False, None).fit(y)
        ax_cdf, ax_pdf = model.plot(y)
        y_sorted = np.sort(y)
        for ax, what, ylabel, title in [
            (ax_cdf, "distribution", "F(y)", "CDF"),
            (ax_pdf, "density", "f(y)", "Density"),
        ]:
            (line,) = ax.lines
            assert_array_equal(line.get_xdata(), y_sorted)
            assert_array_equal(line.get_ydata(), model.predict(y_sorted, what=what))
            assert ax.get_xlabel() == "y"
            assert ax.get_ylabel() == ylabel
            assert ax.get_title() == f"{name} — {title}"
            assert ax.get_legend() is None

    def test_single_axes_carries_cdf_only(self, construction_data) -> None:
        import matplotlib.pyplot as plt

        y = construction_data[0]
        model = _RECIPES["Colr"].wrapper(False, None).fit(y)
        _, ax = plt.subplots()
        assert model.plot(y, ax=ax) is ax
        (line,) = ax.lines
        assert_array_equal(line.get_ydata(), model.predict(np.sort(y)))

    def test_interacting_wrapper_without_x_raises(self, construction_data) -> None:
        y, x, _ = construction_data
        model = _RECIPES["BoxCox"].wrapper(True, None).fit(y, X=x)
        with pytest.raises(ValueError, match="requires X"):
            model.plot(y)

    def test_scaled_wrapper_raises(self, construction_data) -> None:
        y, _, x_s = construction_data
        model = _RECIPES["BoxCox"].wrapper(False, x_s).fit(y)
        with pytest.raises(ValueError, match="X_scale_new must be provided"):
            model.plot(y)

    @pytest.mark.parametrize(
        "rows", [np.array([[0.2], [0.8]]), np.array([0.5])], ids=["two", "1-D"]
    )
    def test_interacting_wrapper_draws_one_curve_per_x_row(
        self, construction_data, rows: np.ndarray
    ) -> None:
        y, x, _ = construction_data
        model = _RECIPES["Coxph"].wrapper(True, None).fit(y, X=x)
        ax_cdf, ax_pdf = model.plot(y, X=rows)
        y_sorted = np.sort(y)
        X_rows = rows.reshape(-1, 1)
        for ax, what in [(ax_cdf, "distribution"), (ax_pdf, "density")]:
            assert len(ax.lines) == X_rows.shape[0]
            for line, row in zip(ax.lines, X_rows, strict=True):
                X_rep = np.broadcast_to(row, (y_sorted.size, 1))
                expected = model.predict(y_sorted, X_new=X_rep, what=what)
                assert_array_equal(line.get_xdata(), y_sorted)
                assert_array_equal(line.get_ydata(), expected)
        assert ax_cdf.get_ylabel() == "F(y|x)"
        assert ax_pdf.get_ylabel() == "f(y|x)"
