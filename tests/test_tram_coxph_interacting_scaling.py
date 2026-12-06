"""``Coxph(interacting=..., scaling=...)`` — issue #106.

The non-proportional (interacting) Cox model with a scaled baseline,

    log[-log S(t | x, x_s)] = ([a(t) ⊗ b(x)]ᵀ vec(Θ)) · exp(0.5 · x_s · γ),

reached through the ``Coxph`` convenience surface rather than
``ConditionalTransformationModel(basis=InteractionBasis(...), scaling=...)``.
Parameter layout is ``theta_ = [vec_C(Θ) | γ]`` (ADR 0003, no β shift
block).  The interaction likelihood is exact-data only, so censored rows are
rejected with a clear error.

R reference data (``reference/stram_bs_bs_mev_*``) is produced by
``reference/generate_reference.R`` via ``mlt::ctm(response = Bernstein-y,
interacting = Bernstein-x, scaling = ~x_s, todistr = "MinExtrVal")`` — the
``stram`` route confirmed in ADR 0003.  γ is sign- and magnitude-aligned
with mltpy (no flip).
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from numpy.testing import assert_allclose

from mltpy import (
    ConditionalTransformationModel,
    InteractionBasis,
    OptimizerConfig,
    log_likelihood,
    negative_log_likelihood,
)
from mltpy.basis import BernsteinBasis
from mltpy.tram import Coxph
from mltpy.variables import CensoredData, CensoringType

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"
_PREFIX = "stram_bs_bs_mev_"
_REF_FILES = [
    "y_train",
    "x_train",
    "x_s_train",
    "y_support",
    "theta",
    "gamma",
    "loglik",
    "grid",
    "survivor",
    "hazard",
]

# Bases mirroring the R block: Bernstein-y order 2 (p = 3) ⊗ Bernstein-x
# order 1 (q = 2) on x ∈ [0, 1].
_ORDER_Y = 2
_ORDER_X = 1

_EXPERIMENTAL = pytest.mark.filterwarnings(
    "ignore:scaling= with InteractionBasis is an experimental path"
)


def _x_basis() -> BernsteinBasis:
    return BernsteinBasis(order=_ORDER_X, support=(0.0, 1.0))


# ---------------------------------------------------------------------------
# R parity
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mev_ref() -> dict[str, np.ndarray]:
    paths = {k: REF_DIR / f"{_PREFIX}{k}.txt" for k in _REF_FILES}
    if not all(p.exists() for p in paths.values()):
        pytest.skip(
            f"{_PREFIX}* fixtures not generated — run "
            "Rscript reference/generate_reference.R"
        )
    return {k: np.loadtxt(p) for k, p in paths.items()}


def _theta_r_mltpy_layout(mev_ref: dict[str, np.ndarray]) -> np.ndarray:
    """R's coef(fit) reordered to mltpy's ``[vec_C(Θ) | γ]``.

    R orders vec(Θ) y-fastest (``Bs_i(y):Bs_j(x)``), i.e. column-major;
    mltpy's vec_C is row-major.
    """
    p, q = _ORDER_Y + 1, _ORDER_X + 1
    theta_r = mev_ref["theta"]
    return np.concatenate([theta_r[: p * q].reshape(q, p).T.ravel(), theta_r[p * q :]])


# Solvers fitted against the R reference, with the relative tolerance each
# reaches on the weakly-determined Θ block (and the S / hazard predictions
# built from it).  Both meet the CLAUDE.md R-parity tolerance; auglag used to
# need 1e-4 because its inner L-BFGS-B stalled on an infeasible trial step and
# only the Newton-CG polish rescued the fit (issue #134).
_SOLVER_THETA_RTOL = {"auglag": 1e-6, "trust-constr": 1e-6}


@pytest.fixture(scope="module")
def mev_fits(mev_ref: dict[str, np.ndarray]) -> dict[str, Coxph]:
    a, b = mev_ref["y_support"]
    fits: dict[str, Coxph] = {}
    for solver in _SOLVER_THETA_RTOL:
        model = Coxph(
            support=(float(a), float(b)),
            order=_ORDER_Y,
            interacting=_x_basis(),
            scaling=mev_ref["x_s_train"].reshape(-1, 1),
            optimizer_config=OptimizerConfig(solver=solver, random_state=0),
        )
        with pytest.warns(UserWarning, match="experimental"):
            model.fit(mev_ref["y_train"], X=mev_ref["x_train"])
        fits[solver] = model
    return fits


class TestRParity:
    @pytest.mark.parametrize("solver", list(_SOLVER_THETA_RTOL))
    def test_gamma_matches_r(
        self,
        mev_fits: dict[str, Coxph],
        mev_ref: dict[str, np.ndarray],
        solver: str,
    ) -> None:
        gamma_r = np.atleast_1d(mev_ref["gamma"])
        assert_allclose(mev_fits[solver].gamma_, gamma_r, rtol=1e-6, atol=1e-10)

    @pytest.mark.parametrize("solver", list(_SOLVER_THETA_RTOL))
    def test_loglik_matches_r(
        self,
        mev_fits: dict[str, Coxph],
        mev_ref: dict[str, np.ndarray],
        solver: str,
    ) -> None:
        result = mev_fits[solver].result_
        assert result is not None
        assert_allclose(
            result.log_likelihood, float(mev_ref["loglik"]), rtol=1e-6, atol=1e-10
        )

    def test_loglik_at_r_theta_matches_r(
        self, mev_fits: dict[str, Coxph], mev_ref: dict[str, np.ndarray]
    ) -> None:
        """mltpy's likelihood evaluated at R's θ reproduces R's logLik."""
        model = mev_fits["auglag"]
        ll = log_likelihood(
            _theta_r_mltpy_layout(mev_ref),
            model.basis,
            mev_ref["y_train"],
            mev_ref["x_train"].reshape(-1, 1),
            CensoringType.NONE,
            base_distribution="min_extreme_value",
            scaling=mev_ref["x_s_train"].reshape(-1, 1),
        )
        assert_allclose(ll, float(mev_ref["loglik"]), rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("solver", list(_SOLVER_THETA_RTOL))
    def test_theta_matches_r(
        self,
        mev_fits: dict[str, Coxph],
        mev_ref: dict[str, np.ndarray],
        solver: str,
    ) -> None:
        assert_allclose(
            mev_fits[solver].theta_,
            _theta_r_mltpy_layout(mev_ref),
            rtol=_SOLVER_THETA_RTOL[solver],
            atol=1e-10,
        )

    @pytest.mark.parametrize("solver", list(_SOLVER_THETA_RTOL))
    @pytest.mark.parametrize("method", ["survival", "hazard"])
    def test_domain_methods_match_r(
        self,
        mev_fits: dict[str, Coxph],
        mev_ref: dict[str, np.ndarray],
        method: str,
        solver: str,
    ) -> None:
        """survival / hazard with the parallel X_scale= match R row-wise."""
        grid = mev_ref["grid"]
        t, x, x_s = grid[:, 0], grid[:, 1], grid[:, 2:3]
        got = getattr(mev_fits[solver], method)(t, X=x, X_scale=x_s)
        expected = mev_ref["survivor" if method == "survival" else "hazard"]
        assert_allclose(got, expected, rtol=_SOLVER_THETA_RTOL[solver], atol=1e-10)


_FIT_KINDS = ["scaled", "unscaled"]


@pytest.fixture(scope="module")
def auglag_nopolish_fits(mev_ref: dict[str, np.ndarray]) -> dict[str, Coxph]:
    """The issue-#134 reproduction: auglag, ``polish=False``, with and without
    ``scaling=``, keyed by ``_FIT_KINDS``."""
    a, b = mev_ref["y_support"]
    fits: dict[str, Coxph] = {}
    for kind in _FIT_KINDS:
        scaled = kind == "scaled"
        model = Coxph(
            support=(float(a), float(b)),
            order=_ORDER_Y,
            interacting=_x_basis(),
            scaling=mev_ref["x_s_train"].reshape(-1, 1) if scaled else None,
            optimizer_config=OptimizerConfig(
                solver="auglag", random_state=0, polish=False
            ),
        )
        if scaled:
            with pytest.warns(UserWarning, match="experimental"):
                model.fit(mev_ref["y_train"], X=mev_ref["x_train"])
        else:
            model.fit(mev_ref["y_train"], X=mev_ref["x_train"])
        fits[kind] = model
    return fits


class TestAuglagFirstAttempt:
    """Issue #134: the default auglag solver must reach the MLE on its own —
    without the polish and without a perturbed restart.

    The interaction objective used to return ``(inf, 0)`` on infeasible trial
    steps, which stalled L-BFGS-B's line search at NLL ≈ 2248 (‖∇‖∞ ≈ 366) and
    was then reported as ``converged=True``.  The unscaled fit shares the
    defect (it predates scaling=) so both are exercised.
    """

    @pytest.mark.parametrize("kind", _FIT_KINDS)
    def test_converges_without_restart(
        self, auglag_nopolish_fits: dict[str, Coxph], kind: str
    ) -> None:
        result = auglag_nopolish_fits[kind].result_
        assert result is not None
        assert result.converged
        assert result.n_restarts == 0

    @pytest.mark.parametrize("kind", _FIT_KINDS)
    def test_reaches_stationary_point(
        self,
        auglag_nopolish_fits: dict[str, Coxph],
        mev_ref: dict[str, np.ndarray],
        kind: str,
    ) -> None:
        """‖∇NLL‖∞ at the returned θ is at the floating-point floor of a
        n = 1000 likelihood, not the ~366 of the stalled line search.

        The floor scales with |f| (ADR 0004, Decision 3: healthy stalls sit
        near 4.3e-9 · (1 + |f|)), so the bound is relative.  An absolute 1e-6
        bound left 6% headroom on the scaled fit (9.4e-7) and failed on
        another platform at 1.6e-6 (issue #142).  The bound used here,
        1e-8 · (1 + |f|) ≈ 9e-6, is still seven orders below the stall.
        """
        model = auglag_nopolish_fits[kind]
        nll, grad = negative_log_likelihood(
            model.theta_,
            model.basis,
            mev_ref["y_train"],
            mev_ref["x_train"].reshape(-1, 1),
            CensoringType.NONE,
            gradient=True,
            base_distribution="min_extreme_value",
            scaling=mev_ref["x_s_train"].reshape(-1, 1) if kind == "scaled" else None,
        )
        assert np.max(np.abs(grad)) < 1e-8 * (1.0 + abs(nll))

    def test_scaled_matches_r_without_polish(
        self, auglag_nopolish_fits: dict[str, Coxph], mev_ref: dict[str, np.ndarray]
    ) -> None:
        """R reference exists for the scaled fit only."""
        model = auglag_nopolish_fits["scaled"]
        result = model.result_
        assert result is not None
        assert_allclose(
            result.log_likelihood, float(mev_ref["loglik"]), rtol=1e-6, atol=1e-10
        )
        assert_allclose(
            model.theta_, _theta_r_mltpy_layout(mev_ref), rtol=1e-6, atol=1e-10
        )


# Uniform weight large enough that the feasible NLL (≈ 923 · 1e8 ≈ 9.2e10 on
# this fixture) exceeds the 1e10 infeasibility-penalty floor.
_HEAVY_WEIGHT = 1e8


@pytest.fixture(scope="module")
def heavy_weight_fits(
    mev_ref: dict[str, np.ndarray], auglag_nopolish_fits: dict[str, Coxph]
) -> dict[str, tuple[Coxph, Coxph]]:
    """``(unit-weight fit, every-weight-1e8 fit)`` per path, auglag with
    ``polish=False`` and default restarts, keyed ``"interaction"`` /
    ``"shift"``.  The heavy fit must not raise in ``fit()``."""
    a, b = mev_ref["y_support"]
    y = mev_ref["y_train"]
    heavy = np.full(y.shape[0], _HEAVY_WEIGHT)

    def coxph(interacting: BernsteinBasis | None) -> Coxph:
        return Coxph(
            support=(float(a), float(b)),
            order=_ORDER_Y,
            interacting=interacting,
            optimizer_config=OptimizerConfig(
                solver="auglag", random_state=0, polish=False
            ),
        )

    fits: dict[str, tuple[Coxph, Coxph]] = {}
    ia = coxph(_x_basis())
    ia.fit(y, X=mev_ref["x_train"], weights=heavy)
    fits["interaction"] = (auglag_nopolish_fits["unscaled"], ia)

    x_shift = mev_ref["x_train"].reshape(-1, 1)
    unit, shift = coxph(None), coxph(None)
    unit.fit(y, X=x_shift)
    shift.fit(y, X=x_shift, weights=heavy)
    fits["shift"] = (unit, shift)
    return fits


class TestHeavyWeightsNeverReturnPenalty:
    """Review of #136: the finite infeasibility penalty (``_INFEASIBLE_NLL``,
    1e10) must never be mistaken for a likelihood.

    With every weight at 1e8 the feasible NLL exceeds 1e10, so the fixed
    penalty used to be the lowest value the solver could find: every auglag
    attempt descended into the infeasible region, restart selection kept the
    penalty as "NLL 1e10", and ``fit()`` then raised
    ``InfeasibleParameterError`` from the Hessian (interaction path) or
    reported log-likelihood −1e10 (shift path).  A uniform weight rescales
    the objective without moving the MLE, so the heavy fit must reproduce
    the unit-weight fit.
    """

    _PATHS = ["interaction", "shift"]

    @pytest.mark.parametrize("path", _PATHS)
    def test_reaches_unit_weight_mle(
        self, heavy_weight_fits: dict[str, tuple[Coxph, Coxph]], path: str
    ) -> None:
        unit, heavy = heavy_weight_fits[path]
        assert heavy.result_ is not None and unit.result_ is not None
        assert heavy.result_.converged
        assert heavy.result_.n_restarts == 0
        assert_allclose(heavy.theta_, unit.theta_, rtol=1e-6, atol=1e-10)
        assert_allclose(
            heavy.result_.log_likelihood,
            _HEAVY_WEIGHT * unit.result_.log_likelihood,
            rtol=1e-8,
        )

    def test_reported_loglik_is_the_likelihood_at_theta(
        self,
        heavy_weight_fits: dict[str, tuple[Coxph, Coxph]],
        mev_ref: dict[str, np.ndarray],
    ) -> None:
        """The returned value is the real weighted likelihood, which here is
        far below −1e10 — not the penalty."""
        _, heavy = heavy_weight_fits["interaction"]
        assert heavy.result_ is not None
        y = mev_ref["y_train"]
        ll = log_likelihood(
            heavy.theta_,
            heavy.basis,
            y,
            mev_ref["x_train"].reshape(-1, 1),
            CensoringType.NONE,
            base_distribution="min_extreme_value",
            weights=np.full(y.shape[0], _HEAVY_WEIGHT),
        )
        assert_allclose(heavy.result_.log_likelihood, ll, rtol=1e-12)
        assert ll < -1e10
        assert np.all(np.isfinite(heavy.hessian_))


# ---------------------------------------------------------------------------
# Convenience surface (synthetic data)
# ---------------------------------------------------------------------------


def _synthetic(
    n: int = 200, seed: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """Exact event times from log[-log S] = exp(0.2·x_s)·(2(t − 4.5) + 0.8x)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    x_s = rng.normal(size=(n, 1))
    k = np.exp(0.2 * x_s[:, 0])
    t = 4.5 - 0.4 * (x - 0.5) + np.log(-np.log(rng.uniform(size=n))) / (2.0 * k)
    return t, x, x_s, (float(t.min() - 0.1), float(t.max() + 0.1))


def _coxph(support: tuple[float, float], x_s: np.ndarray | None = None) -> Coxph:
    return Coxph(
        support=support,
        order=_ORDER_Y,
        interacting=_x_basis(),
        scaling=x_s,
        optimizer_config=OptimizerConfig(solver="auglag", random_state=0),
    )


@pytest.fixture(scope="module")
def synthetic() -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    return _synthetic()


@pytest.fixture(scope="module")
def fitted_synthetic(
    synthetic: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]],
) -> Coxph:
    t, x, x_s, support = synthetic
    model = _coxph(support, x_s)
    with pytest.warns(UserWarning, match="experimental"):
        model.fit(t, X=x)
    return model


def _analytic_h(
    model: Coxph, t: np.ndarray, x: np.ndarray, x_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """h and ∂h/∂t from the tensor basis, Θ and γ: (Z·vec Θ)·exp(0.5·x_s·γ)."""
    assert isinstance(model.basis, InteractionBasis)
    assert model.Theta_ is not None
    vec_theta = model.Theta_.ravel()
    f = np.exp(0.5 * (x_s @ model.gamma_))
    h = (model.basis.evaluate(t, x) @ vec_theta) * f
    hp = (model.basis.derivative(t, x) @ vec_theta) * f
    return h, hp


_T_GRID = np.array([3.6, 4.0, 4.4, 4.8, 5.0, 3.8])
_X_GRID = np.array([0.1, 0.4, 0.9, 0.5, 0.2, 0.7])


class TestConvenienceSurface:
    def test_builds_scaled_interaction_model(
        self,
        synthetic: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]],
    ) -> None:
        _, _, x_s, support = synthetic
        model = _coxph(support, x_s)
        assert isinstance(model.basis, InteractionBasis)
        assert model.base_distribution == "min_extreme_value"
        assert model.scaling is not None
        assert_allclose(model.scaling, x_s)

    def test_matches_base_class_path(
        self,
        synthetic: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]],
        fitted_synthetic: Coxph,
    ) -> None:
        """Coxph is a thin wrapper over the scaled InteractionBasis CTM."""
        t, x, x_s, support = synthetic
        ref = ConditionalTransformationModel(
            basis=InteractionBasis(
                y_basis=BernsteinBasis(order=_ORDER_Y, support=support),
                x_basis=_x_basis(),
            ),
            censoring=CensoringType.RIGHT,
            scaling=x_s,
            base_distribution="min_extreme_value",
            optimizer_config=OptimizerConfig(solver="auglag", random_state=0),
        )
        with pytest.warns(UserWarning, match="experimental"):
            ref.fit(t, X=x)
        assert_allclose(fitted_synthetic.theta_, ref.theta_, rtol=1e-12, atol=0)

    def test_exposes_theta_and_gamma(self, fitted_synthetic: Coxph) -> None:
        p, q = _ORDER_Y + 1, _ORDER_X + 1
        assert fitted_synthetic.Theta_ is not None
        assert fitted_synthetic.Theta_.shape == (p, q)
        assert fitted_synthetic.gamma_.shape == (1,)
        assert fitted_synthetic.theta_ is not None
        assert fitted_synthetic.theta_.shape == (p * q + 1,)
        # Θ columns are non-decreasing in t (column-wise monotonicity).
        assert np.all(np.diff(fitted_synthetic.Theta_, axis=0) >= -1e-8)

    @pytest.mark.parametrize("x_s_value", [-1.5, 0.0, 2.0])
    def test_survival_matches_analytic(
        self, fitted_synthetic: Coxph, x_s_value: float
    ) -> None:
        """Minimum extreme value link: S(t | x, x_s) = exp(−exp(h))."""
        x_s = np.full((_T_GRID.size, 1), x_s_value)
        h, _ = _analytic_h(fitted_synthetic, _T_GRID, _X_GRID, x_s)
        got = fitted_synthetic.survival(_T_GRID, X=_X_GRID, X_scale=x_s)
        assert_allclose(got, np.exp(-np.exp(h)), rtol=1e-10, atol=1e-14)

    @pytest.mark.parametrize("x_s_value", [-1.5, 0.0, 2.0])
    def test_hazard_matches_analytic(
        self, fitted_synthetic: Coxph, x_s_value: float
    ) -> None:
        """Minimum extreme value link: λ(t | x, x_s) = f(h)·h'/S(h) = exp(h)·h'."""
        x_s = np.full((_T_GRID.size, 1), x_s_value)
        h, hp = _analytic_h(fitted_synthetic, _T_GRID, _X_GRID, x_s)
        got = fitted_synthetic.hazard(_T_GRID, X=_X_GRID, X_scale=x_s)
        assert_allclose(got, np.exp(h) * hp, rtol=1e-10, atol=1e-14)

    @pytest.mark.parametrize("x_s_value", [-60.0, 60.0])
    def test_extreme_scaling_matches_unclipped_model(
        self, fitted_synthetic: Coxph, x_s_value: float
    ) -> None:
        """Extreme scaling may produce an infinite hazard, never a clip floor."""
        x_s = np.full((_T_GRID.size, 1), x_s_value)
        h, hp = _analytic_h(fitted_synthetic, _T_GRID, _X_GRID, x_s)
        with np.errstate(over="ignore"):
            survival = fitted_synthetic.survival(_T_GRID, X=_X_GRID, X_scale=x_s)
            hazard = fitted_synthetic.hazard(_T_GRID, X=_X_GRID, X_scale=x_s)
            assert_allclose(survival, np.exp(-np.exp(h)), rtol=1e-12, atol=0)
            assert_allclose(hazard, np.exp(h) * hp, rtol=1e-12, atol=0)
        assert_allclose(
            fitted_synthetic.predict(
                _T_GRID, X_new=_X_GRID, X_scale_new=x_s, what="loghazard"
            ),
            h + np.log(hp),
            rtol=1e-12,
        )

    @pytest.mark.parametrize("x_s_value", [-1.5, 0.0, 2.0])
    def test_quantile_inverts_survival(
        self, fitted_synthetic: Coxph, x_s_value: float
    ) -> None:
        """Quantiles honour X_scale_new: S(Q(p | x, x_s) | x, x_s) = 1 − p."""
        probs = np.linspace(0.2, 0.8, _X_GRID.size)
        x_s = np.full((_X_GRID.size, 1), x_s_value)
        q = fitted_synthetic.predict(
            probs, X_new=_X_GRID, X_scale_new=x_s, what="quantile"
        )
        s = fitted_synthetic.survival(q, X=_X_GRID, X_scale=x_s)
        assert_allclose(s, 1.0 - probs, rtol=1e-6, atol=1e-8)

    def test_scaling_changes_survival(self, fitted_synthetic: Coxph) -> None:
        """Different x_s values give different survival curves at the same x."""
        lo = np.full((_T_GRID.size, 1), -1.5)
        hi = np.full((_T_GRID.size, 1), 2.0)
        s_lo = fitted_synthetic.survival(_T_GRID, X=_X_GRID, X_scale=lo)
        s_hi = fitted_synthetic.survival(_T_GRID, X=_X_GRID, X_scale=hi)
        assert np.max(np.abs(s_lo - s_hi)) > 1e-3

    @pytest.mark.parametrize("method", ["survival", "hazard"])
    def test_domain_methods_require_x_scale(
        self, fitted_synthetic: Coxph, method: str
    ) -> None:
        with pytest.raises(ValueError, match="X_scale_new must be"):
            getattr(fitted_synthetic, method)(_T_GRID, X=_X_GRID)

    def test_all_exact_censored_data_accepted(
        self,
        synthetic: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]],
        fitted_synthetic: Coxph,
    ) -> None:
        """A CensoredData with no censored rows is exact data."""
        t, x, x_s, support = synthetic
        cd = CensoredData.right_censored(t, censored=np.zeros(t.size, dtype=bool))
        model = _coxph(support, x_s)
        with pytest.warns(UserWarning, match="experimental"):
            model.fit(cd, X=x)
        assert_allclose(model.theta_, fitted_synthetic.theta_, rtol=1e-12, atol=0)

    @_EXPERIMENTAL
    @pytest.mark.parametrize("scaled", [False, True], ids=["unscaled", "scaled"])
    def test_censored_data_rejected(
        self,
        synthetic: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]],
        scaled: bool,
    ) -> None:
        """Right-censored rows raise a clear error, not a NaN log-likelihood."""
        t, x, x_s, support = synthetic
        censored = np.zeros(t.size, dtype=bool)
        censored[::5] = True
        cd = CensoredData.right_censored(t, censored=censored)
        model = _coxph(support, x_s if scaled else None)
        with pytest.raises(NotImplementedError, match="exact"):
            model.fit(cd, X=x)

    def test_interacting_only_exposes_theta(
        self,
        synthetic: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]],
    ) -> None:
        """Without scaling=, Θ is exposed and γ is undefined."""
        t, x, _, support = synthetic
        model = _coxph(support).fit(t, X=x)
        assert model.Theta_ is not None
        assert model.Theta_.shape == (_ORDER_Y + 1, _ORDER_X + 1)
        assert model.theta_ is not None
        assert model.theta_.size == (_ORDER_Y + 1) * (_ORDER_X + 1)
        with pytest.raises(ValueError, match="gamma_ is undefined"):
            _ = model.gamma_


class TestGammaInference:
    """γ uncertainty through the public Coxph surface — issue #105."""

    def test_vcov_spans_theta_and_gamma(self, fitted_synthetic: Coxph) -> None:
        """vcov() is a finite, symmetric ``(p·q + q_s)²`` matrix over
        ``[vec_C(Θ) | γ]``."""
        ib = fitted_synthetic.basis
        assert isinstance(ib, InteractionBasis)
        q_s = fitted_synthetic.gamma_.size
        m = ib.n_y_params * ib.n_x_params + q_s
        V = fitted_synthetic.vcov()
        assert V.shape == (m, m)
        assert np.all(np.isfinite(V))
        assert_allclose(V, V.T, rtol=0, atol=1e-10)
        assert np.all(np.linalg.eigvalsh(V[-q_s:, -q_s:]) > 0)

    def test_summary_tabulates_gamma_with_wald_se(
        self, fitted_synthetic: Coxph
    ) -> None:
        """summary() shows a *Scaling coefficients* block holding γ and its
        Wald SE; Θ stays untabulated."""
        s = fitted_synthetic.summary()
        assert s.count("Scaling coefficients:") == 1
        block = s.split("Scaling coefficients:")[1].strip("\n").splitlines()
        assert len(block) == 2  # header + the single γ row
        fields = block[1].split()
        assert fields[0] == "X1"
        se = fitted_synthetic.standard_errors()[-1]
        assert_allclose(float(fields[1]), fitted_synthetic.gamma_[0], atol=5e-5)
        assert_allclose(float(fields[2]), se, atol=5e-5)
