"""Fixed coefficients are not estimated (issue #231, ADR 0010).

A *fixed coefficient* is one the user sets before fitting through
``OptimizerConfig.lower`` (θ[0]), ``upper`` (θ[order]) or ``fixed_params``.
Inference conditions on it:

* ``vcov()`` is ``V = P (Pᵀ H P)⁻¹ Pᵀ`` with ``P`` selecting the free
  coordinates, in every ``regularize`` mode; fixed rows and columns are
  exactly zero and the shape stays aligned with ``theta_``;
* ``confint()`` gives ``[nan, nan]`` for a fixed row, for both types and both
  ``parm`` modes, with no refit and no warning;
* ``wald_test()`` rejects a restriction row whose non-zeros are all fixed;
* ``n_free_params_``, ``aic()`` and ``bic()`` count only free coefficients;
* profile refits of a free coefficient keep every fixed coefficient, and the
  interval is the likelihood-ratio set inside the parameter space: with
  monotonicity, a fixed basis coefficient c bounds its free neighbours, so the
  bracket stops at c, which is the endpoint when the likelihood ratio there
  is below χ²₁ (issue #233).

R ``mlt`` 1.8.4 with ``fixed =`` is the reference
(``reference/generate_reference.R``, block "Fixed coefficients"): its
``vcov`` covers the free coefficients only, ``confint`` is ``NA NA`` on the
fixed row and ``logLik``'s df excludes it. R's auglag stops the tied
coefficients of these designs about 3e-6 (relative) short of the optimum
mltpy's solvers reach, so covariance parity is checked with mltpy's Hessian
at R's θ̂; the fitted models are checked against the formula and against
R's log-likelihood, df and AIC. ``profile.tram`` fails on any pinned fit, so
profile intervals have no R reference; they are checked against the
likelihood-ratio equation and across solvers.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import importlib.util
import pathlib
import warnings
from typing import Any
from unittest import mock

import numpy as np
import pytest
from scipy.stats import chi2, norm

import mltpy.model as model_module
import mltpy.optimizer as optimizer_module
from mltpy import MLT, OptimizerConfig, anova, hessian, negative_log_likelihood
from mltpy.basis import BernsteinBasis
from mltpy.optimizer import optimize
from mltpy.tram import BoxCox
from mltpy.variables import CensoredData

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"
SOLVERS = ("auglag", "slsqp", "trust-constr")

# design → (OptimizerConfig pins, fixed indices); R pins Bs<j+1>(y).
DESIGNS: dict[str, tuple[dict[str, Any], tuple[int, ...]]] = {
    "lower": ({"lower": -3.0}, (0,)),
    "upper": ({"upper": 3.0}, (4,)),
    "interior": ({"fixed_params": {2: 2.2965}}, (2,)),
}
N_COEF = 5


def _load_writer() -> Any:
    spec = importlib.util.spec_from_file_location(
        "write_fixed_coef_data", REF_DIR / "write_fixed_coef_data.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ref_path(stem: str) -> pathlib.Path:
    path = REF_DIR / f"fixed_coef_{stem}.txt"
    if not path.exists():
        pytest.skip(f"{path.name} missing; run reference/generate_reference.R")
    return path


@functools.cache
def _data() -> tuple[np.ndarray, tuple[float, float]]:
    y = np.loadtxt(_ref_path("y"), dtype=np.float64)
    support = np.loadtxt(_ref_path("support"), dtype=np.float64)
    return y, (float(support[0]), float(support[1]))


def _ref(design: str) -> dict[str, np.ndarray]:
    return {
        name: np.loadtxt(_ref_path(f"{design}_{name}"), dtype=np.float64)
        for name in ("theta", "hessian", "vcov", "confint", "loglik")
    }


@functools.cache
def _fit(design: str, solver: str) -> BoxCox:
    """The fitted design; shared by tests, which must not mutate it."""
    pins, _ = DESIGNS[design]
    y, support = _data()
    model = BoxCox(
        order=4,
        support=support,
        optimizer_config=OptimizerConfig(solver=solver, **pins),
    )
    return model.fit(y)


def _copy(model: BoxCox) -> BoxCox:
    return copy.copy(model)


def _at_R_theta(design: str, solver: str) -> BoxCox:
    """The fitted design moved to R's θ̂, with mltpy's Hessian there."""
    y, _ = _data()
    theta_r = _ref(design)["theta"]
    m = _copy(_fit(design, solver))
    m.theta_ = theta_r.copy()
    m.hessian_ = hessian(theta_r, m.basis, y)
    return m


def _free(design: str) -> np.ndarray:
    _, fixed = DESIGNS[design]
    return np.array([j for j in range(N_COEF) if j not in fixed])


def _embed(V_ff: np.ndarray, free: np.ndarray, n: int) -> np.ndarray:
    V = np.zeros((n, n))
    V[np.ix_(free, free)] = V_ff
    return V


def _assert_fixed_rows_zero(V: np.ndarray, fixed: tuple[int, ...]) -> None:
    for j in fixed:
        assert np.all(V[j, :] == 0.0), f"row {j} is not exactly zero"
        assert np.all(V[:, j] == 0.0), f"column {j} is not exactly zero"


@pytest.fixture
def spy_optimize(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count calls of the optimiser that profile refits use."""
    calls: list[int] = []
    real = model_module._optimize

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(model_module, "_optimize", counting)
    return calls


# ---------------------------------------------------------------------------
# The R reference
# ---------------------------------------------------------------------------


class TestRReference:
    def test_data_is_the_issue_witness(self):
        y, support = _data()
        np.testing.assert_array_equal(y, _load_writer().draw())
        assert support == (float(y.min() - 0.05), float(y.max() + 0.05))

    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_fits_are_verified_and_pins_hold(self, design, solver):
        pins, fixed = DESIGNS[design]
        m = _fit(design, solver)
        assert m.result_.converged
        theta_r = _ref(design)["theta"]
        np.testing.assert_array_equal(m.theta_[list(fixed)], theta_r[list(fixed)])

    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_fitted_theta_is_at_least_as_good_as_R(self, design, solver):
        """mltpy's log-likelihood is at least R's, and θ̂ agrees with R's to
        R's optimiser accuracy (1.6e-5 relative on the upper design): R's
        auglag stops short along the tied coefficients, mltpy's solvers do
        not. Covariance parity is therefore checked at R's θ̂."""
        y, _ = _data()
        m = _fit(design, solver)
        theta_r = _ref(design)["theta"]
        nll_r = negative_log_likelihood(theta_r, m.basis, y)
        nll = negative_log_likelihood(m.theta_, m.basis, y)
        assert nll <= nll_r + 1e-9
        np.testing.assert_allclose(m.theta_, theta_r, rtol=1e-4, atol=1e-8)

    @pytest.mark.parametrize("design", list(DESIGNS))
    def test_free_hessian_at_R_theta_matches_R(self, design):
        y, _ = _data()
        ref = _ref(design)
        free = _free(design)
        H = hessian(ref["theta"], _fit(design, "auglag").basis, y)
        np.testing.assert_allclose(
            H[np.ix_(free, free)], ref["hessian"], rtol=1e-6, atol=1e-10
        )

    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", SOLVERS)
    @pytest.mark.parametrize("regularize", ["active", None])
    def test_vcov_matches_R(self, design, solver, regularize):
        """The free block is R's free-only vcov(); fixed rows and columns are
        exactly zero."""
        _, fixed = DESIGNS[design]
        ref = _ref(design)
        free = _free(design)
        V = _at_R_theta(design, solver).vcov(regularize=regularize)
        assert V.shape == (N_COEF, N_COEF)
        np.testing.assert_allclose(
            V[np.ix_(free, free)], ref["vcov"], rtol=1e-6, atol=1e-10
        )
        _assert_fixed_rows_zero(V, fixed)

    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_standard_errors_match_R(self, design, solver):
        _, fixed = DESIGNS[design]
        ref = _ref(design)
        se = _at_R_theta(design, solver).standard_errors()
        np.testing.assert_allclose(
            se[_free(design)], np.sqrt(np.diag(ref["vcov"])), rtol=1e-6, atol=1e-10
        )
        assert np.all(se[list(fixed)] == 0.0)

    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_wald_confint_matches_R(self, design, solver):
        """R's confint(): Wald on the free rows, NA NA on the fixed row."""
        _, fixed = DESIGNS[design]
        ref = _ref(design)
        ci = _at_R_theta(design, solver).confint()
        assert np.all(np.isnan(ci[list(fixed)]))
        np.testing.assert_allclose(ci, ref["confint"], rtol=1e-6, atol=1e-10)

    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_loglik_df_and_aic_match_R(self, design, solver):
        y, _ = _data()
        ll_r, df_r, aic_r = _ref(design)["loglik"]
        m = _fit(design, solver)
        assert m.n_free_params_ == int(df_r) == N_COEF - len(DESIGNS[design][1])
        np.testing.assert_allclose(m.result_.log_likelihood, ll_r, rtol=1e-6)
        np.testing.assert_allclose(m.aic(), aic_r, rtol=1e-6)
        # R's BIC() is NA for mlt (no nobs() method); R's logLik and df give it.
        np.testing.assert_allclose(
            m.bic(), -2.0 * ll_r + np.log(y.size) * df_r, rtol=1e-6
        )

    def test_witness_aic(self):
        """The issue's witness: AIC 484.647 with df 4, not 486.647."""
        m = _fit("lower", "auglag")
        assert m.n_free_params_ == 4
        assert round(m.aic(), 3) == 484.647


# ---------------------------------------------------------------------------
# Conditional covariance V = P (Pᵀ H P)⁻¹ Pᵀ
# ---------------------------------------------------------------------------


class TestConditionalCovariance:
    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", SOLVERS)
    @pytest.mark.parametrize("regularize", ["active", None])
    def test_vcov_is_inverse_of_free_block(self, design, solver, regularize):
        _, fixed = DESIGNS[design]
        m = _fit(design, solver)
        free = _free(design)
        V = m.vcov(regularize=regularize)
        expected = _embed(np.linalg.inv(m.hessian_[np.ix_(free, free)]), free, N_COEF)
        np.testing.assert_allclose(V, expected, rtol=1e-12, atol=0.0)
        _assert_fixed_rows_zero(V, fixed)

    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    def test_auglag_mode_without_active_rows_is_free_inverse(self, design, solver):
        """SLSQP / trust-constr fits carry no active-set data, so 'auglag'
        mode is the inverse of the free block too."""
        m = _fit(design, solver)
        free = _free(design)
        expected = _embed(np.linalg.inv(m.hessian_[np.ix_(free, free)]), free, N_COEF)
        np.testing.assert_allclose(
            m.vcov(regularize="auglag"), expected, rtol=1e-12, atol=0.0
        )

    @pytest.mark.parametrize("design", list(DESIGNS))
    def test_auglag_mode_borders_the_free_block(self, design):
        """'auglag' mode: the top-left block of the bordered KKT inverse on the
        free coordinates, with each active row restricted to them. It equals
        the full bordered KKT inverse with the pins as equality rows."""
        _, fixed = DESIGNS[design]
        m = _fit(design, "auglag")
        free = _free(design)
        W = float(m.n_obs_)
        active = m.result_.mu_ineq / W > m._ACTIVE_CONSTRAINT_TOL
        assert np.any(active), "the design should have an active row"
        A = m._A_ineq_[active]
        A_f = A[:, free]
        A_f = A_f[np.any(A_f != 0.0, axis=1)]
        nf, k = free.size, A_f.shape[0]
        K_f = np.zeros((nf + k, nf + k))
        K_f[:nf, :nf] = m.hessian_[np.ix_(free, free)]
        K_f[:nf, nf:] = A_f.T
        K_f[nf:, :nf] = A_f
        expected = _embed(np.linalg.inv(K_f)[:nf, :nf], free, N_COEF)
        V = m.vcov(regularize="auglag")
        np.testing.assert_allclose(V, expected, rtol=1e-12, atol=1e-15)
        _assert_fixed_rows_zero(V, fixed)

        # The same matrix from the full bordered system [[H, Bᵀ], [B, 0]],
        # B = [A_a; e_jᵀ for each fixed j], when B has full row rank.
        E = np.eye(N_COEF)[list(fixed)]
        B = np.vstack([A, E])
        if np.linalg.matrix_rank(B) == B.shape[0]:
            n, b = N_COEF, B.shape[0]
            K = np.zeros((n + b, n + b))
            K[:n, :n] = m.hessian_
            K[:n, n:] = B.T
            K[n:, :n] = B
            np.testing.assert_allclose(
                V, np.linalg.inv(K)[:n, :n], rtol=1e-9, atol=1e-12
            )

    def test_auglag_mode_ignores_active_row_on_fixed_coefficients_only(self):
        """An active row with no free entry constrains nothing once the pins
        hold, so it leaves the covariance unchanged."""
        m = _fit("lower", "auglag")
        expected = m.vcov(regularize="auglag")
        patched = _copy(m)
        patched._A_ineq_ = np.vstack([m._A_ineq_, np.eye(N_COEF)[:1]])
        patched.result_ = dataclasses.replace(
            m.result_, mu_ineq=np.r_[m.result_.mu_ineq, 10.0]
        )
        np.testing.assert_array_equal(patched.vcov(regularize="auglag"), expected)

    def test_none_judges_singularity_on_the_free_block(self):
        """A Hessian singular only along a fixed coordinate is not refused."""
        m = _copy(_fit("lower", "slsqp"))
        H = m.hessian_.copy()
        H[0, :] = 0.0
        H[:, 0] = 0.0
        m.hessian_ = H
        free = _free("lower")
        V = m.vcov(regularize=None)
        expected = _embed(np.linalg.inv(H[np.ix_(free, free)]), free, N_COEF)
        np.testing.assert_allclose(V, expected, rtol=1e-12, atol=0.0)

    def test_none_raises_when_the_free_block_is_singular(self):
        m = _copy(_fit("lower", "slsqp"))
        H = np.diag([5.0, 1.0, 1.0, 0.0, 1.0])
        m.hessian_ = H
        with pytest.raises(RuntimeError, match="singular"):
            m.vcov(regularize=None)

    @pytest.mark.parametrize("regularize", ["active", "auglag"])
    def test_ridge_applies_to_the_free_block(self, regularize):
        """R's ridge acts on R's (free-only) Hessian: H_ff + 2e-6·I here, as
        on the Laplace step-3 matrix, with fixed rows left at zero."""
        m = _copy(_fit("lower", "slsqp"))
        H_ff = np.diag([1.0, -1e-6, 0.0, 1.0])
        H = np.zeros((N_COEF, N_COEF))
        H[0, 0] = 7.0
        free = _free("lower")
        H[np.ix_(free, free)] = H_ff
        m.hessian_ = H
        with pytest.warns(UserWarning, match="Hessian is not invertible") as hits:
            V = m.vcov(regularize=regularize)
        # stacklevel points at the caller of vcov(), not at mltpy internals.
        assert hits[0].filename == __file__
        expected = _embed(np.linalg.inv(H_ff + 2e-6 * np.eye(4)), free, N_COEF)
        np.testing.assert_allclose(V, expected, rtol=1e-12, atol=0.0)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_sandwich_uses_the_conditional_bread(self, solver):
        m = _fit("lower", solver)
        B = m.vcov()
        ef = m.estfun()
        S = m.sandwich_vcov()
        np.testing.assert_allclose(S, B @ (ef.T @ ef) @ B, rtol=1e-12, atol=0.0)
        _assert_fixed_rows_zero(S, (0,))
        assert m.sandwich_se()[0] == 0.0

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_confband_uses_the_conditional_vcov(self, solver):
        """The trafo band is h ± z·sqrt(J V Jᵀ) with J = B(y) and the
        conditional V = P (Pᵀ H P)⁻¹ Pᵀ."""
        m = _fit("lower", solver)
        lo, hi = m.basis.support
        grid = np.linspace(lo + 0.1, hi - 0.1, 7)
        band = m.confband(grid, what="trafo")
        free = _free("lower")
        V = _embed(np.linalg.inv(m.hessian_[np.ix_(free, free)]), free, N_COEF)
        J = m.basis.evaluate(grid)
        half = float(norm.ppf(0.975)) * np.sqrt(np.einsum("ij,jk,ik->i", J, V, J))
        h = J @ m.theta_
        np.testing.assert_allclose(band[:, 0], h, rtol=1e-12)
        np.testing.assert_allclose(band[:, 1], h - half, rtol=1e-10)
        np.testing.assert_allclose(band[:, 2], h + half, rtol=1e-10)

    def test_beta_pin_in_a_shift_model(self):
        """A pinned shift coefficient (a nested-model fit) gets a zero row and
        column, and the basis block is the inverse of the free block."""
        rng = np.random.default_rng(1)
        x = rng.normal(size=(80, 1))
        y = rng.normal(size=80) + 0.5 * x[:, 0]
        support = (float(y.min() - 0.1), float(y.max() + 0.1))
        m = MLT(
            order=4,
            support=support,
            optimizer_config=OptimizerConfig(fixed_params={5: 0.0}),
        ).fit(y, X=x)
        free = np.arange(5)
        V = m.vcov()
        expected = _embed(np.linalg.inv(m.hessian_[np.ix_(free, free)]), free, 6)
        np.testing.assert_allclose(V, expected, rtol=1e-12, atol=0.0)
        _assert_fixed_rows_zero(V, (5,))
        assert m.n_free_params_ == 5


@pytest.fixture(scope="module")
def tied() -> BoxCox:
    """The witness data without a pin: three tied coefficients, so the auglag
    fit has active rows."""
    y, support = _data()
    return BoxCox(order=4, support=support).fit(y)


class TestUnpinnedFitsUnchanged:
    """Fits without fixed coefficients keep the earlier covariance: bitwise
    for the bare inverse, to rounding for the bordered form (ADR 0014,
    Decision 9)."""

    def test_active_mode_is_bare_inverse(self, tied):
        np.testing.assert_array_equal(tied.vcov(), np.linalg.inv(tied.hessian_))

    def test_auglag_mode_is_full_bordered_inverse(self, tied):
        """The same matrix as the full bordered inverse.  Since ADR 0014's
        #252 amendment (Decision 9) it is evaluated in factored form, so the
        match is to rounding, not bitwise."""
        W = float(tied.n_obs_)
        active = tied.result_.mu_ineq / W > tied._ACTIVE_CONSTRAINT_TOL
        assert np.any(active)
        A = tied._A_ineq_[active, :]
        n, k = N_COEF, A.shape[0]
        K = np.zeros((n + k, n + k))
        K[:n, :n] = tied.hessian_
        K[:n, n:] = A.T
        K[n:, :n] = A
        expected = np.linalg.inv(K)[:n, :n]
        np.testing.assert_allclose(
            tied.vcov(regularize="auglag"),
            expected,
            rtol=1e-12,
            atol=1e-13 * np.abs(expected).max(),
        )

    def test_degrees_of_freedom(self, tied):
        assert tied.n_free_params_ == tied.theta_.size


# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------


class TestConfint:
    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_wald_fixed_rows_are_nan(self, design, solver):
        _, fixed = DESIGNS[design]
        m = _fit(design, solver)
        ci = m.confint()
        se = m.standard_errors()
        z = float(norm.ppf(0.975))
        free = _free(design)
        assert np.all(np.isnan(ci[list(fixed)]))
        np.testing.assert_allclose(
            ci[free],
            np.column_stack(
                (m.theta_[free] - z * se[free], m.theta_[free] + z * se[free])
            ),
            rtol=1e-12,
        )

    @pytest.mark.parametrize("ci_type", ["wald", "profile"])
    @pytest.mark.parametrize("design", list(DESIGNS))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_explicit_parm_on_fixed_row_is_nan_without_refit_or_warning(
        self, ci_type, design, solver, spy_optimize
    ):
        _, fixed = DESIGNS[design]
        m = _fit(design, solver)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ci = m.confint(parm=list(fixed), type=ci_type)
        assert ci.shape == (len(fixed), 2)
        assert np.all(np.isnan(ci))
        assert spy_optimize == []

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_profile_on_witness_no_longer_raises(self, solver):
        """parm=None on the witness: the fixed row is a silent nan, and each
        free row equals its own parm=[j] call."""
        m = _fit("lower", solver)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ci = m.confint(type="profile")
        assert np.all(np.isnan(ci[0]))
        assert np.all(np.isfinite(ci[1:]))
        assert np.all(ci[1:, 0] < m.theta_[1:])
        assert np.all(m.theta_[1:] < ci[1:, 1])
        np.testing.assert_array_equal(m.confint(type="profile", parm=[1]), ci[[1]])

    @pytest.mark.parametrize("ci_type", ["wald", "profile"])
    def test_mixed_parm_keeps_order(self, ci_type):
        m = _fit("upper", "auglag")
        ci = m.confint(parm=[4, 0, 4], type=ci_type)
        assert np.all(np.isnan(ci[[0, 2]]))
        np.testing.assert_array_equal(ci[1], m.confint(parm=[0], type=ci_type)[0])


# ---------------------------------------------------------------------------
# Profile intervals (ADR 0010, Decision 6)
# ---------------------------------------------------------------------------

CRIT = float(chi2.ppf(0.95, df=1))

# Issue #233, witness 1: the free fit ties θ1 = θ2 = θ3 at 1.996506; pinning
# θ2 0.3 above the tie keeps θ1 and θ3 tied to it.
WITNESS_C = 1.996506 + 0.3
WITNESS_PARM = (0, 1, 3, 4)
WITNESS_PINS: dict[str, dict[str, Any]] = {
    "interior": {"fixed_params": {2: WITNESS_C}},
    "upper": {"upper": 1.5},
}


@functools.cache
def _witness(design: str, solver: str) -> MLT:
    """An issue #233 witness; shared by tests, which must not mutate it."""
    y, support = _data()
    model = MLT(
        order=4,
        support=support,
        optimizer_config=OptimizerConfig(solver=solver, **WITNESS_PINS[design]),
    )
    return model.fit(y)


def _profile_recording_refits(
    model: MLT, parm: tuple[int, ...]
) -> tuple[np.ndarray, tuple[OptimizerConfig, ...]]:
    """``confint(type="profile")`` with the config of every refit, failing on
    any warning."""
    configs: list[OptimizerConfig] = []
    real = model_module._optimize

    def recording(*args: Any, **kwargs: Any) -> Any:
        configs.append(kwargs["config"])
        return real(*args, **kwargs)

    with mock.patch.object(model_module, "_optimize", recording):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ci = model.confint(type="profile", parm=list(parm))
    return ci, tuple(configs)


@functools.cache
def _witness_profile(solver: str) -> tuple[np.ndarray, tuple[OptimizerConfig, ...]]:
    return _profile_recording_refits(_witness("interior", solver), WITNESS_PARM)


def _lr(model: MLT, j: int, v: float) -> float:
    """The likelihood ratio 2(ℓ̂ − ℓ_p(v)) of a profile refit."""
    ll_hat = float(model.result_.log_likelihood)
    return 2.0 * (ll_hat - model._profile_loglik_at(j, float(v)))


class TestProfileRefitsKeepUserPins:
    """Witness 1: the refit used to replace ``fixed_params`` with its own pin,
    so it profiled a larger model and raised "better solution found"."""

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_witness_ties_its_neighbours_to_the_pin(self, solver):
        m = _witness("interior", solver)
        assert m.result_.converged
        assert m.theta_[1] == m.theta_[2] == m.theta_[3] == WITNESS_C

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_every_refit_carries_the_user_pin(self, solver):
        """Each refit pins θ2 = c and its own coefficient; at v = c the
        coefficients squeezed between them are fixed too (θ4 = c forces
        θ3 = c), which ``_parameter_pins`` derives (ADR 0010 Decision 9)."""
        _, configs = _witness_profile(solver)
        assert configs
        squeezed = 0
        for config in configs:
            assert config.fixed_params is not None
            assert len(config.fixed_params) == 2
            pins = optimizer_module._parameter_pins(config, N_COEF)
            assert pins[2] == WITNESS_C
            assert set(pins) - {2} <= set(range(N_COEF))
            if len(pins) > 2:
                squeezed += 1
                assert all(value == WITNESS_C for value in pins.values())
            else:
                assert len(pins) == 2
                assert set(pins) - {2} <= set(WITNESS_PARM)
        assert squeezed > 0

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_squeezed_refit_at_the_neighbour_is_verified(self, solver):
        """θ4 = θ2 = c forces θ3 = c: the refit at the bound pins θ3 too, so
        it verifies. With θ3 left to its two opposite rows the gate reported
        a rank-deficient active Jacobian on every solver."""
        m = _witness("interior", solver)
        y, support = _data()
        explicit = MLT(
            order=4,
            support=support,
            optimizer_config=OptimizerConfig(
                solver=solver, fixed_params=dict.fromkeys((2, 3, 4), WITNESS_C)
            ),
        ).fit(y)
        assert explicit.result_.converged
        np.testing.assert_allclose(
            m._profile_loglik_at(4, WITNESS_C),
            explicit.result_.log_likelihood,
            rtol=1e-12,
        )

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_tied_endpoints_are_the_pin_exactly(self, solver):
        """θ1 ≤ θ2 = c and θ3 ≥ c: θ1's upper and θ3's lower endpoints are c."""
        ci, _ = _witness_profile(solver)
        assert ci[WITNESS_PARM.index(1), 1] == WITNESS_C
        assert ci[WITNESS_PARM.index(3), 0] == WITNESS_C

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_other_endpoints_solve_the_lr_equation(self, solver):
        m = _witness("interior", solver)
        ci, _ = _witness_profile(solver)
        tied = {(1, 1), (3, 0)}
        for row, j in enumerate(WITNESS_PARM):
            for side in (0, 1):
                if (j, side) in tied:
                    continue
                v = ci[row, side]
                assert (v < m.theta_[j]) if side == 0 else (v > m.theta_[j])
                assert _lr(m, j, v) == pytest.approx(CRIT, abs=1e-4)

    def test_solvers_agree(self):
        cis = [_witness_profile(solver)[0] for solver in SOLVERS]
        for ci in cis[1:]:
            np.testing.assert_allclose(ci, cis[0], rtol=1e-6)

    def test_parm_none_equals_explicit_parm(self):
        m = _witness("interior", "auglag")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ci = m.confint(type="profile")
        assert np.all(np.isnan(ci[2]))
        np.testing.assert_array_equal(
            ci[list(WITNESS_PARM)], _witness_profile("auglag")[0]
        )

    def test_pinned_shift_coefficient_is_kept(self):
        """β fixed at 0 makes the shift column inert: the profile equals the
        unconditional model's. Without the pin the refit freed β and beat ℓ̂."""
        rng = np.random.default_rng(1)
        x = rng.normal(size=(80, 1))
        y = rng.normal(size=80) + 0.5 * x[:, 0]
        support = (float(y.min() - 0.1), float(y.max() + 0.1))
        reduced = MLT(
            order=4,
            support=support,
            optimizer_config=OptimizerConfig(fixed_params={5: 0.0}),
        ).fit(y, X=x)
        unconditional = MLT(order=4, support=support).fit(y)
        ci, configs = _profile_recording_refits(reduced, (1,))
        assert all(
            c.fixed_params is not None and c.fixed_params[5] == 0.0 for c in configs
        )
        np.testing.assert_allclose(
            ci, unconditional.confint(type="profile", parm=[1]), rtol=1e-6
        )


class TestProfileBracketStopsAtFixedNeighbour:
    """Witness 2: θ3 ≤ θ4 = 1.5, so the bracket must not step past 1.5. It
    used to, and the merged pins raised the monotonicity ``ValueError``."""

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_upper_root_lies_inside_the_bound(self, solver):
        m = _witness("upper", solver)
        assert m.result_.converged
        ci, configs = _profile_recording_refits(m, (3,))
        assert 1.45 < ci[0, 1] < 1.499
        assert ci[0, 0] < m.theta_[3]
        for v in ci[0]:
            assert _lr(m, 3, v) == pytest.approx(CRIT, abs=1e-4)
        assert configs
        for config in configs:
            assert config.upper == 1.5
            assert config.fixed_params is not None
            assert set(config.fixed_params) == {3}
            assert config.fixed_params[3] <= 1.5


# Strictly increasing fits on 20 normal draws whose likelihood ratio at the
# fixed neighbour c stays below χ²₁(0.95) (1.81 and 2.27 on the interior
# design, 2.12 on the upper one, at 5056ec4).
NEIGHBOUR_DESIGNS: dict[str, tuple[int, dict[str, Any]]] = {
    "interior": (0, {"fixed_params": {2: -0.51}}),
    "upper": (2, {"upper": 2.29}),
}
# (design, j, side, c)
NEIGHBOUR_CASES = [
    ("interior", 1, "upper", -0.51),
    ("interior", 3, "lower", -0.51),
    ("upper", 3, "upper", 2.29),
]


@functools.cache
def _neighbour_fit(design: str, solver: str) -> MLT:
    seed, pins = NEIGHBOUR_DESIGNS[design]
    y = np.random.default_rng(seed).normal(size=20)
    support = (float(y.min() - 0.1), float(y.max() + 0.1))
    model = MLT(
        order=4,
        support=support,
        optimizer_config=OptimizerConfig(solver=solver, **pins),
    )
    return model.fit(y)


class TestProfileEndpointAtFixedNeighbour:
    @pytest.mark.parametrize("case", NEIGHBOUR_CASES, ids=str)
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_endpoint_is_the_neighbour(self, case, solver):
        design, j, side, c = case
        m = _neighbour_fit(design, solver)
        assert m.result_.converged
        assert m.theta_[j] != c
        assert _lr(m, j, c) < CRIT
        ci, _ = _profile_recording_refits(m, (j,))
        at, other = (0, 1) if side == "lower" else (1, 0)
        assert ci[0, at] == c
        assert _lr(m, j, ci[0, other]) == pytest.approx(CRIT, abs=1e-4)

    @pytest.mark.parametrize(
        ("side", "anchor"),
        [("upper", 2.0), ("upper", 2.0 + 1e-9), ("lower", 2.0), ("lower", 2.0 - 1e-9)],
    )
    def test_estimate_on_the_neighbour_needs_no_refit(self, side, anchor):
        """θ̂_j = c (or past c by rounding): that side's endpoint is c."""

        def no_refit(v: float) -> float:
            raise AssertionError(f"refit at {v}")

        m = _witness("interior", "auglag")
        out = m._profile_root(
            no_refit, anchor=anchor, step=0.1, j=1, side=side, bound=2.0
        )
        assert out == 2.0


# ---------------------------------------------------------------------------
# Wald tests
# ---------------------------------------------------------------------------


class TestWaldTest:
    def test_fixed_only_row_raises_naming_it(self):
        m = _fit("lower", "auglag")
        R = np.eye(N_COEF)[[1, 0]]
        with pytest.raises(ValueError, match=r"row 1 .*theta\[0\]"):
            m.wald_test(R)

    @pytest.mark.parametrize("vcov", ["information", "sandwich"])
    def test_fixed_only_row_raises_for_either_vcov(self, vcov):
        m = _fit("interior", "slsqp")
        with pytest.raises(ValueError, match=r"row 0 .*theta\[2\]"):
            m.wald_test(2.0 * np.eye(N_COEF)[[2]], r=np.array([4.6]), vcov=vcov)

    def test_row_on_several_fixed_coefficients_names_them_all(self):
        m = _all_fixed_fit()
        with pytest.raises(ValueError, match=r"row 0 .*theta\[0\], theta\[1\]"):
            m.wald_test(np.array([[1.0, -1.0]]))

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_mixed_row_is_a_valid_test(self, solver):
        """θ1 − θ0 = 5 with θ0 fixed tests θ1 = 2 against Var(θ1)."""
        m = _fit("lower", solver)
        R = np.array([[-1.0, 1.0, 0.0, 0.0, 0.0]])
        res = m.wald_test(R, r=np.array([5.0]))
        expected = (m.theta_[1] - m.theta_[0] - 5.0) ** 2 / m.vcov()[1, 1]
        assert np.isfinite(res.statistic)
        np.testing.assert_allclose(res.statistic, expected, rtol=1e-10)
        assert res.df == 1


# ---------------------------------------------------------------------------
# Degrees of freedom and the all-fixed boundary
# ---------------------------------------------------------------------------


def _all_fixed_fit(solver: str = "auglag") -> MLT:
    """Order 1 with ``lower`` and ``upper``: no free coefficient at all."""
    y = np.random.default_rng(1).normal(size=60)
    support = (float(y.min() - 0.1), float(y.max() + 0.1))
    return MLT(
        order=1,
        support=support,
        optimizer_config=OptimizerConfig(solver=solver, lower=-2.0, upper=2.0),
    ).fit(y)


class TestDegreesOfFreedom:
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_all_fixed(self, solver, spy_optimize):
        m = _all_fixed_fit(solver)
        spy_optimize.clear()
        np.testing.assert_array_equal(m.theta_, [-2.0, 2.0])
        assert m.n_free_params_ == 0
        assert m.aic() == -2.0 * m.result_.log_likelihood
        assert m.bic() == -2.0 * m.result_.log_likelihood
        for regularize in ("active", "auglag", None):
            np.testing.assert_array_equal(
                m.vcov(regularize=regularize), np.zeros((2, 2))
            )
        np.testing.assert_array_equal(m.standard_errors(), [0.0, 0.0])
        for ci_type in ("wald", "profile"):
            assert np.all(np.isnan(m.confint(type=ci_type)))
        assert spy_optimize == []

    def test_anova_counts_a_pinned_shift_coefficient(self):
        """A model nested by fixing β = 0 has one degree of freedom fewer:
        anova() compares it with the full model (df 1) instead of refusing
        two models of equal size."""
        rng = np.random.default_rng(1)
        x = rng.normal(size=(80, 1))
        y = rng.normal(size=80) + 0.5 * x[:, 0]
        support = (float(y.min() - 0.1), float(y.max() + 0.1))
        full = MLT(order=4, support=support).fit(y, X=x)
        reduced = MLT(
            order=4,
            support=support,
            optimizer_config=OptimizerConfig(fixed_params={5: 0.0}),
        ).fit(y, X=x)
        unconditional = MLT(order=4, support=support).fit(y)
        assert reduced.n_free_params_ == unconditional.n_free_params_ == 5
        np.testing.assert_allclose(
            reduced.result_.log_likelihood,
            unconditional.result_.log_likelihood,
            rtol=1e-8,
        )
        result = anova(reduced, full)
        assert result.df[1] == 1
        assert result.deviance[1] > 0.0


# ---------------------------------------------------------------------------
# Every coefficient fixed (issue #243)
# ---------------------------------------------------------------------------
# When the pins cover every coefficient, optimize() evaluates the pinned point
# on every solver and every pin source, without an iterative solve: θ is the
# pins exactly, the gate certifies it on full θ with the pins as equality
# rows, and the result fields agree across solvers. R mlt 1.8.4 does the same
# (convergence 0, logLik at the pins, df 0). Before, SLSQP and trust-constr
# eliminated every pinned index and handed SciPy an empty vector, which
# aborted the process inside LAPACK.

ALL_FIXED_MESSAGE = (
    "every coefficient is fixed: the pinned point is evaluated without a solver run"
)

# design → OptimizerConfig pins of an order-1 model; all pin θ = [−2, 2].
ALL_FIXED_ORDER1: dict[str, dict[str, Any]] = {
    "fixed_params": {"fixed_params": {0: -2.0, 1: 2.0}},
    "lower_upper": {"lower": -2.0, "upper": 2.0},
    "fixed_params_and_lower": {"fixed_params": {1: 2.0}, "lower": -2.0},
    "fixed_params_and_upper": {"fixed_params": {0: -2.0}, "upper": 2.0},
    "all_three": {"fixed_params": {0: -2.0, 1: 2.0}, "lower": -2.0, "upper": 2.0},
}


def _order1_data() -> tuple[np.ndarray, tuple[float, float]]:
    y = np.random.default_rng(1).normal(size=60)
    return y, (float(y.min() - 0.1), float(y.max() + 0.1))


def _no_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any solver dispatch fail the test."""

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a solver ran on an all-fixed problem")

    for name in ("_optimize_auglag", "_optimize_scipy", "_restart_loop"):
        monkeypatch.setattr(optimizer_module, name, refuse)


def _assert_pinned_result(
    result: Any, theta: np.ndarray, nll: float, solver: str
) -> None:
    np.testing.assert_array_equal(result.theta, theta)
    np.testing.assert_allclose(result.log_likelihood, -nll, rtol=1e-14)
    assert result.converged is True
    assert result.verification["verdict"] == "verified"
    assert result.n_iter == 0
    assert result.n_restarts == 0
    assert result.solver_message == ALL_FIXED_MESSAGE
    for name in (
        "n_outer_iter",
        "kkt_residual",
        "rho_final",
        "mu_ineq",
        "lambda_eq",
        "constraint_A_ineq",
        "constraint_C_eq",
        "raw_success",
        "raw_status",
    ):
        assert getattr(result, name) is None, (solver, name)
    search = result.search
    assert search.budget == 1
    assert search.radii == (0.0,)
    assert search.statuses == ("verified",)
    np.testing.assert_array_equal(search.starts[0], theta)
    np.testing.assert_allclose(search.objectives, [nll], rtol=1e-14)
    assert search.verified_candidates == 1
    assert search.runner_up_gap is None


class TestEveryCoefficientFixed:
    @pytest.mark.parametrize("design", list(ALL_FIXED_ORDER1))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_order1_pin_sources(self, solver, design, monkeypatch):
        y, support = _order1_data()
        basis = BernsteinBasis(order=1, support=support)
        theta = np.array([-2.0, 2.0])
        nll = float(negative_log_likelihood(theta, basis, y))
        _no_solver(monkeypatch)
        config = OptimizerConfig(solver=solver, **ALL_FIXED_ORDER1[design])
        result = optimize(basis, y, config=config)
        _assert_pinned_result(result, theta, nll, solver)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_r_reference(self, solver, monkeypatch):
        """R mlt(fixed=) with all five coefficients: logLik, df 0 and AIC."""
        theta_r = np.loadtxt(REF_DIR / "all_fixed_theta.txt", dtype=np.float64)
        ll_r, df_r, aic_r = np.loadtxt(
            REF_DIR / "all_fixed_loglik.txt", dtype=np.float64
        )
        y, support = _data()
        _no_solver(monkeypatch)
        model = BoxCox(
            order=4,
            support=support,
            optimizer_config=OptimizerConfig(
                solver=solver, fixed_params=dict(enumerate(theta_r.tolist()))
            ),
        ).fit(y)
        np.testing.assert_array_equal(model.theta_, theta_r)
        np.testing.assert_allclose(
            model.result_.log_likelihood, ll_r, rtol=1e-6, atol=1e-10
        )
        assert model.n_free_params_ == df_r == 0
        np.testing.assert_allclose(model.aic(), aic_r, rtol=1e-6, atol=1e-10)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_shift_scaled_and_exponential_designs(self, solver, monkeypatch):
        """β, γ and the exponential support rows are pinned too: every
        constraint row is constant, checked and dropped (ADR 0010)."""
        rng = np.random.default_rng(243)
        n = 40
        x = rng.normal(size=(n, 1))
        y = rng.uniform(0.1, 2.0, size=n)
        basis = BernsteinBasis(order=2, support=(0.0, 2.1))
        cases = [
            ({"X": x}, np.array([-1.0, 0.0, 1.0, 0.5]), "normal"),
            ({"scaling": x}, np.array([-1.0, 0.0, 1.0, 0.3]), "normal"),
            ({"X": x}, np.array([3.0, 4.0, 5.0, 0.5]), "exponential"),
        ]
        _no_solver(monkeypatch)
        for data, theta, dist in cases:
            nll = float(
                negative_log_likelihood(theta, basis, y, base_distribution=dist, **data)
            )
            config = OptimizerConfig(
                solver=solver, fixed_params=dict(enumerate(theta.tolist()))
            )
            result = optimize(basis, y, config=config, base_distribution=dist, **data)
            _assert_pinned_result(result, theta, nll, solver)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_truncated_fit_runs_no_search(self, solver, monkeypatch):
        """The K = 5 default of a truncated fit has nothing to explore."""
        y, support = _order1_data()
        cd = CensoredData(
            exact=y.copy(),
            lower=y.copy(),
            upper=y.copy(),
            trunc_lower=np.full(y.size, support[0] + 0.05),
        )
        basis = BernsteinBasis(order=1, support=support)
        theta = np.array([-2.0, 2.0])
        nll = float(negative_log_likelihood(theta, basis, cd))
        _no_solver(monkeypatch)
        config = OptimizerConfig(solver=solver, fixed_params={0: -2.0, 1: 2.0})
        result = optimize(basis, cd, config=config)
        _assert_pinned_result(result, theta, nll, solver)
        assert result.random_seed == 0

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_one_observation(self, solver):
        y = np.array([0.3])
        basis = BernsteinBasis(order=1, support=(0.0, 1.0))
        theta = np.array([-1.0, 1.0])
        config = OptimizerConfig(solver=solver, fixed_params={0: -1.0, 1: 1.0})
        result = optimize(basis, y, config=config)
        nll = float(negative_log_likelihood(theta, basis, y))
        _assert_pinned_result(result, theta, nll, solver)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_violated_constant_row_raises_before_evaluation(self, solver):
        y, support = _order1_data()
        basis = BernsteinBasis(order=1, support=support)
        config = OptimizerConfig(solver=solver, fixed_params={0: 2.0, 1: -2.0})
        with pytest.raises(ValueError, match="fixed_params"):
            optimize(basis, y, config=config)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_zero_density_at_the_pins_raises(self, solver):
        """θ0 = θ1 makes h flat: every exact observation has density 0, so
        there is no usable candidate."""
        y, support = _order1_data()
        basis = BernsteinBasis(order=1, support=support)
        config = OptimizerConfig(solver=solver, fixed_params={0: 1.0, 1: 1.0})
        with pytest.raises(RuntimeError, match="every coefficient is fixed"):
            optimize(basis, y, config=config)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_inference_through_fixed_params(self, solver):
        y, support = _order1_data()
        m = MLT(
            order=1,
            support=support,
            optimizer_config=OptimizerConfig(
                solver=solver, fixed_params={0: -2.0, 1: 2.0}
            ),
        ).fit(y)
        np.testing.assert_array_equal(m.theta_, [-2.0, 2.0])
        assert m.n_free_params_ == 0
        for regularize in ("active", "auglag", None):
            np.testing.assert_array_equal(
                m.vcov(regularize=regularize), np.zeros((2, 2))
            )
        for ci_type in ("wald", "profile"):
            assert np.all(np.isnan(m.confint(type=ci_type)))

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_profile_of_the_only_free_coefficient(self, solver):
        """Each refit pins θ1 beside the user's fixed_params pin on θ0, so
        nothing is free; this aborted the process on the SciPy solvers."""
        y, support = _order1_data()
        pinned = MLT(
            order=1,
            support=support,
            optimizer_config=OptimizerConfig(solver=solver, fixed_params={0: -2.0}),
        ).fit(y)
        bounded = MLT(
            order=1,
            support=support,
            optimizer_config=OptimizerConfig(solver=solver, lower=-2.0),
        ).fit(y)
        ci = pinned.confint(type="profile")
        assert np.all(np.isnan(ci[0]))
        assert np.all(np.isfinite(ci[1]))
        np.testing.assert_allclose(ci[1], bounded.confint(type="profile")[1], rtol=1e-6)


# ---------------------------------------------------------------------------
# Squeezed coefficients (issue #245, ADR 0010 Decision 9)
# ---------------------------------------------------------------------------
# Monotonicity forces a free basis coefficient θ_k between two fixed basis
# coefficients of equal value c (l < k < r) onto c: c ≤ θ_k ≤ c on the whole
# feasible set. It is a fixed coefficient, and optimize() pins it. The witness
# fixes θ2 = θ4 = c, which squeezes θ3; R's reference is the written-out fit
# with θ2 = θ3 = θ4 = c (block "Squeezed coefficient").

SQUEEZE_C = WITNESS_C
SQUEEZE_PINS = {2: SQUEEZE_C, 4: SQUEEZE_C}
SQUEEZED_FIXED = (2, 3, 4)
SQUEEZED_FREE = np.array([0, 1])


def _squeezed_ref() -> dict[str, np.ndarray]:
    return {
        name: np.loadtxt(_ref_path_squeezed(name), dtype=np.float64)
        for name in ("theta", "vcov", "confint", "loglik")
    }


def _ref_path_squeezed(name: str) -> pathlib.Path:
    path = REF_DIR / f"squeezed_{name}.txt"
    if not path.exists():
        pytest.skip(f"{path.name} missing; run reference/generate_reference.R")
    return path


@functools.cache
def _squeezed(solver: str, written_out: bool = False) -> MLT:
    """The squeezed witness, or its written-out form; must not be mutated."""
    y, support = _data()
    pins = dict.fromkeys(SQUEEZED_FIXED, SQUEEZE_C) if written_out else SQUEEZE_PINS
    model = MLT(
        order=4,
        support=support,
        optimizer_config=OptimizerConfig(solver=solver, fixed_params=dict(pins)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return model.fit(y)


class TestSqueezedPins:
    """``_parameter_pins`` is the single source: user pins plus the squeeze."""

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            ({}, {}),
            ({"fixed_params": {2: 1.0, 4: 1.0}}, {2: 1.0, 3: 1.0, 4: 1.0}),
            ({"fixed_params": {1: 1.0, 4: 1.0}}, {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}),
            ({"lower": 1.0, "fixed_params": {2: 1.0}}, {0: 1.0, 1: 1.0, 2: 1.0}),
            ({"fixed_params": {2: 1.0}, "upper": 1.0}, {2: 1.0, 3: 1.0, 4: 1.0}),
            ({"lower": 1.0, "upper": 1.0}, dict.fromkeys(range(5), 1.0)),
            # Adjacent equal pins squeeze nothing; that row is Decision 7's.
            ({"fixed_params": {2: 1.0, 3: 1.0}}, {2: 1.0, 3: 1.0}),
            # Unequal pins leave the coefficient between them free.
            ({"fixed_params": {1: 0.0, 3: 1.0}}, {1: 0.0, 3: 1.0}),
            # Two separate segments.
            (
                {"lower": 0.0, "fixed_params": {2: 0.0, 3: 1.0}, "upper": 1.0},
                {0: 0.0, 1: 0.0, 2: 0.0, 3: 1.0, 4: 1.0},
            ),
            # Only consecutive pins squeeze: θ1 = 0 < θ3 = 1 frees θ2.
            (
                {"fixed_params": {0: 0.0, 1: 0.0, 3: 1.0}},
                {0: 0.0, 1: 0.0, 3: 1.0},
            ),
            # Shift coefficients are outside the monotone block.
            ({"fixed_params": {4: 1.0, 6: 1.0}}, {4: 1.0, 6: 1.0}),
        ],
    )
    def test_squeeze(self, config, expected):
        pins = optimizer_module._parameter_pins(OptimizerConfig(**config), 5)
        assert pins == expected
        assert all(isinstance(v, float) for v in pins.values())

    def test_user_config_is_not_modified(self):
        config = OptimizerConfig(fixed_params={2: 1.0, 4: 1.0})
        optimizer_module._parameter_pins(config, 5)
        assert config.fixed_params == {2: 1.0, 4: 1.0}


class TestSqueezedCoefficient:
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_fit_is_verified_at_c_exactly(self, solver):
        """It was ``inconclusive`` on every solver: θ3's two monotonicity
        rows restrict to e₃ and −e₃, a rank-deficient active Jacobian."""
        m = _squeezed(solver)
        assert m.result_.converged
        assert m.result_.verification["verdict"] == "verified"
        assert np.all(m.theta_[list(SQUEEZED_FIXED)] == SQUEEZE_C)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_equals_the_written_out_fit(self, solver):
        m = _squeezed(solver)
        explicit = _squeezed(solver, written_out=True)
        np.testing.assert_allclose(m.theta_, explicit.theta_, rtol=1e-12, atol=0)
        np.testing.assert_allclose(
            m.result_.log_likelihood, explicit.result_.log_likelihood, rtol=1e-12
        )

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_user_config_keeps_what_the_user_wrote(self, solver):
        assert _squeezed(solver).optimizer_config.fixed_params == SQUEEZE_PINS

    def test_constant_rows_are_dropped(self):
        """With θ3 fixed, the rows θ3 − θ2 and θ4 − θ3 are constant rows
        (Decision 7): auglag keeps the two monotonicity rows on θ0, θ1, θ2."""
        m = _squeezed("auglag")
        assert m._A_ineq_ is not None
        np.testing.assert_array_equal(m._A_ineq_, np.diff(np.eye(N_COEF), axis=0)[:2])

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_matches_R(self, solver):
        """R's written-out fit: logLik, df 2 and AIC at the CLAUDE.md
        tolerance; θ to R's auglag stopping error."""
        ref = _squeezed_ref()
        ll_r, df_r, aic_r = ref["loglik"]
        m = _squeezed(solver)
        np.testing.assert_allclose(
            m.result_.log_likelihood, ll_r, rtol=1e-6, atol=1e-10
        )
        assert m.n_free_params_ == df_r == 2
        np.testing.assert_allclose(m.aic(), aic_r, rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(m.theta_, ref["theta"], rtol=2e-5, atol=1e-8)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_vcov_and_wald_match_R(self, solver):
        """At R's θ̂: the free block is R's ``vcov``, the squeezed rows and
        columns are exactly zero, and ``confint`` is R's with ``NA`` on
        θ2..θ4."""
        y, _ = _data()
        ref = _squeezed_ref()
        m = copy.copy(_squeezed(solver))
        m.theta_ = ref["theta"].copy()
        m.hessian_ = hessian(m.theta_, m.basis, y)
        for regularize in ("active", "auglag", None):
            V = m.vcov(regularize=regularize)
            np.testing.assert_allclose(
                V[np.ix_(SQUEEZED_FREE, SQUEEZED_FREE)],
                ref["vcov"],
                rtol=1e-6,
                atol=1e-10,
            )
            _assert_fixed_rows_zero(V, SQUEEZED_FIXED)
        np.testing.assert_allclose(m.confint(), ref["confint"], rtol=1e-6, atol=1e-10)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_intervals_are_nan_without_refit_or_warning(self, solver, spy_optimize):
        m = _squeezed(solver)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for ci_type in ("wald", "profile"):
                assert np.all(np.isnan(m.confint(parm=[3], type=ci_type)))
        assert spy_optimize == []

    def test_wald_test_refuses_the_squeezed_coefficient(self):
        m = _squeezed("auglag")
        with pytest.raises(ValueError, match=r"row 0 .*theta\[3\]"):
            m.wald_test(np.eye(N_COEF)[[3]], r=np.array([SQUEEZE_C]))

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_lower_equal_upper_is_an_all_fixed_fit(self, solver, monkeypatch):
        """``lower = upper = c`` squeezes every basis coefficient: Decision 8
        evaluates the pinned point and runs no solver. h is then flat, every
        density is zero, so the evaluation raises."""
        y, support = _order1_data()
        basis = BernsteinBasis(order=3, support=support)
        _no_solver(monkeypatch)
        config = OptimizerConfig(solver=solver, lower=1.0, upper=1.0)
        with pytest.raises(RuntimeError, match="every coefficient is fixed"):
            optimize(basis, y, config=config)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_shift_model(self, solver):
        """A covariate does not change the squeeze: θ_b[1..3] = c, β free."""
        rng = np.random.default_rng(245)
        x = rng.normal(size=(80, 1))
        y = 0.5 * x[:, 0] + rng.normal(size=80)
        support = (float(y.min() - 0.1), float(y.max() + 0.1))
        basis = BernsteinBasis(order=4, support=support)
        config = OptimizerConfig(solver=solver, fixed_params={1: 0.5, 3: 0.5})
        result = optimize(basis, y, X=x, config=config)
        assert result.converged
        assert result.verification["verdict"] == "verified"
        assert np.all(result.theta[1:4] == 0.5)
        assert np.isfinite(result.theta[5])


# ---------------------------------------------------------------------------
# Forced coefficients (issue #262, ADR 0010 Decision 10)
# ---------------------------------------------------------------------------
# On an exponential fit the support row is θ0 ≥ −offset_i (with covariates
# θ0 + x_i·β ≥ −offset_i). With θ1 pinned at the floor 0, monotonicity
# gives θ0 ≤ 0 as well, so the pin forces θ0 = 0. A forced coefficient is a
# fixed coefficient.


def _forced_ref_path(name: str) -> pathlib.Path:
    path = REF_DIR / f"forced_coef_{name}.txt"
    if not path.exists():
        pytest.skip(f"{path.name} missing; run reference/generate_reference.R")
    return path


def _load_forced_writer() -> Any:
    spec = importlib.util.spec_from_file_location(
        "write_forced_coef_data", REF_DIR / "write_forced_coef_data.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def _forced_y() -> np.ndarray:
    return np.loadtxt(_forced_ref_path("y"), dtype=np.float64)


@functools.cache
def _forced(solver: str, written_out: bool = False) -> MLT:
    """The #257 witness with θ1 pinned at the floor; must not be mutated."""
    y = _forced_y()
    pins = {0: 0.0, 1: 0.0} if written_out else {1: 0.0}
    model = MLT(
        order=3,
        support=(0.0, float(y.max() + 0.1)),
        base_distribution="exponential",
        optimizer_config=OptimizerConfig(
            solver=solver, fixed_params=pins, random_state=0
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return model.fit(y)


def _rows(
    n_params: int,
    *,
    X: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    q_s: int = 0,
    X_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    total = n_params + (0 if X is None else X.shape[1]) + q_s
    rows = optimizer_module._linear_support_rows(
        n_params,
        total,
        nonneg_lower=True,
        X=X,
        offset=offset,
        q_s=q_s,
        X_scale=X_scale,
    )
    assert rows is not None
    return rows


class TestLinearSupportRows:
    def test_monotonicity_then_support_rows(self):
        X = np.array([[1.0], [-2.0]])
        A, b = _rows(3, X=X, offset=np.array([0.5, 0.0]))
        np.testing.assert_array_equal(
            A,
            [
                [-1.0, 1.0, 0.0, 0.0],
                [0.0, -1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, -2.0],
            ],
        )
        np.testing.assert_array_equal(b, [0.0, 0.0, -0.5, 0.0])

    @pytest.mark.parametrize(
        "kwargs",
        [
            # Not exponential: no support rows.
            dict(nonneg_lower=False, X=None, offset=None, q_s=0, X_scale=None),
            # Scaled with a shift block: the nonlinear block (ADR 0005).
            dict(
                nonneg_lower=True,
                X=np.array([[1.0]]),
                offset=None,
                q_s=1,
                X_scale=np.array([[0.5]]),
            ),
        ],
    )
    def test_none_without_linear_support_rows(self, kwargs):
        total = 3 + (0 if kwargs["X"] is None else 1) + kwargs["q_s"]
        assert optimizer_module._linear_support_rows(3, total, **kwargs) is None

    def test_scaled_without_shift_and_offset_is_linear(self):
        """The collapse θ_b[0] ≥ 0 (ADR 0005 Decision 2): γ has a zero column."""
        A, _ = _rows(3, q_s=1, X_scale=np.ones((2, 1)))
        np.testing.assert_array_equal(A[-1], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(A[:, 3], 0.0)


class TestFeasibleRanges:
    def test_unconditional_floor(self):
        """θ0 ≥ 0 and monotonicity: every basis coefficient lies in [0, ∞)."""
        ranges = optimizer_module._feasible_ranges({}, _rows(4), [0, 1, 2, 3])
        assert ranges == dict.fromkeys(range(4), (0.0, np.inf))

    def test_pins_bound_from_both_sides(self):
        ranges = optimizer_module._feasible_ranges({2: 1.5}, _rows(4), [0, 1, 3])
        assert ranges == {0: (0.0, 1.5), 1: (0.0, 1.5), 3: (1.5, np.inf)}

    def test_offset_moves_the_floor(self):
        rows = _rows(3, offset=np.array([-0.25, 0.5]))
        assert optimizer_module._feasible_ranges({}, rows, [0]) == {0: (0.25, np.inf)}

    def test_shift_coefficient(self):
        """θ0 ≤ θ1 = 1 and θ0 + 2β ≥ 0, θ0 − β ≥ 0 give β ∈ [−1/2, 1]."""
        rows = _rows(2, X=np.array([[2.0], [-1.0]]))
        lo, hi = optimizer_module._feasible_ranges({1: 1.0}, rows, [2])[2]
        np.testing.assert_allclose([lo, hi], [-0.5, 1.0], rtol=1e-12)

    def test_untouched_coefficient_is_unbounded(self):
        """A zero covariate column (and γ) appears in no row."""
        rows = _rows(2, X=np.array([[0.0], [0.0]]))
        assert optimizer_module._feasible_ranges({}, rows, [2]) == {
            2: (-np.inf, np.inf)
        }

    @pytest.mark.parametrize(
        "pins",
        [
            {1: -1.0},  # θ0 ≥ 0 and θ0 ≤ −1: an infeasible LP.
            {0: -1.0},  # A violated constant row (ConstantRowError later).
        ],
    )
    def test_infeasible_pins_give_unknown_ranges(self, pins):
        free = [j for j in range(3) if j not in pins]
        ranges = optimizer_module._feasible_ranges(pins, _rows(3), free)
        assert ranges == dict.fromkeys(free, (-np.inf, np.inf))

    def test_empty_request(self):
        assert optimizer_module._feasible_ranges({}, _rows(3), []) == {}


class TestForcedPins:
    """``_parameter_pins`` with the linear rows adds the forced coefficients."""

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            ({}, {}),
            ({"fixed_params": {1: 0.0}}, {0: 0.0, 1: 0.0}),
            ({"fixed_params": {2: 0.0}}, {0: 0.0, 1: 0.0, 2: 0.0}),
            ({"upper": 0.0}, dict.fromkeys(range(4), 0.0)),
            # A positive pin leaves θ0 the range [0, 1].
            ({"fixed_params": {1: 1.0}}, {1: 1.0}),
            # Within 1e-8·max(1, |c|) of the floor: forced onto c exactly.
            ({"fixed_params": {1: 5e-9}}, {0: 5e-9, 1: 5e-9}),
            ({"fixed_params": {1: 2e-8}}, {1: 2e-8}),
            # θ0 pinned: nothing above it is bounded.
            ({"lower": 0.0}, {0: 0.0}),
        ],
    )
    def test_unconditional(self, config, expected):
        pins = optimizer_module._parameter_pins(OptimizerConfig(**config), 4, _rows(4))
        assert pins == expected
        assert all(isinstance(v, float) for v in pins.values())

    def test_without_rows_nothing_is_forced(self):
        config = OptimizerConfig(fixed_params={1: 0.0})
        assert optimizer_module._parameter_pins(config, 4) == {1: 0.0}

    def test_beta_of_both_signs_is_forced_to_zero(self):
        rows = _rows(3, X=np.array([[1.5], [-0.5], [2.0]]))
        pins = optimizer_module._parameter_pins(OptimizerConfig(lower=0.0), 3, rows)
        assert pins == {0: 0.0, 3: 0.0}

    def test_beta_takes_the_lp_midpoint(self):
        """θ0 = 0 with θ0 + β ≥ 1 and θ0 − β ≥ −1: β = 1, which is no pin
        value."""
        rows = _rows(3, X=np.array([[1.0], [-1.0]]), offset=np.array([-1.0, 1.0]))
        pins = optimizer_module._parameter_pins(OptimizerConfig(lower=0.0), 3, rows)
        assert pins.keys() == {0, 3}
        np.testing.assert_allclose(pins[3], 1.0, rtol=0, atol=1e-12)

    def test_beta_of_one_sign_is_not_forced(self):
        rows = _rows(3, X=np.array([[1.0], [2.0]]))
        pins = optimizer_module._parameter_pins(OptimizerConfig(lower=0.0), 3, rows)
        assert pins == {0: 0.0}

    def test_gamma_is_never_forced(self):
        rows = _rows(4, q_s=1, X_scale=np.ones((3, 1)))
        config = OptimizerConfig(fixed_params={1: 0.0})
        assert optimizer_module._parameter_pins(config, 4, rows) == {0: 0.0, 1: 0.0}

    def test_squeezed_coefficients_are_kept(self):
        config = OptimizerConfig(fixed_params={1: 1.0, 3: 1.0})
        assert optimizer_module._parameter_pins(config, 5, _rows(5)) == {
            1: 1.0,
            2: 1.0,
            3: 1.0,
        }

    def test_no_lp_without_a_pin(self, monkeypatch):
        def fail(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("the LP ran without a pin")

        monkeypatch.setattr(optimizer_module, "linprog", fail)
        assert optimizer_module._parameter_pins(OptimizerConfig(), 4, _rows(4)) == {}


class TestForcedCoefficient:
    def test_data_matches_the_writer(self):
        np.testing.assert_array_equal(_forced_y(), _load_forced_writer().draw())

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_fit_is_verified(self, solver):
        """Before #262 every solver reported ``inconclusive``: the rows
        θ0 ≥ 0 and θ0 ≤ θ1 = 0 leave no interior, so MFCQ fails."""
        m = _forced(solver)
        assert m.result_.converged
        assert m.result_.verification["verdict"] == "verified"
        assert np.all(m.theta_[:2] == 0.0)
        np.testing.assert_array_equal(m._fixed_idx_, [0, 1])
        assert m.n_free_params_ == 2

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_matches_R(self, solver):
        """R's ``mlt(fixed=)`` with Bs1(y) = Bs2(y) = 0 written out."""
        ll_r, df_r, aic_r = np.loadtxt(_forced_ref_path("loglik"))
        theta_r = np.loadtxt(_forced_ref_path("theta"))
        m = _forced(solver)
        np.testing.assert_allclose(
            m.result_.log_likelihood, ll_r, rtol=1e-6, atol=1e-10
        )
        assert m.n_free_params_ == df_r == 2
        np.testing.assert_allclose(m.aic(), aic_r, rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(m.theta_, theta_r, rtol=1e-6, atol=1e-10)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_equals_the_written_out_fit(self, solver):
        m, explicit = _forced(solver), _forced(solver, written_out=True)
        np.testing.assert_allclose(m.theta_, explicit.theta_, rtol=1e-12, atol=0)
        np.testing.assert_array_equal(m._fixed_idx_, explicit._fixed_idx_)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_user_config_keeps_what_the_user_wrote(self, solver):
        assert _forced(solver).optimizer_config.fixed_params == {1: 0.0}

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_inference_conditions_on_it(self, solver, spy_optimize):
        m = _forced(solver)
        _assert_fixed_rows_zero(m.vcov(), (0, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.all(np.isnan(m.confint(parm=[0], type="profile")))
        assert spy_optimize == []

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_beta_forced_to_zero(self, solver):
        """One covariate of both signs, offset 0, θ0 pinned at 0: the rows
        θ0 + x_i·β ≥ 0 force β = 0."""
        rng = np.random.default_rng(262)
        x = rng.normal(size=(80, 1))
        y = rng.exponential(size=80)
        m = MLT(
            order=3,
            support=(0.0, float(y.max() + 0.1)),
            base_distribution="exponential",
            optimizer_config=OptimizerConfig(solver=solver, lower=0.0, random_state=0),
        ).fit(y, x)
        assert m.result_.verification["verdict"] == "verified"
        np.testing.assert_array_equal(m._fixed_idx_, [0, 4])
        assert m.theta_[0] == 0.0 and m.theta_[4] == 0.0
        assert m.n_free_params_ == 3

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_forced_beta_off_a_pin_value(self, solver):
        """β forced onto the LP midpoint 1: the rows it makes constant are
        checked against the gate's tolerance, not exactly, and the fit has
        the written-out fit's likelihood."""
        rng = np.random.default_rng(2621)
        n = 60
        x = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)[:, None]
        y = rng.exponential(size=n) + 0.1
        basis = BernsteinBasis(order=3, support=(0.0, float(y.max() + 0.1)))
        results = [
            optimize(
                basis,
                y,
                X=x,
                config=OptimizerConfig(solver=solver, random_state=0, **pins),
                base_distribution="exponential",
                offset=-x[:, 0],
            )
            for pins in ({"lower": 0.0}, {"fixed_params": {0: 0.0, 4: 1.0}})
        ]
        forced, written = results
        assert forced.verification["verdict"] == "verified"
        np.testing.assert_allclose(forced.theta[4], 1.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            forced.log_likelihood, written.log_likelihood, rtol=1e-9, atol=1e-10
        )


# ---------------------------------------------------------------------------
# Scaled support rows (issue #272, ADR 0010 Decision 12)
# ---------------------------------------------------------------------------
# The scaled rows θ0·fᵢ + x_d,i·β ≥ −offsetᵢ, fᵢ = exp(0.5·x_s,i·γ), are
# nonlinear. For θ0 ≤ 0, e^u ≥ 1 + u gives the relaxed linear rows
# κᵢθ0 + 0.5κᵢx_s,i,R·δ + x_d,i·β ≥ −offsetᵢ, θ0 ≤ 0, with δ = θ0·γ_R free,
# whose ranges enclose the true ones. With every γ fixed the rows are exactly
# linear (Decision 10 as written).

# The hull design: 0 lies in the interior of the convex hull of the rows
# (x_d,i, x_s,i), so the relaxed floor is exactly −offset.
_HULL_X = np.array([[1.0], [-1.0], [0.0], [0.0]])
_HULL_XS = np.array([[0.0], [0.0], [1.0], [-1.0]])


def _scaled_rows(
    n_params: int,
    X: np.ndarray | None,
    X_scale: np.ndarray,
    offset: np.ndarray,
) -> Any:
    total = n_params + (0 if X is None else X.shape[1]) + X_scale.shape[1]
    rows = optimizer_module._range_rows(
        n_params,
        total,
        nonneg_lower=True,
        X=X,
        offset=offset,
        q_s=X_scale.shape[1],
        X_scale=X_scale,
    )
    assert isinstance(rows, optimizer_module._ScaledRows)
    return rows


def _hull_rows(offset: float = 0.2) -> Any:
    return _scaled_rows(3, _HULL_X, _HULL_XS, np.full(4, offset))


def _true_floor(X: np.ndarray, X_scale: np.ndarray, offset: np.ndarray) -> float:
    """min θ0 over the exact scaled rows, for a floor below 0 (test-only).

    For θ0 = −t < 0 the rows read ``t·exp(0.5·x_s,i·γ) ≤ offsetᵢ + x_d,i·β``,
    i.e. ``log t + 0.5·x_s,i·γ − log(offsetᵢ + x_d,i·β) ≤ 0``: a convex
    programme in (log t, β, γ). Its maximum s* gives the floor ``−exp(s*)``.

    SLSQP's point is accepted only with a KKT certificate, which proves
    global optimality for a convex programme: on the rows active to 1e-7,
    multipliers λ ≥ 0 (NNLS) with Σλᵢ = 1, Σλᵢ·x_d,i/(offsetᵢ + x_d,i·β) = 0
    and Σλᵢ·x_s,i = 0, to 1e-8.
    """
    from scipy.optimize import minimize, nnls

    q_d = X.shape[1]

    def rows(z: np.ndarray) -> np.ndarray:
        s, beta, gamma = z[0], z[1 : 1 + q_d], z[1 + q_d :]
        arg = offset + X @ beta
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log(arg) - 0.5 * (X_scale @ gamma) - s

    def jac(z: np.ndarray) -> np.ndarray:
        arg = offset + X @ z[1 : 1 + q_d]
        return np.column_stack(
            [-np.ones(len(offset)), X / arg[:, None], -0.5 * X_scale]
        )

    z0 = np.zeros(1 + q_d + X_scale.shape[1])
    z0[0] = float(np.log(offset.min())) - 1.0
    res = minimize(
        lambda z: -z[0],
        z0,
        jac=lambda z: -np.eye(z.size)[0],
        constraints=[{"type": "ineq", "fun": rows, "jac": jac}],
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 2000},
    )
    values = rows(res.x)
    assert np.all(values >= -1e-10)
    active = values <= 1e-7
    # KKT of max s: e_s = Σ λᵢ·(−∇cᵢ), i.e. M λ = e_s with M's columns
    # (1, x_d,i/argᵢ, 0.5·x_s,i).
    M = -jac(res.x)[active].T
    target = np.zeros(M.shape[0])
    target[0] = 1.0
    _, residual = nnls(M, target)
    assert residual <= 1e-8, (res.message, residual)
    return -float(np.exp(res.x[0]))


class TestRangeRows:
    def test_scaled_block_gives_scaled_rows(self):
        rows = _hull_rows()
        np.testing.assert_array_equal(rows.support.X, _HULL_X)
        np.testing.assert_array_equal(rows.support.X_scale, _HULL_XS)
        np.testing.assert_array_equal(rows.support.offset, np.full(4, 0.2))
        A, b = rows.monotone
        np.testing.assert_array_equal(
            A, [[-1.0, 1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 1.0, 0.0, 0.0]]
        )
        np.testing.assert_array_equal(b, [0.0, 0.0])

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(X=np.array([[1.0], [-2.0]]), offset=np.array([0.5, 0.0])),
            dict(X=None, offset=None, q_s=1, X_scale=np.ones((2, 1))),
        ],
    )
    def test_linear_rows_are_unchanged(self, kwargs):
        kwargs = {"q_s": 0, "X_scale": None, **kwargs}
        total = 3 + (0 if kwargs["X"] is None else 1) + kwargs["q_s"]
        rows = optimizer_module._range_rows(3, total, nonneg_lower=True, **kwargs)
        A, b = optimizer_module._linear_support_rows(
            3, total, nonneg_lower=True, **kwargs
        )
        assert isinstance(rows, tuple)
        np.testing.assert_array_equal(rows[0], A)
        np.testing.assert_array_equal(rows[1], b)

    def test_none_without_support_rows(self):
        rows = optimizer_module._range_rows(
            3, 3, nonneg_lower=False, X=None, offset=None, q_s=0, X_scale=None
        )
        assert rows is None


class TestScaledFeasibleRanges:
    def test_relaxed_floor_is_exact_on_the_hull(self):
        """No pins: every basis coefficient lies in [−0.2, ∞); β and γ are
        unknown, because θ0 can be positive."""
        ranges = optimizer_module._feasible_ranges({}, _hull_rows(), list(range(5)))
        for j in range(3):
            assert ranges[j][1] == np.inf
            np.testing.assert_allclose(ranges[j][0], -0.2, rtol=0, atol=1e-15)
        assert ranges[3] == ranges[4] == (-np.inf, np.inf)

    def test_theta0_on_the_floor_forces_beta_and_gamma(self):
        ranges = optimizer_module._feasible_ranges(
            {0: -0.2}, _hull_rows(), [1, 2, 3, 4]
        )
        np.testing.assert_allclose(ranges[1][0], -0.2, rtol=0, atol=1e-15)
        assert ranges[1][1] == np.inf
        for j in (3, 4):
            np.testing.assert_allclose(ranges[j], [0.0, 0.0], rtol=0, atol=1e-15)

    def test_theta0_below_zero_bounds_gamma_through_delta(self):
        """θ0 = a = −0.1 above the floor −0.2: the rows ±β ≥ −0.1 and
        ±δ/2 ≥ −0.1 give β ∈ [−0.1, 0.1], δ ∈ [−0.2, 0.2] and
        γ = δ/a ∈ [−2, 2]."""
        ranges = optimizer_module._feasible_ranges({0: -0.1}, _hull_rows(), [3, 4])
        np.testing.assert_allclose(ranges[3], [-0.1, 0.1], rtol=1e-12)
        np.testing.assert_allclose(ranges[4], [-2.0, 2.0], rtol=1e-12)

    @pytest.mark.parametrize("a", [0.0, 0.3])
    def test_gamma_is_unknown_unless_theta0_is_fixed_below_zero(self, a):
        """At a = 0 the rows do not involve γ; above 0 the relaxation does
        not apply, so β is unknown too."""
        ranges = optimizer_module._feasible_ranges({0: a}, _hull_rows(), [1, 3, 4])
        assert ranges[4] == (-np.inf, np.inf)
        assert ranges[1] == (a, np.inf)
        if a > 0.0:
            assert ranges[3] == (-np.inf, np.inf)

    def test_positive_floor_ends_at_zero(self):
        """offset ≡ −0.2: the relaxed rows have no point with θ0 ≤ 0, so the
        end is L₊ = 0, valid but slack (the true floor is 0.2)."""
        rows = _scaled_rows(3, None, np.array([[1.0], [-1.0]]), np.full(2, -0.2))
        ranges = optimizer_module._feasible_ranges({}, rows, [0, 1, 2])
        assert ranges == dict.fromkeys(range(3), (0.0, np.inf))

    def test_upper_ends_come_from_monotonicity_and_pins(self):
        ranges = optimizer_module._feasible_ranges({2: 1.5}, _hull_rows(), [0, 1])
        for j in (0, 1):
            np.testing.assert_allclose(ranges[j], [-0.2, 1.5], rtol=0, atol=1e-15)

    @pytest.mark.parametrize("g", [2.0 * np.log(2.0), -1.3])
    def test_every_gamma_fixed_gives_the_exact_floor(self, g):
        """A5 of #272: with γ fixed at g and x_d = x_s = ±1 the rows are
        κ±·θ0 ± β ≥ −0.2, κ± = exp(±g/2); their sum gives the exact floor
        −0.4/(κ₊ + κ₋) = −0.2/cosh(g/2)."""
        s = np.array([[1.0], [-1.0]])
        rows = _scaled_rows(3, s, s, np.full(2, 0.2))
        lo, hi = optimizer_module._feasible_ranges({4: g}, rows, [0])[0]
        np.testing.assert_allclose(lo, -0.2 / np.cosh(g / 2.0), rtol=1e-12)
        assert hi == np.inf

    @pytest.mark.parametrize("pins", [{1: -1.0}, {0: -1.0}])
    def test_infeasible_pins_give_unknown_lower_ends(self, pins):
        """Below the floor −0.2 no point is feasible: every lower end, and
        β's and γ's ranges, are unknown. Basis upper ends still come from
        monotonicity and the pins."""
        free = [j for j in range(5) if j not in pins]
        ranges = optimizer_module._feasible_ranges(pins, _hull_rows(), free)
        for j in free:
            assert ranges[j][0] == -np.inf
            if j >= 3:
                assert ranges[j][1] == np.inf


class TestScaledForcedPins:
    def test_theta0_pin_on_the_floor_forces_beta_and_gamma(self):
        config = OptimizerConfig(fixed_params={0: -0.2})
        pins = optimizer_module._parameter_pins(config, 3, _hull_rows())
        assert pins == {0: -0.2, 3: 0.0, 4: 0.0}
        assert all(isinstance(v, float) for v in pins.values())
        assert not np.signbit(pins[4])  # d/a with d = 0 is +0.0

    def test_forced_theta0_runs_a_second_pass(self):
        """θ1 pinned at −0.2 forces θ0 = −0.2 against the relaxed floor; only
        with θ0 pinned does γ get a range, so a second LP pass forces it."""
        config = OptimizerConfig(fixed_params={1: -0.2})
        pins = optimizer_module._parameter_pins(config, 3, _hull_rows())
        assert pins == {0: -0.2, 1: -0.2, 3: 0.0, 4: 0.0}

    def test_beta_forced_off_zero_with_gamma_fixed(self):
        """A5 of #272: γ fixed at 2·ln 2 and θ0 pinned on the exact floor
        −0.16 force β = 0.2·tanh(ln 2) = 0.12, the LP midpoint."""
        s = np.array([[1.0], [-1.0]])
        rows = _scaled_rows(3, s, s, np.full(2, 0.2))
        g = 2.0 * np.log(2.0)
        config = OptimizerConfig(fixed_params={0: -0.2 / np.cosh(g / 2.0), 4: g})
        pins = optimizer_module._parameter_pins(config, 3, rows)
        assert pins.keys() == {0, 3, 4}
        np.testing.assert_allclose(pins[3], 0.2 * np.tanh(g / 2.0), rtol=1e-9)

    def test_theta0_above_the_floor_forces_nothing(self):
        config = OptimizerConfig(fixed_params={0: -0.1})
        pins = optimizer_module._parameter_pins(config, 3, _hull_rows())
        assert pins == {0: -0.1}

    def test_no_lp_without_a_pin(self, monkeypatch):
        def fail(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("the LP ran without a pin")

        monkeypatch.setattr(optimizer_module, "linprog", fail)
        assert (
            optimizer_module._parameter_pins(OptimizerConfig(), 3, _hull_rows()) == {}
        )


@pytest.mark.parametrize("seed", range(12))
def test_relaxed_floor_is_below_the_true_floor(seed):
    """A6 of #272: on random designs the relaxed floor is at most the
    convex-programme floor, and at most θ0 at every sampled feasible point."""
    rng = np.random.default_rng(27200 + seed)
    n = 25
    X = rng.normal(size=(n, int(rng.integers(1, 3))))
    X_scale = rng.normal(size=(n, int(rng.integers(1, 3))))
    offset = 0.2 * np.exp(rng.normal(scale=0.5, size=n))
    rows = _scaled_rows(4, X, X_scale, offset)
    relaxed = optimizer_module._feasible_ranges({}, rows, [0])[0][0]
    assert relaxed <= _true_floor(X, X_scale, offset) + 1e-9
    for _ in range(200):
        beta = rng.normal(scale=0.3, size=X.shape[1])
        gamma = rng.normal(scale=1.0, size=X_scale.shape[1])
        f = np.exp(0.5 * (X_scale @ gamma))
        # The smallest feasible θ0 at (β, γ), whatever its sign.
        theta0 = float(np.max((-offset - X @ beta) / f))
        assert relaxed <= theta0 + 1e-12


# The #240 scaled exponential vertex: n = 1000, order 6, offset 0.2, two
# shift covariates and one scale covariate, all of both signs. Its MLE has
# θ̂0 = −0.2 and β̂ = γ̂ = 0.


def _forced_scaled_ref_path(name: str) -> pathlib.Path:
    path = REF_DIR / f"forced_scaled_coef_{name}.txt"
    if not path.exists():
        pytest.skip(f"{path.name} missing; run reference/generate_reference.R")
    return path


@functools.cache
def _load_forced_scaled_writer() -> Any:
    spec = importlib.util.spec_from_file_location(
        "write_forced_scaled_coef_data", REF_DIR / "write_forced_scaled_coef_data.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def _scaled_vertex(solver: str, pinned: bool) -> MLT:
    """The #240 scaled vertex, optionally with θ0 pinned at the floor; must
    not be mutated."""
    y, X, X_scale = _load_forced_scaled_writer().draw()
    model = MLT(
        order=6,
        support=(0.0, float(y.max()) * 1.01),
        base_distribution="exponential",
        scaling=X_scale,
        optimizer_config=OptimizerConfig(
            solver=solver,
            fixed_params={0: -0.2} if pinned else None,
            random_state=0,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return model.fit(y, X, offset=np.full(y.size, 0.2))


class TestScaledForcedCoefficient:
    def test_data_matches_the_writer(self):
        y = np.loadtxt(_forced_scaled_ref_path("y"))
        np.testing.assert_array_equal(y, _load_forced_scaled_writer().draw()[0])

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_floor_pin_forces_beta_and_gamma(self, solver):
        """A2 of #272. Before, γ was never forced and the scaled rows gave
        no range, so only the user's pin was fixed."""
        m = _scaled_vertex(solver, pinned=True)
        assert m.result_.verification["verdict"] == "verified"
        np.testing.assert_array_equal(m._fixed_idx_, [0, 7, 8, 9])
        assert np.all(m.theta_[7:] == 0.0)
        assert m.n_free_params_ == 6

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_matches_R(self, solver):
        """R's ``mlt(fixed=)`` with no covariates, offset 0.2 and
        Bs1(y) = −0.2, polished on its active set in R.

        The top coefficient θ6 is barely identified on this design: slsqp
        stops with θ6 1.4e-6 (relative) from R at a log-likelihood 4e-11
        lower, well inside the gate's stationarity tolerance, and returns
        the same point on the no-covariate fit. So slsqp's θ is compared at
        rtol 1e-5 (decided with RMKruse in #272); ℓ, df and AIC, and the
        other solvers' θ, at the usual 1e-6."""
        ll_r, df_r, aic_r = np.loadtxt(_forced_scaled_ref_path("loglik"))
        theta_r = np.loadtxt(_forced_scaled_ref_path("theta"))
        m = _scaled_vertex(solver, pinned=True)
        np.testing.assert_allclose(
            m.result_.log_likelihood, ll_r, rtol=1e-6, atol=1e-10
        )
        assert m.n_free_params_ == df_r == 6
        np.testing.assert_allclose(m.aic(), aic_r, rtol=1e-6, atol=1e-10)
        rtol = 1e-5 if solver == "slsqp" else 1e-6
        np.testing.assert_allclose(m.theta_[:7], theta_r, rtol=rtol, atol=1e-10)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_user_config_keeps_what_the_user_wrote(self, solver):
        config = _scaled_vertex(solver, pinned=True).optimizer_config
        assert config.fixed_params == {0: -0.2}

    def test_auglag_boxed_pins_carry_their_multipliers(self):
        """The boxed pins' force is their bound multiplier, reported on
        their equality rows: ∇NLL = Aᵀμ + Cᵀλ to auglag's KKT tolerance,
        with a non-zero λ on θ0's pin row."""
        m = _scaled_vertex("auglag", pinned=True)
        res = m.result_
        y, X, X_scale = _load_forced_scaled_writer().draw()
        out = negative_log_likelihood(
            m.theta_,
            m.basis,
            y,
            X,
            gradient=True,
            base_distribution="exponential",
            offset=np.full(y.size, 0.2),
            scaling=X_scale,
        )
        assert isinstance(out, tuple)
        grad = out[1]
        assert res.constraint_C_eq is not None and res.lambda_eq is not None
        pin_rows = [
            int(np.flatnonzero(res.constraint_C_eq[:, i])[0]) for i in (0, 7, 8, 9)
        ]
        assert abs(res.lambda_eq[pin_rows[0]]) > 1.0
        fitted = res.constraint_A_ineq.T @ res.mu_ineq
        fitted = fitted + res.constraint_C_eq.T @ res.lambda_eq
        scale = max(1.0, float(np.max(np.abs(grad))))
        np.testing.assert_allclose(grad, fitted, atol=1e-4 * scale)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_equals_the_written_out_fit(self, solver):
        """With θ0, β and γ all pinned every scaled support row is constant
        and dropped. Before #272 auglag then held γ only by a PHR equality
        row, along which the NLL falls exponentially, and raised "no usable
        candidate"; its increment solve now boxes the pinned coordinates."""
        y, X, X_scale = _load_forced_scaled_writer().draw()
        written = optimize(
            _scaled_vertex(solver, pinned=True).basis,
            y,
            X=X,
            scaling=X_scale,
            config=OptimizerConfig(
                solver=solver,
                random_state=0,
                fixed_params={0: -0.2, 7: 0.0, 8: 0.0, 9: 0.0},
            ),
            base_distribution="exponential",
            offset=np.full(y.size, 0.2),
        )
        assert written.verification["verdict"] == "verified"
        np.testing.assert_allclose(
            written.theta,
            _scaled_vertex(solver, pinned=True).theta_,
            rtol=1e-12,
            atol=0,
        )

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_exact_floor_pin_with_gamma_fixed_forces_beta(self, solver):
        """A5 of #272: γ fixed at 2·ln 2 makes the rows exactly linear, the
        floor is −0.2/cosh(ln 2) = −0.16, and a pin there forces β = 0.12;
        the refit verifies and equals the written-out fit."""
        rng = np.random.default_rng(2725)
        n = 80
        s = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)[:, None]
        y = rng.exponential(size=n) + 0.05
        g = 2.0 * np.log(2.0)
        floor = -0.2 / np.cosh(g / 2.0)
        basis = BernsteinBasis(order=3, support=(0.0, float(y.max() + 0.1)))
        forced, written = (
            optimize(
                basis,
                y,
                X=s,
                scaling=s,
                config=OptimizerConfig(
                    solver=solver, random_state=0, fixed_params=pins
                ),
                base_distribution="exponential",
                offset=np.full(n, 0.2),
            )
            for pins in ({0: floor, 5: g}, {0: floor, 4: 0.12, 5: g})
        )
        assert forced.verification["verdict"] == "verified"
        np.testing.assert_allclose(forced.theta[4], 0.12, rtol=1e-9)
        np.testing.assert_allclose(
            forced.log_likelihood, written.log_likelihood, rtol=1e-9, atol=1e-10
        )


@functools.cache
def _vertex_theta0_profile(solver: str) -> tuple[float, float, int]:
    """θ0's profile interval at the scaled vertex and its warning count."""
    model = _scaled_vertex(solver, pinned=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ci = model.confint(level=0.95, type="profile", parm=[0])
    return float(ci[0, 0]), float(ci[0, 1]), len(caught)


class TestScaledVertexProfile:
    """A1 of #272: θ0's profile at the #240 scaled vertex. Before #272 it
    was ``nan`` on both sides on every solver. The run over every
    coefficient is ``research/scaled-support-range/vertex_profile.py``."""

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_range_end_is_the_floor(self, solver):
        m = _scaled_vertex(solver, pinned=False)
        assert m._profile_bounds(0) == (-0.2, None)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_theta0_interval_is_finite_from_the_floor(self, solver):
        lo, hi, n_warnings = _vertex_theta0_profile(solver)
        assert lo == -0.2
        assert np.isfinite(hi) and hi > -0.2
        assert n_warnings == 0

    def test_upper_ends_agree_across_solvers(self):
        his = [_vertex_theta0_profile(s)[1] for s in SOLVERS]
        np.testing.assert_allclose(his[1:], his[0], rtol=0, atol=1e-6)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_upper_end_is_the_likelihood_ratio_root(self, solver):
        """The oracle's likelihood ratio at the upper end, refitted with θ0
        pinned there, is χ²₁ up to brentq's xtol 1e-6 on θ0, which moves it
        by about |∂LR/∂θ0|·1e-6 ≈ 2W·1e-6 = 2e-3."""
        import _likelihood_oracle as O

        m = _scaled_vertex(solver, pinned=False)
        hi = _vertex_theta0_profile(solver)[1]
        y, X, X_scale = _load_forced_scaled_writer().draw()
        offset = np.full(y.size, 0.2)
        refit = optimize(
            m.basis,
            y,
            X=X,
            scaling=X_scale,
            config=OptimizerConfig(solver=solver, random_state=0, fixed_params={0: hi}),
            base_distribution="exponential",
            offset=offset,
        )
        assert refit.verification["verdict"] == "verified"
        design = O.Design(
            "exponential",
            6,
            (0.0, float(y.max()) * 1.01),
            y,
            y,
            y,
            X=X,
            Xs=X_scale,
            offset=offset,
        )
        nll_hat = float(O.mean_nll(design, m.theta_))
        lr = 2.0 * design.W * (float(O.mean_nll(design, refit.theta)) - nll_hat)
        np.testing.assert_allclose(lr, chi2.ppf(0.95, df=1), rtol=0, atol=4e-3)


@functools.cache
def _scaled_profile_witness(solver: str, offset_rule: str) -> tuple[MLT, Any]:
    """A3/A4 witnesses of #272; must not be mutated.

    ``"slack"``: one shift and one scale covariate, offsetᵢ = 0.2·exp(x_s,i)
    and Y | x ~ Exp(rate exp(x_s)), i.e. h(y|x) = y·exp(x_s): θ0 = −0.2,
    γ = 2, β = 0, where every support row is active. The relaxation is
    slack there, since e^u > 1 + u off u = 0. ``"positive"``: the scale
    covariate alone and offset ≡ −0.2.
    """
    rng = np.random.default_rng(2723)
    n = 150
    x = rng.normal(size=(n, 1))
    xs = rng.normal(size=(n, 1))
    if offset_rule == "slack":
        y = rng.exponential(size=n) * np.exp(-xs[:, 0])
        offset, X = 0.2 * np.exp(xs[:, 0]), x
    else:
        y = rng.exponential(scale=np.exp(-0.3 * x[:, 0]))
        offset, X = np.full(n, -0.2), None
    model = MLT(
        order=4,
        support=(0.0, float(y.max()) * 1.01),
        base_distribution="exponential",
        scaling=xs,
        optimizer_config=OptimizerConfig(solver=solver, random_state=0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model.fit(y, X, offset=offset)
    return model, (X, xs, offset)


def _profile_endpoints_from_verified_refits(
    model: MLT, parm: tuple[int, ...] = (0, 1)
) -> np.ndarray:
    """Profile ``parm`` as ``confint()`` without ``parm`` does (an
    inner-fit failure is ``nan``), then refit at every finite endpoint:
    ``_profile_loglik_at`` raises unless the refit is verified."""
    idx = np.array(parm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci = model._confint_profile(level=0.95, idx=idx, strict=False)
        for row, col in zip(*np.nonzero(np.isfinite(ci)), strict=True):
            model._profile_loglik_at(int(idx[row]), float(ci[row, col]))
    return ci


class TestScaledProfileWitnesses:
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_slack_floor_endpoints_lie_in_the_true_range(self, solver):
        """A3: offsetᵢ = 0.2·exp(x_s,i) makes the relaxation slack. Every
        finite endpoint of a basis coefficient lies above the true floor
        (the convex programme) and comes from a verified refit; ``nan`` is
        allowed."""
        model, (X, xs, offset) = _scaled_profile_witness(solver, "slack")
        assert model.result_.verification["verdict"] == "verified"
        floor = _true_floor(X, xs, offset)
        lo_end, _ = model._profile_bounds(0)
        # The relaxed end −0.200155 lies below the true floor −0.2: slack.
        assert lo_end is not None and lo_end < floor - 1e-5
        ci = _profile_endpoints_from_verified_refits(model)
        assert np.all(ci[np.isfinite(ci)] >= floor - 1e-8)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_positive_floor_end_is_zero(self, solver):
        """A4: offset ≡ −0.2 puts the true floor at 0.2 (at γ = 0, since
        x_s has both signs); θ0's range end is the valid, slack 0."""
        model, _ = _scaled_profile_witness(solver, "positive")
        assert model.result_.verification["verdict"] == "verified"
        assert model._profile_bounds(0) == (0.0, None)
        ci = _profile_endpoints_from_verified_refits(model, (0,))
        assert np.all(ci[np.isfinite(ci)] >= 0.2 - 1e-8)
