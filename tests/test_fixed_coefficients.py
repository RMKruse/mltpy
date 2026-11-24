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
* ``n_free_params_``, ``aic()`` and ``bic()`` count only free coefficients.

R ``mlt`` 1.8.4 with ``fixed =`` is the reference
(``reference/generate_reference.R``, block "Fixed coefficients"): its
``vcov`` covers the free coefficients only, ``confint`` is ``NA NA`` on the
fixed row and ``logLik``'s df excludes it. R's auglag stops the tied
coefficients of these designs about 3e-6 (relative) short of the optimum
mltpy's solvers reach, so covariance parity is checked with mltpy's Hessian
at R's θ̂; the fitted models are checked against the formula and against
R's log-likelihood, df and AIC.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import importlib.util
import pathlib
import warnings
from typing import Any

import numpy as np
import pytest
from scipy.stats import norm

import mltpy.model as model_module
from mltpy import MLT, OptimizerConfig, anova, hessian, negative_log_likelihood
from mltpy.tram import BoxCox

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
    """Fits without fixed coefficients keep the earlier covariance exactly."""

    def test_active_mode_is_bare_inverse(self, tied):
        np.testing.assert_array_equal(tied.vcov(), np.linalg.inv(tied.hessian_))

    def test_auglag_mode_is_full_bordered_inverse(self, tied):
        W = float(tied.n_obs_)
        active = tied.result_.mu_ineq / W > tied._ACTIVE_CONSTRAINT_TOL
        assert np.any(active)
        A = tied._A_ineq_[active, :]
        n, k = N_COEF, A.shape[0]
        K = np.zeros((n + k, n + k))
        K[:n, :n] = tied.hessian_
        K[:n, n:] = A.T
        K[n:, :n] = A
        np.testing.assert_array_equal(
            tied.vcov(regularize="auglag"), np.linalg.inv(K)[:n, :n]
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
