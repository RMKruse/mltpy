"""Constraint rows that touch only fixed coefficients (issue #232, ADR 0010).

Let ``F`` be the fixed coefficients (``lower``, ``upper``, ``fixed_params``)
with values ``c_F``. A constraint row whose non-zeros all fall on ``F`` takes
one value on the whole set ``{θ : θ_F = c_F}``, so it holds there everywhere
or nowhere. ``optimize()`` validates such a *constant row* and raises
``ValueError`` before solver setup if it is violated; otherwise it drops the
row, an exact presolve that leaves the feasible set unchanged (ADR 0010,
Decision 7). R's ``.mlt_setup`` drops the same rows, without validating them.

The case that motivated it: two equal adjacent fixed coefficients make the
monotonicity row between them ``0 ≥ 0``, linearly dependent on their two pin
rows. Kept, it made the gate's active Jacobian rank-deficient, so such fits
were always ``inconclusive``. The gate now judges the reduced row set.

R ``mlt`` 1.8.4 with ``fixed =`` is the reference
(``reference/generate_reference.R``, block "Constant constraint rows"). R's
auglag stops up to 1e-5 (relative) short of the optimum along flat free
directions, and leaves the tied free coefficient a few 1e-9 on the wrong side
of its fixed neighbour, so log-likelihoods are compared at the CLAUDE.md
tolerance and θ only to the width of R's stopping error.
"""

from __future__ import annotations

import functools
import pathlib
import warnings
from typing import Any

import numpy as np
import pytest

import mltpy.optimizer as optimizer_module
from mltpy import MLT, ConvergenceWarning, OptimizerConfig, negative_log_likelihood

REF_DIR = pathlib.Path(__file__).parent.parent / "reference"
SOLVERS = ("auglag", "slsqp", "trust-constr")

# design → OptimizerConfig pins; R fixes the same two Bs<j+1>(y) coefficients.
TIED: dict[str, dict[str, Any]] = {
    "tie23": {"fixed_params": {2: 2.3, 3: 2.3}},
    "tie34": {"fixed_params": {3: 1.5, 4: 1.5}},
    "tie01": {"lower": -1.0, "fixed_params": {1: -1.0}},
}

# θ̂ at c430653, before the presolve: the same points, reported inconclusive.
THETA_BEFORE: dict[tuple[str, str], list[float]] = {
    ("tie23", "auglag"): [-1.5604875891273697, 2.3, 2.3, 2.3, 2.886143716301368],
    ("tie23", "slsqp"): [-1.5604875651733905, 2.3, 2.3, 2.3, 2.8861436620697654],
    ("tie23", "trust-constr"): [-1.5604875889492578, 2.3, 2.3, 2.3, 2.886143716191772],
    ("tie34", "auglag"): [
        -1.4119786086588648,
        1.3630884633098896,
        1.3630884633098896,
        1.5,
        1.5,
    ],
    ("tie34", "slsqp"): [
        -1.4119786061682005,
        1.3630884654200672,
        1.3630884654200672,
        1.5,
        1.5,
    ],
    ("tie34", "trust-constr"): [
        -1.4119786086594166,
        1.3630884633110105,
        1.3630884633103075,
        1.5,
        1.5,
    ],
    ("tie01", "auglag"): [
        -1.0,
        -1.0,
        3.4655906430668484,
        3.465590643066849,
        3.7092244827960994,
    ],
    ("tie01", "slsqp"): [
        -1.0,
        -1.0,
        3.4655907814505302,
        3.46559078145053,
        3.7092245688587884,
    ],
    ("tie01", "trust-constr"): [
        -1.0,
        -1.0,
        3.4655906430880696,
        3.4655906430880696,
        3.7092244829977115,
    ],
}


def _ref_path(name: str) -> pathlib.Path:
    path = REF_DIR / f"{name}.txt"
    if not path.exists():
        pytest.skip(f"{path.name} missing; run reference/generate_reference.R")
    return path


@functools.cache
def _data() -> tuple[np.ndarray, tuple[float, float]]:
    """The issue's witness: 120 lognormal draws, seed 8917 (as R reads it)."""
    y = np.loadtxt(_ref_path("fixed_coef_y"), dtype=np.float64)
    support = np.loadtxt(_ref_path("fixed_coef_support"), dtype=np.float64)
    return y, (float(support[0]), float(support[1]))


def _ref(design: str) -> tuple[np.ndarray, float, int]:
    theta = np.loadtxt(_ref_path(f"constant_rows_{design}_theta"))
    ll, df = np.loadtxt(_ref_path(f"constant_rows_{design}_loglik"))
    return theta, float(ll), int(df)


def _fit_quietly(model: MLT, *args: Any, **kwargs: Any) -> MLT:
    """Fit, failing on a ConvergenceWarning: these fits must verify."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(*args, **kwargs)


@functools.cache
def _tied(design: str, solver: str) -> MLT:
    """The fitted tied design; shared by tests, which must not mutate it."""
    y, support = _data()
    model = MLT(
        order=4,
        support=support,
        optimizer_config=OptimizerConfig(solver=solver, **TIED[design]),
    )
    return _fit_quietly(model, y)


def _assert_no_fixed_only_row(A: np.ndarray | None, fixed: list[int]) -> None:
    if A is None:
        return
    free = np.setdiff1d(np.arange(A.shape[1]), fixed)
    assert np.all(np.any(A[:, free] != 0.0, axis=1))


# ---------------------------------------------------------------------------
# Equal adjacent fixed coefficients
# ---------------------------------------------------------------------------


class TestEqualAdjacentFixedCoefficients:
    @pytest.mark.parametrize("design", list(TIED))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_fit_is_verified(self, design: str, solver: str) -> None:
        m = _tied(design, solver)
        assert m.result_.converged
        assert m.result_.verification["verdict"] == "verified"

    @pytest.mark.parametrize("design", list(TIED))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_theta_is_unchanged(self, design: str, solver: str) -> None:
        """The presolve changes the verdict, not the point: θ̂ equals the
        c430653 fit to the gate's tolerance, and the pins hold exactly."""
        m = _tied(design, solver)
        before = np.array(THETA_BEFORE[(design, solver)])
        np.testing.assert_allclose(m.theta_, before, rtol=1e-6, atol=1e-8)
        pinned = before == np.round(before, 1)
        np.testing.assert_array_equal(m.theta_[pinned], before[pinned])

    @pytest.mark.parametrize("design", list(TIED))
    def test_stored_rows_are_the_reduced_set(self, design: str) -> None:
        """auglag stores the rows it solved with: the constant row is gone
        from ``_A_ineq_`` and from the multipliers aligned with it."""
        m = _tied(design, "auglag")
        assert m._A_ineq_ is not None
        assert m._A_ineq_.shape == (3, 5)
        assert m.result_.mu_ineq is not None
        assert m.result_.mu_ineq.shape == (3,)
        _assert_no_fixed_only_row(m._A_ineq_, list(m._fixed_idx_))

    @pytest.mark.parametrize("design", list(TIED))
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_matches_R(self, design: str, solver: str) -> None:
        """R ``mlt(fixed=)``: the log-likelihood and df agree at the CLAUDE.md
        tolerance, and mltpy's likelihood at R's θ̂ is R's ``logLik``. θ
        agrees to R's stopping error. R's θ̂ is not a bound on mltpy's fit:
        it leaves the tied free coefficient 2e-9 to 5e-9 beyond its fixed
        neighbour, an infeasible point up to 6e-8 nats above the optimum."""
        y, _ = _data()
        m = _tied(design, solver)
        theta_r, ll_r, df_r = _ref(design)
        np.testing.assert_allclose(
            m.result_.log_likelihood, ll_r, rtol=1e-6, atol=1e-10
        )
        np.testing.assert_allclose(
            -negative_log_likelihood(theta_r, m.basis, y), ll_r, rtol=1e-6, atol=1e-10
        )
        assert m.n_free_params_ == df_r == 3
        np.testing.assert_allclose(m.theta_, theta_r, rtol=2e-5, atol=1e-8)


class TestProfileRefitAtFixedNeighbour:
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_refit_at_the_fixed_neighbour_is_verified(self, solver: str) -> None:
        """The issue's profile witness: on an ``upper=1.5`` fit, the refit
        with θ[3] pinned to 1.5 is the tie34 problem and verifies."""
        y, support = _data()
        m = _fit_quietly(
            MLT(
                order=4,
                support=support,
                optimizer_config=OptimizerConfig(solver=solver, upper=1.5),
            ),
            y,
        )
        ll = m._profile_loglik_at(3, 1.5)
        np.testing.assert_allclose(
            ll, _tied("tie34", solver).result_.log_likelihood, rtol=1e-9
        )


# ---------------------------------------------------------------------------
# Constant support rows
# ---------------------------------------------------------------------------


def _exponential(solver: str = "auglag", **config: Any) -> MLT:
    y = np.random.default_rng(0).exponential(size=40)
    model = MLT(
        order=3,
        support=(0.0, float(y.max() + 0.1)),
        base_distribution="exponential",
        optimizer_config=OptimizerConfig(solver=solver, **config),
    )
    model._witness_y = y  # type: ignore[attr-defined]
    return model


@pytest.fixture
def no_solver_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if a fit reaches either solver path."""

    def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the solver path was reached")

    monkeypatch.setattr(optimizer_module, "_optimize_auglag", unreachable)
    monkeypatch.setattr(optimizer_module, "_optimize_scipy", unreachable)


class TestViolatedConstantRow:
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_support_row_on_fixed_theta0_raises_before_solver_setup(
        self, solver: str, no_solver_setup: None
    ) -> None:
        model = _exponential(solver, lower=-0.5)
        with pytest.raises(ValueError, match="exponential support row 0") as info:
            model.fit(model._witness_y)  # type: ignore[attr-defined]
        message = str(info.value)
        assert "lower, upper and fixed_params" in message
        assert "1.0*theta[0] >= 0.0" in message
        assert "expected at least 0.0, got -0.5" in message

    def test_support_row_with_offset_raises(self, no_solver_setup: None) -> None:
        """Without covariates the rows collapse to θ0 ≥ max(−offset)."""
        model = _exponential(lower=0.1)
        y = model._witness_y  # type: ignore[attr-defined]
        offset = np.full(y.size, -0.25)
        with pytest.raises(ValueError, match="expected at least 0.25, got 0.1"):
            model.fit(y, offset=offset)

    def test_support_row_of_a_zero_covariate_row_raises(
        self, no_solver_setup: None
    ) -> None:
        """With covariates only rows with ``x_i = 0`` touch θ0 alone."""
        model = _exponential(lower=-0.5)
        y = model._witness_y  # type: ignore[attr-defined]
        X = np.random.default_rng(1).normal(size=(y.size, 1))
        X[7] = 0.0
        with pytest.raises(ValueError, match="exponential support row 7 "):
            model.fit(y, X=X)

    def test_nonlinear_support_row_raises(self, no_solver_setup: None) -> None:
        """Scaled with a shift block: ``θ0·exp(0.5·x_s·γ) + x_d·β + offset``
        is constant where ``x_d = x_s = 0`` and θ0 is fixed."""
        y = np.random.default_rng(2).exponential(size=50)
        rng = np.random.default_rng(3)
        x_d, x_s = rng.normal(size=(50, 1)), rng.normal(size=(50, 1))
        x_d[4], x_s[4] = 0.0, 0.0
        model = MLT(
            order=3,
            support=(0.0, float(y.max() + 0.1)),
            base_distribution="exponential",
            scaling=x_s,
            optimizer_config=OptimizerConfig(lower=-0.5),
        )
        with pytest.raises(ValueError, match="exponential support row 4 "):
            model.fit(y, X=x_d)

    def test_monotonicity_message_is_unchanged(self, no_solver_setup: None) -> None:
        y, support = _data()
        model = MLT(
            order=4,
            support=support,
            optimizer_config=OptimizerConfig(fixed_params={2: 2.5, 3: 2.3}),
        )
        with pytest.raises(ValueError, match="must preserve monotonicity"):
            model.fit(y)


class TestSatisfiedConstantSupportRow:
    @pytest.mark.parametrize("lower", [0.0, 0.2])
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_fixed_theta0_on_or_above_the_floor_verifies(
        self, solver: str, lower: float
    ) -> None:
        """At ``lower=0`` the support row ``θ0 ≥ 0`` is active and dependent
        on the pin row: the fit was ``inconclusive`` before the presolve."""
        model = _exponential(solver, lower=lower)
        m = _fit_quietly(model, model._witness_y)  # type: ignore[attr-defined]
        assert m.result_.verification["verdict"] == "verified"
        assert m.theta_[0] == lower or abs(m.theta_[0] - lower) < 1e-20
        if solver == "auglag":
            assert m._A_ineq_ is not None and m._A_ineq_.shape == (3, 4)
            _assert_no_fixed_only_row(m._A_ineq_, [0])


# ---------------------------------------------------------------------------
# Scaled exponential paths
# ---------------------------------------------------------------------------


@functools.cache
def _scaled_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    x_s = rng.normal(size=(80, 1))
    x_d = rng.normal(size=(80, 1))
    y = rng.exponential(size=80) * np.exp(0.4 * x_s[:, 0])
    x_s[11], x_d[11] = 0.0, 0.0  # a baseline observation
    return y, x_d, x_s


def _scaled(solver: str, shift: bool, **config: Any) -> MLT:
    y, x_d, x_s = _scaled_data()
    model = MLT(
        order=3,
        support=(0.0, float(y.max() + 0.1)),
        base_distribution="exponential",
        scaling=x_s,
        optimizer_config=OptimizerConfig(solver=solver, random_state=0, **config),
    )
    return _fit_quietly(model, y, X=x_d if shift else None)


class TestScaledPaths:
    @pytest.mark.parametrize("solver", SOLVERS)
    def test_scale_only_fixed_theta0_on_the_floor(self, solver: str) -> None:
        """Scale-only: the collapsed row ``θ0 ≥ 0`` is constant and active
        under ``lower=0``; auglag keeps its increment-coordinate bound."""
        m = _scaled(solver, shift=False, lower=0.0)
        assert m.result_.verification["verdict"] == "verified"
        if solver == "auglag":
            assert m._A_ineq_ is not None and m._A_ineq_.shape == (3, 5)
            assert m.result_.mu_ineq is not None
            assert m.result_.mu_ineq.shape == (3,)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_scale_only_equal_adjacent_fixed_coefficients(self, solver: str) -> None:
        """auglag's increment coordinates map bound multipliers onto the
        monotonicity rows that remain."""
        free = _scaled("auglag", shift=False)
        c = float(free.theta_[2])
        m = _scaled(solver, shift=False, fixed_params={1: c, 2: c})
        assert m.result_.verification["verdict"] == "verified"
        if solver == "auglag":
            assert m._A_ineq_ is not None
            # Monotonicity rows 0 and 2, then the collapsed support row.
            np.testing.assert_array_equal(
                m._A_ineq_,
                np.array(
                    [
                        [-1.0, 1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0, 1.0, 0.0],
                        [1.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ),
            )
            assert m.result_.mu_ineq is not None
            assert np.all(m.result_.mu_ineq >= 0.0)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_shift_and_scale_drops_the_constant_nonlinear_row(
        self, solver: str
    ) -> None:
        """With θ0 fixed, the baseline observation's support row
        ``θ0 + offset`` is constant; the other 79 rows stay."""
        m = _scaled(solver, shift=True, lower=0.05)
        assert m.result_.verification["verdict"] == "verified"
        if solver == "auglag":
            # 3 monotonicity rows, then the 79 linearised support rows.
            assert m._A_ineq_ is not None and m._A_ineq_.shape == (82, 6)
            assert m.result_.mu_ineq is not None
            assert m.result_.mu_ineq.shape == (82,)
