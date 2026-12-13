"""Tests for mltpy.optimizer — convergence, feasibility, result structure."""

from __future__ import annotations

import re
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scipy.optimize

from mltpy._auglag import AugLagOptions
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.constraints import MonotonicityConstraint
from mltpy.likelihood import (
    InfeasibleParameterError,
    _CensoredDesign,
    _get_dist,
    negative_log_likelihood,
)
from mltpy.optimizer import (
    OptimizationResult,
    OptimizerConfig,
    _initial_theta,
    _make_objective,
    _optimize,
    _perturb_and_project,
    _project_to_feasible,
    _restart_loop,
    optimize,
)
from mltpy.variables import CensoredData, CensoringType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_basis(order: int = 3, support: tuple = (0.0, 1.0)) -> BernsteinBasis:
    return BernsteinBasis(order=order, support=support)


def simple_data(n: int = 60, seed: int = 0) -> np.ndarray:
    """Uniform observations on (0.05, 0.95) — easy test case."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.05, 0.95, n)


# ---------------------------------------------------------------------------
# OptimizerConfig defaults
# ---------------------------------------------------------------------------


class TestOptimizerConfig:
    def test_defaults(self):
        cfg = OptimizerConfig()
        # auglag is the default (PHR augmented Lagrangian) — matches R `mlt`
        # which uses `alabama::auglag`.  SLSQP / trust-constr remain opt-in.
        assert cfg.solver == "auglag"
        assert cfg.max_iter == 1000
        assert cfg.tol == 1e-12
        assert cfg.max_restarts == 3
        assert cfg.use_gradient is True
        assert cfg.verbose is False

    def test_polish_defaults_true(self):
        assert OptimizerConfig().polish is True

    def test_polish_can_be_disabled(self):
        assert OptimizerConfig(polish=False).polish is False

    def test_custom(self):
        cfg = OptimizerConfig(solver="trust-constr", max_iter=500, verbose=True)
        assert cfg.solver == "trust-constr"
        assert cfg.max_iter == 500
        assert cfg.verbose is True


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
class TestOptimizeInputValidation:
    @pytest.mark.parametrize("bad_weight", [0.0, -1.0, np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("path", ["shift", "censored", "interaction"])
    def test_invalid_weights(self, solver, bad_weight, path, monkeypatch):
        def unexpected_dispatch(*args, **kwargs):
            pytest.fail("invalid weights reached a solver")

        monkeypatch.setattr("mltpy.optimizer._optimize_auglag", unexpected_dispatch)
        monkeypatch.setattr("mltpy.optimizer._optimize_scipy", unexpected_dispatch)
        monkeypatch.setattr(
            "mltpy.optimizer._optimize_interaction", unexpected_dispatch
        )
        basis = make_basis()
        y = simple_data()
        X = None
        if path == "censored":
            y = CensoredData.from_exact(y)
        elif path == "interaction":
            basis = InteractionBasis(basis, make_basis(order=1))
            X = simple_data()[:, None]
        weights = np.ones(60)
        if bad_weight == 0.0:
            weights[:] = 0.0
        else:
            weights[0] = bad_weight
        with pytest.raises(ValueError, match="weights.*got"):
            optimize(
                basis,
                y,
                X,
                weights=weights,
                config=OptimizerConfig(solver=solver),
            )

    @pytest.mark.parametrize(
        "kwargs, parameter",
        [
            ({"lower": 2.0, "upper": -2.0}, "lower"),
            ({"lower": 0.0, "fixed_params": {0: 1.0}}, "fixed_params"),
            ({"upper": 0.0, "fixed_params": {3: -1.0}}, "fixed_params"),
            ({"lower": 0.0, "fixed_params": {2: -1.0}}, "fixed_params"),
            ({"upper": 0.0, "fixed_params": {1: 1.0}}, "fixed_params"),
            ({"fixed_params": {1: 1.0, 2: -1.0}}, "fixed_params"),
            ({"fixed_params": {-1: 0.0}}, "fixed_params"),
            ({"fixed_params": {4: 0.0}}, "fixed_params"),
            ({"fixed_params": {1: np.nan}}, "fixed_params"),
            ({"fixed_params": {1: np.inf}}, "fixed_params"),
            ({"lower": np.nan}, "lower"),
            ({"upper": np.inf}, "upper"),
        ],
    )
    def test_conflicting_pins(self, solver, kwargs, parameter, monkeypatch):
        def unexpected_dispatch(*args, **kwargs):
            pytest.fail("conflicting pins reached a solver")

        monkeypatch.setattr("mltpy.optimizer._optimize_auglag", unexpected_dispatch)
        monkeypatch.setattr("mltpy.optimizer._optimize_scipy", unexpected_dispatch)
        with pytest.raises(ValueError, match=parameter + ".*got"):
            optimize(
                make_basis(),
                simple_data(),
                config=OptimizerConfig(solver=solver, **kwargs),
            )

    def test_compatible_boundary_pins(self, solver):
        y = simple_data()
        config = OptimizerConfig(solver=solver, lower=-1.0, upper=1.0, random_state=0)
        expected = optimize(make_basis(), y, config=config)
        config.fixed_params = {0: -1.0, 3: 1.0}
        result = optimize(make_basis(), y, config=config)
        np.testing.assert_allclose(result.theta, expected.theta, atol=1e-6)
        np.testing.assert_allclose(result.log_likelihood, expected.log_likelihood)

    def test_fixed_shift_and_scale_are_not_monotone_coefficients(self, solver):
        y = simple_data()
        X = simple_data(seed=1)[:, None]
        result = optimize(
            make_basis(),
            y,
            X,
            scaling=X,
            weights=np.r_[0.0, np.ones(59)],
            config=OptimizerConfig(
                solver=solver,
                fixed_params={4: 1.0, 5: -1.0},
                random_state=0,
            ),
        )
        np.testing.assert_allclose(result.theta[4:], [1.0, -1.0], atol=1e-7)
        assert np.isfinite(result.log_likelihood)


# ---------------------------------------------------------------------------
# Private warm start (issue #207): profile refits start from the MLE
# ---------------------------------------------------------------------------

REF_DIR = Path(__file__).parent.parent / "reference"

# #246: pinned designs whose pins make the linear start non-monotone, with
# auglag's log-likelihood from that unprojected start at 280d6ac.
PINNED_DESIGNS: dict[str, float] = {
    "normal20": -24.82854818641632,
    "lognormal": -182.9472626809833,
    "lognormal_tie": -182.98408842690756,
}


def _pinned_design(
    design: str,
) -> tuple[BernsteinBasis, np.ndarray, dict[int, float]]:
    if design == "normal20":
        y = np.random.default_rng(0).normal(size=20)
        support = (float(y.min() - 0.1), float(y.max() + 0.1))
        return make_basis(4, support), y, {2: -0.51}
    # The lognormal data of the fixed-coefficient R fixtures (#231).
    paths = [REF_DIR / f"fixed_coef_{stem}.txt" for stem in ("y", "support")]
    if not all(path.exists() for path in paths):
        pytest.skip("fixed_coef_*.txt missing; run reference/generate_reference.R")
    y = np.loadtxt(paths[0], dtype=np.float64)
    lo, hi = np.loadtxt(paths[1], dtype=np.float64)
    pins = {2: 2.2965} if design == "lognormal" else {2: 2.3, 3: 2.3}
    return make_basis(4, (float(lo), float(hi))), y, pins


class TestThetaStart:
    @pytest.mark.parametrize(
        "start",
        [np.zeros(3), np.zeros(5), np.array([0.0, 0.1, np.nan, 0.3])],
        ids=["short", "long", "nan"],
    )
    def test_invalid_start_raises(self, start):
        with pytest.raises(ValueError, match="theta_start must hold 4 finite"):
            _optimize(make_basis(), simple_data(), theta_start=start)

    def test_interaction_start_not_supported(self):
        basis = InteractionBasis(make_basis(1), BernsteinBasis(1, (0.0, 1.0)))
        X = np.random.default_rng(0).uniform(size=(20, 1))
        with pytest.raises(NotImplementedError, match="theta_start"):
            _optimize(basis, simple_data(20), X=X, theta_start=np.zeros(4))

    @pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
    def test_start_is_attempt_zero_with_pins_applied(self, solver, monkeypatch):
        """Attempt 0 runs from the given start, with pinned entries set to
        their pins, and the certificate is unchanged by where it started."""
        import mltpy.optimizer as opt

        y = simple_data()
        basis = make_basis()
        config = OptimizerConfig(solver=solver, random_state=0, fixed_params={1: 0.2})
        cold = _optimize(basis, y, config=config)
        starts = []
        real_restart_loop = opt._restart_loop

        def spy(theta_init, *args, **kwargs):
            starts.append(theta_init.copy())
            return real_restart_loop(theta_init, *args, **kwargs)

        monkeypatch.setattr(opt, "_restart_loop", spy)
        warm_start = cold.theta.copy()
        warm_start[1] = -5.0  # overwritten by the pin
        warm = _optimize(basis, y, config=config, theta_start=warm_start)
        expected = cold.theta.copy()
        expected[1] = 0.2  # exact; the cold auglag fit holds it to ~1e-10
        np.testing.assert_array_equal(starts[0], expected)
        assert warm.converged
        assert warm.theta[1] == pytest.approx(0.2, abs=1e-8)
        np.testing.assert_allclose(warm.theta, cold.theta, atol=1e-6)

    @pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
    def test_infeasible_pinned_start_is_projected(self, solver, monkeypatch):
        """#242: a start that breaks monotonicity once pinned is replaced by
        the pin-aware projection exploration starts use: pins exact, θ_b
        sorted and clipped to the pin envelope."""
        import mltpy.optimizer as opt

        y = simple_data()
        basis = make_basis()
        cold = _optimize(
            basis, y, config=OptimizerConfig(solver=solver, random_state=0)
        )
        pin = float(cold.theta[1]) - 1.0  # below θ_0: breaks D θ_b ≥ 0
        config = OptimizerConfig(solver=solver, random_state=0, fixed_params={2: pin})
        starts = []
        real_restart_loop = opt._restart_loop

        def spy(theta_init, *args, **kwargs):
            starts.append(theta_init.copy())
            return real_restart_loop(theta_init, *args, **kwargs)

        monkeypatch.setattr(opt, "_restart_loop", spy)
        _optimize(basis, y, config=config, theta_start=cold.theta.copy())
        lower = np.array([-np.inf, -np.inf, pin, pin])
        upper = np.array([pin, pin, pin, np.inf])
        pinned = cold.theta.copy()
        pinned[2] = pin
        expected = np.clip(np.sort(pinned), lower, upper)
        np.testing.assert_array_equal(starts[0], expected)
        assert starts[0][2] == pin
        assert np.all(np.diff(starts[0]) >= 0.0)

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    def test_pinned_retry_starts_are_feasible(self, solver, monkeypatch):
        """#242: SciPy failure retries re-apply the pins after projecting onto
        the monotone cone; a retry start that the pins make infeasible is
        projected again, so every retry starts feasible."""
        import mltpy.optimizer as opt

        retry_starts = []
        real_restart_loop = opt._restart_loop

        def spy(theta_init, config, perturb_fn, *args, **kwargs):
            def recording(t):
                out = perturb_fn(t)
                retry_starts.append(out.copy())
                return out

            return real_restart_loop(theta_init, config, recording, *args, **kwargs)

        monkeypatch.setattr(opt, "_restart_loop", spy)

        # Every attempt ranks unusable, so all failure retries run.
        def unusable(nll, evidence):
            return (2, np.inf)

        monkeypatch.setattr(opt, "_candidate_rank", unusable)
        monkeypatch.setattr("mltpy._attempt._candidate_rank", unusable)
        config = OptimizerConfig(solver=solver, random_state=0, fixed_params={1: 5.0})
        with pytest.raises(RuntimeError, match="no finite, feasible candidate"):
            _optimize(make_basis(), simple_data(), config=config)
        assert len(retry_starts) == config.max_restarts
        for start in retry_starts:
            assert start[1] == 5.0
            assert np.all(np.diff(start) >= 0.0)

    def test_laplace_refit_at_infeasible_pin_keeps_exact_hessian(self, monkeypatch):
        """#242: trust-constr drops its exact Hessian for SciPy's BFGS when the
        start's likelihood is undefined; on Laplace's piecewise-linear
        likelihood BFGS then warns ``delta_grad == 0.0``. Projected starts
        are feasible, so refits keep the exact Hessian and never warn."""
        from mltpy import MLT
        from mltpy.model import _ProfileInnerFailure

        y = np.random.default_rng(3).uniform(0.05, 0.95, size=30)
        model = MLT(
            order=4,
            support=(0.0, 1.0),
            base_distribution="laplace",
            optimizer_config=OptimizerConfig(solver="trust-constr", random_state=0),
        ).fit(y)
        hessians = []
        real_minimize = scipy.optimize.minimize

        def spy(*args, **kwargs):
            if kwargs.get("method") == "trust-constr":
                hessians.append(kwargs.get("hess"))
            return real_minimize(*args, **kwargs)

        monkeypatch.setattr("mltpy._attempt.minimize", spy)
        theta = model.theta_
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="delta_grad == 0.0")
            for j, v in ((2, theta[2] + 10.8), (3, theta[3] - 10.8)):
                try:
                    model._profile_loglik_at(j, float(v))
                except _ProfileInnerFailure:
                    pass  # unverified refits are fine; the warning is not
        assert hessians
        assert all(h is not None for h in hessians)

    @pytest.mark.parametrize("design", list(PINNED_DESIGNS))
    @pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
    def test_infeasible_pinned_default_start_is_projected(
        self, design, solver, monkeypatch
    ):
        """#246: pins that break the linear start's monotonicity send it
        through the projection a given ``theta_start`` gets (#242), so
        attempt 0 starts where an explicit ``theta_start`` would."""
        import mltpy.optimizer as opt

        basis, y, pins = _pinned_design(design)
        config = OptimizerConfig(solver=solver, fixed_params=pins)
        starts = []
        real_restart_loop = opt._restart_loop

        def spy(theta_init, *args, **kwargs):
            starts.append(theta_init.copy())
            return real_restart_loop(theta_init, *args, **kwargs)

        monkeypatch.setattr(opt, "_restart_loop", spy)
        _optimize(basis, y, config=config)
        linear = _initial_theta(basis.order + 1, None)
        pinned = linear.copy()
        pinned[list(pins)] = list(pins.values())
        assert np.any(np.diff(pinned) < 0.0)  # the design's premise
        _optimize(basis, y, config=config, theta_start=linear)
        np.testing.assert_array_equal(starts[0], starts[1])
        for index, value in pins.items():
            assert starts[0][index] == value
        assert np.all(np.diff(starts[0]) >= 0.0)

    @pytest.mark.parametrize("design", list(PINNED_DESIGNS))
    def test_pinned_trust_constr_keeps_exact_hessian(self, design, monkeypatch):
        """#246: every trust-constr attempt of a pinned fit runs on the exact
        Hessian, and SciPy's BFGS never warns ``delta_grad == 0.0``."""

        basis, y, pins = _pinned_design(design)
        hessians = []
        real_minimize = scipy.optimize.minimize

        def spy(*args, **kwargs):
            if kwargs.get("method") == "trust-constr":
                hessians.append(kwargs.get("hess"))
            return real_minimize(*args, **kwargs)

        monkeypatch.setattr("mltpy._attempt.minimize", spy)
        config = OptimizerConfig(solver="trust-constr", fixed_params=pins)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="delta_grad == 0.0")
            result = _optimize(basis, y, config=config)
        assert result.converged
        assert hessians
        assert all(h is not None for h in hessians)

    @pytest.mark.parametrize("design", list(PINNED_DESIGNS))
    @pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
    def test_pinned_fit_keeps_its_log_likelihood(self, design, solver):
        """#246: the projected start moves no pinned fit off its optimum.
        Reference: auglag's log-likelihood from the unprojected start at
        ``280d6ac``."""
        basis, y, pins = _pinned_design(design)
        config = OptimizerConfig(solver=solver, fixed_params=pins)
        result = _optimize(basis, y, config=config)
        assert result.converged
        for index, value in pins.items():
            assert result.theta[index] == value
        np.testing.assert_allclose(
            result.log_likelihood,
            PINNED_DESIGNS[design],
            rtol=1e-6,
            atol=1e-10,
        )

    def test_public_optimize_equals_private_without_start(self):
        y = simple_data()
        config = OptimizerConfig(random_state=0)
        public = optimize(make_basis(), y, config=config)
        private = _optimize(make_basis(), y, config=config)
        np.testing.assert_array_equal(public.theta, private.theta)


# ---------------------------------------------------------------------------
# OptimizationResult structure
# ---------------------------------------------------------------------------


class TestOptimizationResultFields:
    def test_all_fields_present(self):
        basis = make_basis()
        y = simple_data()
        result = optimize(basis, y)
        assert hasattr(result, "theta")
        assert hasattr(result, "log_likelihood")
        assert hasattr(result, "converged")
        assert hasattr(result, "n_iter")
        assert hasattr(result, "n_restarts")
        assert hasattr(result, "solver_message")

    def test_theta_shape(self):
        order = 4
        basis = make_basis(order=order)
        y = simple_data()
        result = optimize(basis, y)
        assert result.theta.shape == (order + 1,)

    def test_log_likelihood_is_float(self):
        basis = make_basis()
        result = optimize(basis, simple_data())
        assert isinstance(result.log_likelihood, float)
        assert np.isfinite(result.log_likelihood)

    def test_converged_is_bool(self):
        result = optimize(make_basis(), simple_data())
        assert isinstance(result.converged, bool)

    def test_solver_message_is_str(self):
        result = optimize(make_basis(), simple_data())
        assert isinstance(result.solver_message, str)

    def test_auglag_multiplier_fields_present(self):
        result = optimize(make_basis(), simple_data())
        assert hasattr(result, "rho_final")
        assert hasattr(result, "mu_ineq")
        assert hasattr(result, "lambda_eq")

    def test_auglag_multiplier_types(self):
        result = optimize(make_basis(), simple_data())
        assert isinstance(result.rho_final, float)
        assert isinstance(result.mu_ineq, np.ndarray)
        assert isinstance(result.lambda_eq, np.ndarray)

    def test_auglag_mu_ineq_shape(self):
        order = 4
        result = optimize(make_basis(order=order), simple_data())
        # one inequality per adjacent-pair difference → order constraints
        assert result.mu_ineq.shape == (order,)

    def test_auglag_lambda_eq_shape(self):
        result = optimize(make_basis(order=3), simple_data())
        # shift model has no equality constraints
        assert result.lambda_eq.shape == (0,)

    def test_auglag_mu_ineq_nonneg(self):
        result = optimize(make_basis(), simple_data())
        assert np.all(result.mu_ineq >= -1e-8)

    def test_slsqp_multiplier_fields_are_none(self):
        cfg = OptimizerConfig(solver="slsqp")
        result = optimize(make_basis(), simple_data(), config=cfg)
        assert result.rho_final is None
        assert result.mu_ineq is None
        assert result.lambda_eq is None


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


class TestProjectToFeasible:
    def test_already_sorted(self):
        theta = np.array([1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(_project_to_feasible(theta), theta)

    def test_reversed(self):
        theta = np.array([4.0, 3.0, 2.0, 1.0])
        result = _project_to_feasible(theta)
        assert np.all(np.diff(result) >= 0)

    def test_random_is_monotone(self):
        rng = np.random.default_rng(5)
        theta = rng.standard_normal(8)
        result = _project_to_feasible(theta)
        assert np.all(np.diff(result) >= 0)


class TestInitialTheta:
    def test_no_x(self):
        theta = _initial_theta(5, None)
        assert theta.shape == (5,)
        assert np.all(np.diff(theta) >= 0)

    def test_with_x(self):
        X = np.ones((10, 3))
        theta = _initial_theta(4, X)
        assert theta.shape == (7,)
        np.testing.assert_array_equal(theta[4:], 0.0)

    def test_is_linspace(self):
        theta = _initial_theta(5, None)
        np.testing.assert_allclose(theta, np.linspace(0, 1, 5))


class TestInitialThetaSupportFloor:
    """Exponential support floor ``c`` lifts θ_b without flattening it (#165).

    The lift used to be ``np.maximum(θ_b, c)``, which for ``c`` above the
    first spacing makes the leading coefficients equal: h' then vanishes to
    high order at the lower support end, ‖∇ℓ‖ is ~8e7 at the start (#115 data),
    and SLSQP's first quasi-Newton step (B = I) leaves for overflow.
    """

    @pytest.mark.parametrize("floor", [0.1, 0.743, 1.0, 2.0, 25.0])
    def test_lift_is_parallel(self, floor: float) -> None:
        theta = _initial_theta(5, None, support_floor=floor)
        np.testing.assert_allclose(theta, np.linspace(0.0, 1.0, 5) + floor)
        assert np.all(np.diff(theta) > 0.0)

    @pytest.mark.parametrize("floor", [0.0, -1.0])
    def test_no_lift_at_or_below_start(self, floor: float) -> None:
        np.testing.assert_array_equal(
            _initial_theta(5, None, support_floor=floor), np.linspace(0.0, 1.0, 5)
        )

    @pytest.mark.parametrize("upper", [0.5, 0.0, -1.0])
    def test_no_floor_leaves_low_upper_pin_alone(self, upper: float) -> None:
        """Floor 0 (every non-exponential fit) never lifts, even at θ_b[0] < 0."""
        theta = _initial_theta(5, None, upper=upper)
        np.testing.assert_array_equal(theta, np.linspace(0.0, 1.0, 5) + (upper - 1.0))
        np.testing.assert_array_equal(
            _initial_theta(5, None, upper=upper, support_floor=0.0), theta
        )

    def test_covariate_and_scale_blocks_stay_zero(self) -> None:
        theta = _initial_theta(4, np.ones((10, 2)), q_s=1, support_floor=0.5)
        np.testing.assert_allclose(theta[:4], np.linspace(0.0, 1.0, 4) + 0.5)
        np.testing.assert_array_equal(theta[4:], 0.0)

    def test_upper_pin_kept(self) -> None:
        """θ_b spans [c, upper]: the pin holds and θ_b stays increasing."""
        theta = _initial_theta(5, None, upper=1.5, support_floor=0.74)
        np.testing.assert_allclose(theta, np.linspace(0.74, 1.5, 5))
        assert theta[-1] == 1.5
        assert np.all(np.diff(theta) > 0.0)

    def test_upper_pin_already_above_floor_unchanged(self) -> None:
        np.testing.assert_array_equal(
            _initial_theta(5, None, upper=3.0, support_floor=1.5),
            _initial_theta(5, None, upper=3.0),
        )

    @pytest.mark.parametrize("floor", [1.5, 2.0])
    def test_upper_pin_at_or_below_floor_is_flat(self, floor: float) -> None:
        """No increasing θ_b has θ_b[0] ≥ c ≥ upper; the start is flat at c."""
        theta = _initial_theta(5, None, upper=1.5, support_floor=floor)
        np.testing.assert_array_equal(theta, np.full(5, floor))

    @pytest.mark.parametrize("upper", [None, 3.0])
    def test_lower_pin_not_lifted(self, upper: float | None) -> None:
        """A pinned θ_b[0] is the caller's choice; the floor does not move it."""
        np.testing.assert_array_equal(
            _initial_theta(5, None, lower=0.2, upper=upper, support_floor=0.9),
            _initial_theta(5, None, lower=0.2, upper=upper),
        )

    def test_single_coefficient(self) -> None:
        np.testing.assert_array_equal(_initial_theta(1, None, support_floor=0.7), [0.7])

    @pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
    def test_optimize_passes_parallel_lifted_start(
        self, solver: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``optimize()`` hands every shift solver the parallel-lifted start."""
        import mltpy.optimizer as optimizer_module

        seen: dict[str, np.ndarray] = {}

        def capture(problem: object, run: Any) -> OptimizationResult:
            seen["theta_init"] = np.array(run.start)
            return OptimizationResult(
                theta=seen["theta_init"],
                log_likelihood=0.0,
                converged=True,
                n_iter=0,
                n_restarts=0,
                solver_message="captured",
            )

        target = "_optimize_auglag" if solver == "auglag" else "_optimize_scipy"
        monkeypatch.setattr(optimizer_module, target, capture)
        rng = np.random.default_rng(0)
        optimize(
            make_basis(),
            rng.uniform(0.05, 0.95, 40),
            rng.uniform(0.0, 1.0, (40, 1)),
            base_distribution="exponential",
            offset=np.linspace(-2.0, 1.0, 40),
            config=OptimizerConfig(solver=solver),  # type: ignore[arg-type]
        )
        np.testing.assert_allclose(
            seen["theta_init"], np.r_[np.linspace(0.0, 1.0, 4) + 2.0, 0.0]
        )


class TestPerturbAndProject:
    def test_output_is_feasible(self):
        rng = np.random.default_rng(42)
        theta = np.array([4.0, 3.0, 2.0, 1.0, 0.0])
        for _ in range(20):
            result = _perturb_and_project(theta, 5, rng)
            assert result.shape == (5,)
            assert np.all(np.diff(result) >= 0)

    def test_beta_unchanged(self):
        rng = np.random.default_rng(0)
        theta = np.array([0.0, 0.5, 1.0, 2.5, 3.0])  # 3 basis + 2 beta
        for _ in range(10):
            result = _perturb_and_project(theta, 3, rng)
            np.testing.assert_array_equal(result[3:], theta[3:])


# ---------------------------------------------------------------------------
# optimize() — convergence and feasibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
class TestOptimizeConvergence:
    """Convergence and feasibility under every supported solver.

    Parametrising over all three solvers turns the full assertion set into a
    regression net for the new auglag default while keeping SLSQP / trust-constr
    exercised for as long as they remain opt-in alternatives.
    """

    def test_converges_on_simple_data(self, solver):
        cfg = OptimizerConfig(solver=solver)
        basis = make_basis(order=3)
        y = simple_data(n=80)
        result = optimize(basis, y, config=cfg)
        assert result.converged, f"Did not converge: {result.solver_message}"

    def test_theta_is_non_decreasing(self, solver):
        cfg = OptimizerConfig(solver=solver)
        basis = make_basis(order=4)
        y = simple_data(n=80)
        result = optimize(basis, y, config=cfg)
        n_params = basis.order + 1
        theta_b = result.theta[:n_params]
        assert np.all(np.diff(theta_b) >= -1e-6), f"theta not non-decreasing: {theta_b}"

    def test_nll_decreased_from_init(self, solver):
        """Optimised NLL ≤ initial NLL."""
        from mltpy.likelihood import negative_log_likelihood

        cfg = OptimizerConfig(solver=solver)
        basis = make_basis(order=3)
        y = simple_data(n=60)
        theta_init = _initial_theta(basis.order + 1, None)
        nll_init = negative_log_likelihood(theta_init, basis, y)
        result = optimize(basis, y, config=cfg)
        assert -result.log_likelihood <= nll_init + 1e-6

    def test_monotonicity_constraint_satisfied(self, solver):
        """D @ theta_b >= 0 for the optimised parameters."""
        cfg = OptimizerConfig(solver=solver)
        basis = make_basis(order=5)
        y = simple_data(n=100)
        result = optimize(basis, y, config=cfg)
        D = MonotonicityConstraint(basis.order + 1).as_matrix()
        violations = D @ result.theta[: basis.order + 1]
        assert np.all(violations >= -1e-6), (
            f"Constraint violated: {violations.min():.2e}"
        )

    def test_log_likelihood_is_finite(self, solver):
        cfg = OptimizerConfig(solver=solver)
        basis = make_basis(order=3)
        y = simple_data(n=50)
        result = optimize(basis, y, config=cfg)
        assert np.isfinite(result.log_likelihood)


class TestOptimizeWithCensoredData:
    def test_right_censored(self):
        rng = np.random.default_rng(1)
        basis = make_basis(order=3)
        y = rng.uniform(0.05, 0.95, 60)
        censored = rng.random(60) < 0.3
        cd = CensoredData.right_censored(y, censored)
        result = optimize(basis, cd, censoring=CensoringType.RIGHT)
        assert np.isfinite(result.log_likelihood)
        assert np.all(np.diff(result.theta) >= -1e-6)

    def test_interval_censored(self):
        rng = np.random.default_rng(2)
        basis = make_basis(order=3)
        centers = rng.uniform(0.1, 0.9, 40)
        cd = CensoredData.interval_censored(centers - 0.05, centers + 0.05)
        result = optimize(basis, cd, censoring=CensoringType.INTERVAL)
        assert np.isfinite(result.log_likelihood)
        assert np.all(np.diff(result.theta) >= -1e-6)


class TestOptimizeWithCovariates:
    def test_with_x(self):
        rng = np.random.default_rng(3)
        n, q = 60, 2
        basis = make_basis(order=3)
        y = rng.uniform(0.05, 0.95, n)
        X = rng.standard_normal((n, q))
        result = optimize(basis, y, X=X)
        assert result.theta.shape == (basis.order + 1 + q,)
        assert np.isfinite(result.log_likelihood)
        # Only the basis part must be monotone
        assert np.all(np.diff(result.theta[: basis.order + 1]) >= -1e-6)


class TestOptimizeSolvers:
    def test_slsqp_solver(self):
        cfg = OptimizerConfig(solver="slsqp")
        result = optimize(make_basis(), simple_data(), config=cfg)
        assert result.converged

    def test_trust_constr_solver(self):
        cfg = OptimizerConfig(solver="trust-constr", max_iter=500)
        result = optimize(make_basis(order=3), simple_data(n=40), config=cfg)
        assert np.isfinite(result.log_likelihood)
        assert np.all(np.diff(result.theta) >= -1e-6)

    def test_no_gradient(self):
        """use_gradient=False still converges (slower, no gradient)."""
        cfg = OptimizerConfig(use_gradient=False, max_iter=2000)
        basis = make_basis(order=2)
        y = simple_data(n=40)
        result = optimize(basis, y, config=cfg)
        assert np.isfinite(result.log_likelihood)


class TestOptimizeVerbose:
    def test_verbose_no_crash(self):
        cfg = OptimizerConfig(verbose=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = optimize(make_basis(), simple_data(), config=cfg)
        assert isinstance(result, OptimizationResult)


class TestOptimizeRestarts:
    def test_n_restarts_field(self):
        cfg = OptimizerConfig(max_restarts=2)
        result = optimize(make_basis(), simple_data(), config=cfg)
        assert result.n_restarts <= cfg.max_restarts

    def test_first_attempt_succeeds_no_restart(self):
        """Easy data → converges first try → n_restarts == 0."""
        cfg = OptimizerConfig(max_restarts=5)
        result = optimize(make_basis(order=2), simple_data(n=50), config=cfg)
        if result.converged:
            assert result.n_restarts == 0


class TestOptimizeReproducibility:
    """Replay restart perturbations for shift/interaction fits on every solver."""

    def _run(self, random_state):
        cfg = OptimizerConfig(
            solver="slsqp",
            max_iter=1,
            max_restarts=3,
            random_state=random_state,
            verbose=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return optimize(make_basis(), simple_data(), config=cfg)

    def test_same_seed_same_theta(self):
        r1 = self._run(42)
        r2 = self._run(42)
        np.testing.assert_allclose(r1.theta, r2.theta)

    def test_different_seed_different_theta(self):
        r1 = self._run(1)
        r2 = self._run(2)
        assert not np.allclose(r1.theta, r2.theta)

    def test_generator_instance_accepted(self):
        r_int = self._run(7)
        r_gen = self._run(np.random.default_rng(7))
        np.testing.assert_allclose(r_int.theta, r_gen.theta)
        assert r_int.random_seed == 7
        assert r_gen.random_seed is None

    @pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
    @pytest.mark.parametrize("interaction", [False, True])
    @pytest.mark.parametrize("random_state", [None, 42])
    def test_recorded_seed_replays_restarts(self, solver, interaction, random_state):
        basis = make_basis(order=2)
        X = None
        if interaction:
            basis = InteractionBasis(basis, make_basis(order=1))
            X = simple_data(n=20, seed=1)[:, None]
        y = simple_data(n=20)
        cfg = OptimizerConfig(
            solver=solver,
            random_state=random_state,
            max_iter=1,
            max_restarts=2,
            polish=False,
            auglag_options=AugLagOptions(
                max_outer_iter=1, inner_options={"maxiter": 1}
            ),
        )
        first = optimize(basis, y, X, config=cfg)
        assert cfg.random_state is random_state
        assert isinstance(first.random_seed, int)
        if random_state is not None:
            assert first.random_seed == random_state
        replay = optimize(
            basis, y, X, config=replace(cfg, random_state=first.random_seed)
        )
        assert first.n_restarts == replay.n_restarts == 2
        np.testing.assert_array_equal(first.theta, replay.theta)
        assert first.log_likelihood == replay.log_likelihood

    def test_unseeded_config_draws_a_fresh_seed_per_fit(self):
        cfg = OptimizerConfig(solver="slsqp", max_restarts=0)
        first = optimize(make_basis(), simple_data(), config=cfg)
        second = optimize(make_basis(), simple_data(), config=cfg)
        assert first.random_seed != second.random_seed
        assert cfg.random_state == "auto"  # untruncated "auto" draws (#209)

    @pytest.mark.parametrize("interaction", [False, True])
    def test_all_failed_attempts_raise(self, monkeypatch, interaction):
        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("forced solver failure")

        monkeypatch.setattr("mltpy._attempt.minimize", fail)
        basis = make_basis()
        X = None
        if interaction:
            basis = InteractionBasis(basis, make_basis(order=1))
            X = simple_data()[:, None]
        with pytest.raises(RuntimeError, match="no finite, feasible candidate"):
            optimize(
                basis,
                simple_data(),
                X,
                config=OptimizerConfig(solver="slsqp", max_restarts=1),
            )


# ---------------------------------------------------------------------------
# base_distribution validation in optimize()
# ---------------------------------------------------------------------------


class TestBaseDistributionValidation:
    def test_invalid_raises_value_error(self):
        with pytest.raises(ValueError, match="base_distribution"):
            optimize(make_basis(), simple_data(), base_distribution="student-t")

    @pytest.mark.parametrize("bad", ["Normal", "LOGISTIC", "gauss", "", "t"])
    def test_case_sensitive_aliases_rejected(self, bad):
        with pytest.raises(ValueError, match="base_distribution"):
            optimize(make_basis(), simple_data(), base_distribution=bad)

    def test_normal_accepted(self):
        result = optimize(make_basis(), simple_data(), base_distribution="normal")
        assert isinstance(result, OptimizationResult)

    def test_logistic_accepted(self):
        result = optimize(make_basis(), simple_data(), base_distribution="logistic")
        assert isinstance(result, OptimizationResult)

    def test_min_extreme_value_accepted(self):
        result = optimize(
            make_basis(), simple_data(), base_distribution="min_extreme_value"
        )
        assert isinstance(result, OptimizationResult)

    def test_max_extreme_value_accepted(self):
        result = optimize(
            make_basis(), simple_data(), base_distribution="max_extreme_value"
        )
        assert isinstance(result, OptimizationResult)

    def test_exponential_accepted_and_nonnegative_lower(self):
        """Exponential fit must respect h(y_min) = theta_b[0] >= 0."""
        result = optimize(make_basis(), simple_data(), base_distribution="exponential")
        assert isinstance(result, OptimizationResult)
        # Feasibility (within SLSQP tolerance): theta_b[0] >= 0
        assert result.theta[0] >= -1e-6

    def test_optimize_resolves_distribution_once(self, monkeypatch):
        calls = 0

        def count_optimizer_get_dist(base_distribution):
            nonlocal calls
            calls += 1
            from mltpy.likelihood import _NORM_OPS

            return _NORM_OPS

        def fail_likelihood_get_dist(base_distribution):
            raise AssertionError(
                "_get_dist should not run inside optimize() evaluations"
            )

        monkeypatch.setattr("mltpy.optimizer._get_dist", count_optimizer_get_dist)
        monkeypatch.setattr("mltpy.likelihood._get_dist", fail_likelihood_get_dist)

        result = optimize(make_basis(order=2), simple_data(n=20))

        assert isinstance(result, OptimizationResult)
        assert calls == 1


# ---------------------------------------------------------------------------
# _make_objective — ValueError fallback penalty
# ---------------------------------------------------------------------------


def _normal_objective(
    basis: BernsteinBasis,
    y: np.ndarray,
    X: np.ndarray | None,
    use_gradient: bool,
    **kwargs: Any,
) -> Any:
    """The fit's objective on a normal-base design of exact ``y`` (#300)."""
    design = _CensoredDesign.build(basis, y, CensoringType.NONE, X, None, None, None)
    return _make_objective(design, _get_dist("normal"), use_gradient, **kwargs)


class TestMakeObjectivePenalty:
    """Infeasible theta (h' ≤ 0) must trigger the ValueError catch that
    returns a large penalty instead of crashing the optimiser."""

    def test_infeasible_theta_grad_returns_penalty(self):
        basis = BernsteinBasis(order=3, support=(0.0, 1.0))
        y = np.array([0.3, 0.5, 0.7])
        obj = _normal_objective(basis, y, None, use_gradient=True)
        theta_bad = np.array([10.0, 5.0, 0.0, -5.0])  # strictly decreasing
        val, grad = obj(theta_bad)
        assert val == 1e10
        # Gradient must point away from infeasibility: a small step along the
        # descent direction -grad should reduce the monotonicity violation.
        assert np.any(grad != 0.0)
        D = MonotonicityConstraint(n_params=theta_bad.size).as_matrix()
        violation_before = np.sum(np.minimum(D @ theta_bad, 0.0) ** 2)
        theta_step = theta_bad - 1e-3 * grad
        violation_after = np.sum(np.minimum(D @ theta_step, 0.0) ** 2)
        assert violation_after < violation_before

    def test_infeasible_theta_with_beta_grad_zero_on_beta_block(self):
        basis = BernsteinBasis(order=3, support=(0.0, 1.0))
        y = np.array([0.3, 0.5, 0.7])
        X = np.array([[1.0], [2.0], [3.0]])
        obj = _normal_objective(basis, y, X, use_gradient=True)
        theta_bad = np.array([10.0, 5.0, 0.0, -5.0, 0.25])  # last entry is beta
        val, grad = obj(theta_bad)
        assert val == 1e10
        assert grad.shape == theta_bad.shape
        # Beta slice must be zero — beta does not enter monotonicity.
        assert grad[-1] == 0.0
        # Theta_b slice must be non-trivial.
        assert np.any(grad[:-1] != 0.0)

    def test_infeasible_theta_nograd_returns_penalty(self):
        basis = BernsteinBasis(order=3, support=(0.0, 1.0))
        y = np.array([0.3, 0.5, 0.7])
        obj = _normal_objective(basis, y, None, use_gradient=False)
        theta_bad = np.array([10.0, 5.0, 0.0, -5.0])
        val = obj(theta_bad)
        assert val == 1e10

    def test_infeasible_subgradient_does_not_stall(self):
        """Gradient descent using only the closure's infeasibility-path
        output must drive a deeply non-monotone theta back into the feasible
        cone.  Regression guard: the previous zero-gradient fallback left
        gradient descent stationary forever."""
        basis = BernsteinBasis(order=4, support=(0.0, 1.0))
        y = np.array([0.2, 0.4, 0.6, 0.8])
        obj = _normal_objective(basis, y, None, use_gradient=True)
        D = MonotonicityConstraint(n_params=basis.order + 1).as_matrix()

        theta = np.array([5.0, 4.0, 3.0, 2.0, 1.0])  # strictly decreasing
        step = 0.5
        for _ in range(200):
            violation = np.minimum(D @ theta, 0.0)
            if np.all(violation == 0.0):
                break
            _, grad = obj(theta)
            theta = theta - step * grad
        assert np.all(D @ theta >= -1e-9)


class TestInfeasiblePenalty:
    """A custom recovery value still applies to the centered objective."""

    def test_make_objective_returns_given_penalty(self):
        basis = BernsteinBasis(order=3, support=(0.0, 1.0))
        y = np.array([0.3, 0.5, 0.7])
        theta_bad = np.array([10.0, 5.0, 0.0, -5.0])
        for use_gradient in (True, False):
            obj = _normal_objective(basis, y, None, use_gradient, penalty=4.2e17)
            out = obj(theta_bad)
            assert (out[0] if use_gradient else out) == 4.2e17


class TestRestartLoopVerifiesLikelihood:
    """``_restart_loop`` scores candidates by the unpenalised likelihood, never
    by the solver's ``.fun``, which is the penalty on an infeasible θ."""

    @staticmethod
    def _run(results):
        it = iter(results)
        return lambda t: next(it)

    @staticmethod
    def _verification(result):
        return {
            "verdict": "verified" if getattr(result, "ok", False) else "rejected",
            "primal_violation": 0.0,
            "reason": "synthetic certificate",
        }

    @staticmethod
    def _nll(result):
        if result.infeasible:
            raise InfeasibleParameterError("h' <= 0")
        return result.true_nll

    def test_penalty_result_is_never_retained(self):
        """A penalty value below the real likelihood loses to the real fit,
        and its ``converged`` flag does not end the loop."""
        penalty = SimpleNamespace(
            fun=1e10, true_nll=None, infeasible=True, ok=True, name="penalty"
        )
        real = SimpleNamespace(
            fun=9.2e10, true_nll=9.2e10, infeasible=False, ok=True, name="real"
        )
        best, best_nll, n_restarts = _restart_loop(
            np.zeros(2),
            OptimizerConfig(max_restarts=3),
            lambda t: t,
            self._run([penalty, real]),
            lambda r: r.ok,
            self._nll,
            verification_fn=self._verification,
        )
        assert best.name == "real"
        assert best_nll == 9.2e10
        assert n_restarts == 1

    def test_selects_on_original_likelihood(self):
        a = SimpleNamespace(fun=1.0, true_nll=5.0, infeasible=False, name="a")
        b = SimpleNamespace(fun=2.0, true_nll=3.0, infeasible=False, name="b")
        best, best_nll, _ = _restart_loop(
            np.zeros(2),
            OptimizerConfig(max_restarts=1),
            lambda t: t,
            self._run([a, b]),
            lambda r: False,
            self._nll,
            verification_fn=self._verification,
        )
        assert best.name == "b"
        assert best_nll == 3.0

    def test_all_infeasible_raises(self):
        bad = [
            SimpleNamespace(fun=1e10, true_nll=None, infeasible=True),
            SimpleNamespace(fun=1e10, true_nll=np.inf, infeasible=False),
        ]
        with pytest.raises(RuntimeError, match="no finite, feasible candidate"):
            _restart_loop(
                np.zeros(2),
                OptimizerConfig(max_restarts=1),
                lambda t: t,
                self._run(bad),
                lambda r: True,
                self._nll,
                verification_fn=self._verification,
            )

    def test_verbose_warns_on_discarded_attempt(self):
        bad = SimpleNamespace(fun=1e10, true_nll=None, infeasible=True)
        with (
            pytest.warns(RuntimeWarning, match="discarding"),
            pytest.raises(RuntimeError, match="no finite, feasible candidate"),
        ):
            _restart_loop(
                np.zeros(2),
                OptimizerConfig(max_restarts=0, verbose=True),
                lambda t: t,
                self._run([bad]),
                lambda r: True,
                self._nll,
                verification_fn=self._verification,
            )


# ---------------------------------------------------------------------------
# optimize() — scipy-exception / all-fail fallback
# ---------------------------------------------------------------------------


class TestOptimizeExceptionFailure:
    """SLSQP-specific failure handling: the SLSQP / trust-constr path calls
    ``scipy.optimize.minimize`` directly, so monkeypatching that import
    is the lever for forcing a ``LinAlgError``.  The auglag path goes through
    :func:`~mltpy._auglag.auglag_minimize`; equivalent failure-mode coverage
    for that path lives in ``tests/test_auglag.py``."""

    def test_linalg_error_retries_and_raises(self, monkeypatch):
        """Exhausted numerical retries must not return the unoptimised start."""
        from numpy.linalg import LinAlgError

        def boom(*args, **kwargs):
            raise LinAlgError("singular matrix")

        monkeypatch.setattr("mltpy._attempt.minimize", boom)

        cfg = OptimizerConfig(solver="slsqp", max_restarts=2)
        basis = make_basis(order=3)
        with pytest.raises(
            RuntimeError, match="after 3 optimisation attempts.*singular matrix"
        ):
            optimize(basis, simple_data(), config=cfg)

    def test_unrelated_exception_propagates(self, monkeypatch):
        """A non-LinAlgError from minimize must bubble out — not be silenced."""

        def boom(*args, **kwargs):
            raise RuntimeError("scipy blew up")

        monkeypatch.setattr("mltpy._attempt.minimize", boom)

        cfg = OptimizerConfig(solver="slsqp", max_restarts=2)
        with pytest.raises(RuntimeError, match="scipy blew up"):
            optimize(make_basis(order=3), simple_data(), config=cfg)

    def test_linalg_error_with_verbose_warns(self, monkeypatch):
        """verbose=True → RuntimeWarning emitted on each LinAlgError retry."""
        from numpy.linalg import LinAlgError

        def boom(*args, **kwargs):
            raise LinAlgError("singular matrix")

        monkeypatch.setattr("mltpy._attempt.minimize", boom)

        cfg = OptimizerConfig(solver="slsqp", max_restarts=0, verbose=True)
        with (
            pytest.warns(RuntimeWarning, match="hit"),
            pytest.raises(RuntimeError, match="no finite, feasible candidate"),
        ):
            optimize(make_basis(), simple_data(), config=cfg)


# ---------------------------------------------------------------------------
# _make_objective — narrow catch (infeasibility only)
# ---------------------------------------------------------------------------


class TestMakeObjectiveNarrowCatch:
    """Only InfeasibleParameterError is absorbed into the penalty; other
    ValueErrors — e.g. a shape bug or an unsupported distribution — must
    propagate out so that genuine bugs are surfaced."""

    def test_unrelated_value_error_propagates_grad(self, monkeypatch):
        basis = make_basis(order=3)
        y = simple_data()
        obj = _normal_objective(basis, y, None, use_gradient=True)

        def bad_nll(*args, **kwargs):
            raise ValueError("bad shape")

        monkeypatch.setattr(_CensoredDesign, "nll_and_grad", bad_nll)
        monkeypatch.setattr(_CensoredDesign, "nll", bad_nll)
        with pytest.raises(ValueError, match="bad shape"):
            obj(np.linspace(0.0, 1.0, basis.order + 1))

    def test_unrelated_value_error_propagates_nograd(self, monkeypatch):
        basis = make_basis(order=3)
        y = simple_data()
        obj = _normal_objective(basis, y, None, use_gradient=False)

        def bad_nll(*args, **kwargs):
            raise ValueError("bad shape")

        monkeypatch.setattr(_CensoredDesign, "nll_and_grad", bad_nll)
        monkeypatch.setattr(_CensoredDesign, "nll", bad_nll)
        with pytest.raises(ValueError, match="bad shape"):
            obj(np.linspace(0.0, 1.0, basis.order + 1))


# ---------------------------------------------------------------------------
# optimize() — verbose warning on genuine non-convergence
# ---------------------------------------------------------------------------


class TestOptimizeVerboseNonConvergence:
    def test_verbose_warns_on_non_convergence(self):
        """Tight iter budget → scipy returns success=False → verbose warning.

        Pinned to SLSQP: ``max_iter`` is the SLSQP/trust-constr iteration cap.
        Auglag uses :attr:`~mltpy._auglag.AugLagOptions.max_outer_iter` (its
        own verbose-warning path is unit-tested in ``test_auglag.py``).
        """
        cfg = OptimizerConfig(solver="slsqp", max_iter=1, max_restarts=3, verbose=True)
        with pytest.warns(RuntimeWarning, match="did not converge"):
            optimize(make_basis(order=3), simple_data(n=80), config=cfg)


# ---------------------------------------------------------------------------
# Newton-CG polish step
# ---------------------------------------------------------------------------


class TestPolishStep:
    """Newton-CG polish step applied after auglag for interior-MLE fits."""

    @pytest.fixture
    def interior_setup(self):
        """Logistic data clipped to (-5, 5) — all monotonicity constraints inactive."""
        rng = np.random.default_rng(42)
        y_raw = rng.logistic(0.0, 1.0, 300)
        y = np.clip(y_raw, -5.0, 5.0)
        basis = BernsteinBasis(order=6, support=(-5.0, 5.0))
        return basis, y

    # Deliberately very loose: 1 outer iter, coarse inner solver — leaves
    # gradient ~1.3, well above the trust-ncg convergence threshold.
    _LOOSE = AugLagOptions(
        outer_tol=1e-1,
        max_outer_iter=1,
        inner_options={"maxiter": 20, "gtol": 1e-2, "ftol": 1e-3},
    )

    def test_polish_does_not_regress_nll(self, interior_setup):
        """polish=True returns NLL at least as good as polish=False."""
        basis, y = interior_setup
        r_no = optimize(basis, y, config=OptimizerConfig(solver="auglag", polish=False))
        r_yes = optimize(basis, y, config=OptimizerConfig(solver="auglag", polish=True))
        assert r_yes.log_likelihood >= r_no.log_likelihood - 1e-10

    def test_polish_tightens_gradient_on_loose_auglag(self, interior_setup):
        """Polish tightens the gradient by orders of magnitude on a coarse auglag."""
        basis, y = interior_setup
        r_no = optimize(
            basis,
            y,
            config=OptimizerConfig(
                solver="auglag",
                auglag_options=self._LOOSE,
                polish=False,
                max_restarts=0,
            ),
        )
        r_yes = optimize(
            basis,
            y,
            config=OptimizerConfig(
                solver="auglag", auglag_options=self._LOOSE, polish=True, max_restarts=0
            ),
        )
        _, g_no = negative_log_likelihood(r_no.theta, basis, y, gradient=True)
        _, g_yes = negative_log_likelihood(r_yes.theta, basis, y, gradient=True)
        assert np.linalg.norm(g_yes) < np.linalg.norm(g_no) * 1e-3

    def test_polish_skipped_when_disabled(self, interior_setup):
        """With the same seed, polish=False and polish=True start at the same auglag
        theta; polish=True then reduces the gradient strictly."""
        basis, y = interior_setup
        r_no = optimize(
            basis,
            y,
            config=OptimizerConfig(
                solver="auglag",
                auglag_options=self._LOOSE,
                polish=False,
                random_state=0,
            ),
        )
        r_yes = optimize(
            basis,
            y,
            config=OptimizerConfig(
                solver="auglag",
                auglag_options=self._LOOSE,
                polish=True,
                max_restarts=0,
                random_state=0,
            ),
        )
        _, g_no = negative_log_likelihood(r_no.theta, basis, y, gradient=True)
        _, g_yes = negative_log_likelihood(r_yes.theta, basis, y, gradient=True)
        assert np.linalg.norm(g_yes) < np.linalg.norm(g_no)

    def test_polished_theta_feasible(self, interior_setup):
        """Polish must not push theta_b outside the monotone cone."""
        basis, y = interior_setup
        result = optimize(
            basis,
            y,
            config=OptimizerConfig(
                solver="auglag", auglag_options=self._LOOSE, polish=True, max_restarts=0
            ),
        )
        n_params = basis.order + 1
        theta_b = result.theta[:n_params]
        assert np.all(np.diff(theta_b) >= -1e-8)

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    def test_scipy_polish_does_not_regress_nll(self, interior_setup, solver):
        """Fresh solver state must improve the fit within the same budget."""
        basis, y = interior_setup
        r_no = optimize(basis, y, config=OptimizerConfig(solver=solver, polish=False))
        r_yes = optimize(basis, y, config=OptimizerConfig(solver=solver, polish=True))
        assert r_yes.log_likelihood >= r_no.log_likelihood
        assert r_yes.n_iter <= OptimizerConfig().max_iter

    def test_polish_runs_when_constraints_active(self):
        """Coxph has active monotonicity rows; the active-set polish runs there.

        Until #177 the polish skipped every fit with an active row and this
        test asserted an unchanged θ.  Now the polish refines such fits on
        their active rows (ADR 0008): the result stays verified and its
        stationarity does not get worse.
        """
        from mltpy.tram import Coxph

        rng = np.random.default_rng(0)
        t = rng.exponential(1.0, 100)

        fits = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for polish in (False, True):
                model = Coxph(
                    order=5,
                    support=(0.0, 10.0),
                    optimizer_config=OptimizerConfig(
                        solver="auglag", polish=polish, random_state=7
                    ),
                )
                model.fit(t)
                fits[polish] = model.result_

        def stationarity(result: OptimizationResult) -> float:
            assert result.verification is not None
            per = result.verification["per_threshold"]
            return max(row["stationarity"] for row in per.values())

        assert fits[True].converged and fits[False].converged
        assert stationarity(fits[True]) <= stationarity(fits[False])
        assert np.min(np.diff(fits[True].theta[:6])) >= 0.0
        assert "active-set polish" in fits[True].solver_message


def _audit_family_cases() -> dict[str, dict]:
    """The five #174 finding-6 designs (``research/solver-correctness-audit``).

    auglag returned them as raw ✓ with normalised monotonicity or support
    violations of 1.1e-8 to 3.9e-8, above the gate's 1e-8 primal tolerance.
    """
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 2))
    y = np.exp((X @ np.array([0.8, -0.5]) + rng.logistic(size=n)) / 3.0)
    support = (0.0, float(y.max()) * 1.05)
    cens_t = rng.exponential(scale=float(np.quantile(y, 0.8)), size=n)
    obs, censored = np.minimum(y, cens_t), y > cens_t
    right = CensoredData.right_censored(obs, censored)
    weights = np.random.default_rng(1).gamma(2.0, 0.5, n)
    weights[::10] = 0.0
    exact = dict(y=y, X=X)
    cens = dict(y=right, X=X, censoring=CensoringType.RIGHT)
    return {
        "logistic_exact": dict(exact, base_distribution="logistic"),
        "exponential_exact": dict(exact, base_distribution="exponential"),
        "normal_right": dict(cens, base_distribution="normal"),
        "min_extreme_value_right": dict(cens, base_distribution="min_extreme_value"),
        "weights_zero_rows": dict(exact, base_distribution="normal", weights=weights),
        "_support": dict(support=support),
    }


class TestActiveSetPolish:
    """The auglag polish on active and equality rows (#177, ADR 0008)."""

    def test_fixed_params_pin_holds_exactly(self):
        cfg = OptimizerConfig(solver="auglag", fixed_params={1: 0.3}, random_state=0)
        result = optimize(make_basis(order=3), simple_data(n=60), config=cfg)
        assert result.theta[1] == 0.3
        assert result.converged
        assert "active-set polish" in result.solver_message

    def test_lower_upper_pins_hold_exactly(self):
        cfg = OptimizerConfig(solver="auglag", lower=-2.0, upper=2.5, random_state=0)
        result = optimize(make_basis(order=6), simple_data(n=200), config=cfg)
        assert result.theta[0] == -2.0
        assert result.theta[-1] == 2.5
        assert result.converged

    def test_interior_fit_is_newton_stationary(self):
        """An interior fit leaves the polish at round-off stationarity on F."""
        rng = np.random.default_rng(42)
        y = np.clip(rng.logistic(0.0, 1.0, 300), -5.0, 5.0)
        basis = BernsteinBasis(order=6, support=(-5.0, 5.0))
        result = optimize(basis, y, config=OptimizerConfig(random_state=0))
        _, grad = negative_log_likelihood(result.theta, basis, y, gradient=True)
        assert np.max(np.abs(grad)) / y.size <= 1e-12
        assert result.converged

    @pytest.mark.parametrize("restarts", [0, 3])
    @pytest.mark.parametrize(
        "case",
        [
            "logistic_exact",
            "exponential_exact",
            "normal_right",
            "min_extreme_value_right",
            "weights_zero_rows",
        ],
    )
    def test_audit_feasibility_fits_pass_the_gate(self, case, restarts):
        """The ten #174 finding-6 fits pass the 1e-8 primal gate.

        The exponential fit has 204 active rows of rank 7. It was inconclusive
        on rank until ADR 0015; the gate now verifies it under MFCQ.
        """
        cases = _audit_family_cases()
        support = cases.pop("_support")["support"]
        result = optimize(
            BernsteinBasis(6, support),
            config=OptimizerConfig(max_restarts=restarts, random_state=0),
            **cases[case],
        )
        assert result.verification is not None
        assert result.verification["primal_violation"] <= 1e-8
        assert result.converged
        assert result.verification["constraint_qualification"] == (
            "MFCQ" if case == "exponential_exact" else "LICQ"
        )
        if case == "exponential_exact":
            # An MFCQ-verified attempt ends the failure retries.
            assert result.n_restarts == 0

    @pytest.mark.parametrize("exc", [np.linalg.LinAlgError, InfeasibleParameterError])
    def test_polish_failure_keeps_the_auglag_point(self, exc, monkeypatch):
        import mltpy.optimizer as opt

        def fail(*args, **kwargs):
            raise exc("polish failed")

        basis, y = make_basis(order=3), simple_data(n=60)
        cfg = OptimizerConfig(solver="auglag", fixed_params={1: 0.3}, random_state=0)
        expected = optimize(basis, y, config=replace(cfg, polish=False))
        monkeypatch.setattr(opt, "active_set_polish", fail)
        result = optimize(basis, y, config=cfg)
        np.testing.assert_array_equal(result.theta, expected.theta)
        assert result.solver_message == expected.solver_message


# ---------------------------------------------------------------------------
# fixed_params support (auglag path) — issue #85
# ---------------------------------------------------------------------------


class TestFixedParamsAuglag:
    """``OptimizerConfig.fixed_params`` pins arbitrary indices of the full
    parameter vector ``[theta_b | beta | gamma]`` at user-supplied values
    during optimisation.  Implemented as equality rows on ``C_eq``/``d_eq``,
    so the constraint reuses the same scaffolding as ``lower``/``upper``
    and is honoured by the auglag solver natively.

    Scope (this iteration): ``solver="auglag"`` + shift basis only.
    SLSQP / trust-constr and ``InteractionBasis`` are rejected with
    ``NotImplementedError``.
    """

    def test_fixed_params_pins_theta_index_to_value(self):
        """fixed_params={i: v} + auglag → result.theta[i] == v at feasibility tol."""
        cfg = OptimizerConfig(solver="auglag", fixed_params={1: 0.3})
        basis = make_basis(order=3)
        y = simple_data(n=60)
        result = optimize(basis, y, config=cfg)
        np.testing.assert_allclose(result.theta[1], 0.3, atol=1e-8)

    def test_fixed_params_off_mle_reduces_log_likelihood(self):
        """Pinning a parameter away from the unconstrained MLE must strictly
        reduce the log-likelihood — proves the equality is a real constraint
        seen by the inner solver, not a stub that the optimiser ignores."""
        basis = make_basis(order=3)
        y = simple_data(n=60)
        free = optimize(basis, y, config=OptimizerConfig(solver="auglag"))
        # Pin theta[1] far from its free value
        off = float(free.theta[1]) + 2.0
        pinned = optimize(
            basis,
            y,
            config=OptimizerConfig(solver="auglag", fixed_params={1: off}),
        )
        np.testing.assert_allclose(pinned.theta[1], off, atol=1e-8)
        # A genuine constraint can only lower the log-likelihood.  Allow a
        # tiny float-round slack so an exactly-at-the-MLE pin would still pass.
        assert pinned.log_likelihood < free.log_likelihood - 1e-6

    def test_fixed_params_adds_one_c_eq_row_per_pinned_index(self):
        """constraint_C_eq grows by exactly len(fixed_params) rows when no
        lower/upper are set.  Each row is a unit vector at the pinned index."""
        basis = make_basis(order=3)
        y = simple_data(n=40)
        cfg = OptimizerConfig(solver="auglag", fixed_params={0: 0.0, 2: 0.5})
        result = optimize(basis, y, config=cfg)

        assert result.constraint_C_eq is not None
        # Two pinned indices → two equality rows over the full theta_ (length 4)
        assert result.constraint_C_eq.shape == (2, basis.order + 1)
        # Each row is a unit vector at the pinned index
        expected = np.zeros((2, basis.order + 1))
        expected[0, 0] = 1.0
        expected[1, 2] = 1.0
        np.testing.assert_array_equal(result.constraint_C_eq, expected)

    def test_fixed_params_stacks_with_lower_upper(self):
        """fixed_params rows are appended after the lower/upper rows; none
        of the existing pins are clobbered."""
        basis = make_basis(order=3)
        y = simple_data(n=40)
        cfg = OptimizerConfig(
            solver="auglag", lower=0.0, upper=1.0, fixed_params={2: 0.4}
        )
        result = optimize(basis, y, config=cfg)

        assert result.constraint_C_eq is not None
        # 2 boundary rows (lower=theta[0], upper=theta[-1]) + 1 fixed_params row
        assert result.constraint_C_eq.shape == (3, basis.order + 1)
        # All three pins are honoured at the fitted theta.  Tolerance is the
        # auglag KKT residual budget — three stacked equalities tighten the
        # joint feasibility a touch beyond the single-side R-parity case.
        np.testing.assert_allclose(result.theta[0], 0.0, atol=1e-6)
        np.testing.assert_allclose(result.theta[-1], 1.0, atol=1e-6)
        np.testing.assert_allclose(result.theta[2], 0.4, atol=1e-6)

    def test_fixed_params_out_of_range_index_raises(self):
        """Indices outside [0, total_params) must be caught before auglag."""
        basis = make_basis(order=3)  # total_params = 4 (no covariates)
        y = simple_data(n=40)
        cfg = OptimizerConfig(solver="auglag", fixed_params={9: 0.0})
        with pytest.raises(ValueError, match="out-of-range"):
            optimize(basis, y, config=cfg)

    def test_fixed_params_empty_dict_is_treated_as_no_pin(self):
        """``{}`` is falsy in Python — the auglag C_eq-row build short-circuits
        on it.  Sibling check for the SLSQP / trust-constr reduction path
        lives in :class:`TestFixedParamsScipy`."""
        basis = make_basis(order=3)
        y = simple_data(n=40)
        cfg = OptimizerConfig(solver="auglag", fixed_params={})
        result = optimize(basis, y, config=cfg)
        assert result.converged

    def test_fixed_params_negative_index_raises(self):
        """Negative indices are rejected — keeps the API non-ambiguous (we
        do not silently wrap ``-1`` to ``total_params - 1``)."""
        basis = make_basis(order=3)
        y = simple_data(n=40)
        cfg = OptimizerConfig(solver="auglag", fixed_params={-1: 0.0})
        with pytest.raises(ValueError, match="out-of-range"):
            optimize(basis, y, config=cfg)

    def test_fixed_params_rejected_with_interaction_basis(self):
        """InteractionBasis uses a vec_C(Θ) layout — pinning by index needs
        its own design decision (column/row indexing, Kronecker padding).
        Deferred per issue #85 scope."""
        from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis

        rng = np.random.default_rng(0)
        n = 40
        y = rng.uniform(0.05, 0.95, n)
        X = rng.integers(0, 2, size=(n, 1)).astype(float)
        basis = InteractionBasis(
            BernsteinBasis(order=2, support=(0.0, 1.0)),
            OneHotBasis(K=2),
        )
        cfg = OptimizerConfig(solver="auglag", fixed_params={0: 0.0})
        with pytest.raises(NotImplementedError, match="fixed_params"):
            optimize(basis, y, X=X, config=cfg)

    @pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
    @pytest.mark.parametrize(
        ("pins", "named"),
        [
            ({"lower": -5.0}, "got lower=-5.0)"),
            ({"upper": 5.0}, "got upper=5.0)"),
            ({"lower": -5.0, "upper": 5.0}, "got lower=-5.0, upper=5.0)"),
        ],
        ids=["lower", "upper", "both"],
    )
    def test_lower_upper_rejected_with_interaction_basis(self, solver, pins, named):
        """Issue #244: ``lower`` / ``upper`` on an InteractionBasis raise before
        fitting, as ``fixed_params`` does, rather than being silently ignored.
        Pinning on vec_C(Θ) stays deferred (issue #85)."""
        from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis

        rng = np.random.default_rng(0)
        n = 40
        y = rng.uniform(0.05, 0.95, n)
        X = rng.integers(0, 2, size=(n, 1)).astype(float)
        basis = InteractionBasis(
            BernsteinBasis(order=2, support=(0.0, 1.0)),
            OneHotBasis(K=2),
        )
        cfg = OptimizerConfig(solver=solver, **pins)
        with pytest.raises(NotImplementedError, match=re.escape(named)):
            optimize(basis, y, X=X, config=cfg)

    def test_model_fit_rejects_lower_with_interaction_basis(self):
        """The issue's witness: a model fit with ``lower`` on an
        InteractionBasis raises instead of returning the unpinned fit."""
        from mltpy import ConditionalTransformationModel
        from mltpy.basis import BernsteinBasis, InteractionBasis

        rng = np.random.default_rng(0)
        x = rng.uniform(size=200)
        y = rng.normal(size=200) + x
        sup = (float(y.min() - 0.1), float(y.max() + 0.1))
        basis = InteractionBasis(
            BernsteinBasis(order=3, support=sup),
            BernsteinBasis(order=1, support=(0.0, 1.0)),
        )
        model = ConditionalTransformationModel(
            basis, optimizer_config=OptimizerConfig(lower=-5.0)
        )
        with pytest.raises(NotImplementedError, match="lower="):
            model.fit(y, X=x[:, None])


# ---------------------------------------------------------------------------
# fixed_params support (SLSQP / trust-constr paths) — issue #86
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("censoring", list(CensoringType))
@pytest.mark.parametrize(
    "base_distribution", ["normal", "logistic", "min_extreme_value", "exponential"]
)
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
def test_trust_constr_objective_hessian(
    monkeypatch, censoring, base_distribution, scaled, fixed
):
    """SciPy receives the curvature of its weighted, possibly reduced objective."""
    basis = make_basis(order=3)
    y = simple_data(n=20)
    if censoring is CensoringType.RIGHT:
        y = CensoredData.right_censored(y, y > 0.7)
    elif censoring is CensoringType.LEFT:
        y = CensoredData.left_censored(y, y < 0.3)
    elif censoring is CensoringType.INTERVAL:
        y = CensoredData.interval_censored(y - 0.01, y + 0.01)
    x = np.linspace(-1.0, 1.0, 20)[:, None]
    pins = {1: 0.3, 4: 0.1} if fixed else None

    def minimize_with_hessian_check(fun, x0, **kwargs):
        hess = kwargs.get("hess")
        if base_distribution == "exponential" and censoring is CensoringType.INTERVAL:
            # The support kink makes Newton steps unreliable on this path.
            assert hess is None
            return SimpleNamespace(x=x0, success=True, nit=1, message="BFGS")
        assert callable(hess), "trust-constr must receive the NLL Hessian"
        # Check away from the start as well: reconstruction must preserve pins.
        theta = x0 + np.linspace(0.01, 0.04, len(x0))
        eps = 1e-6 * np.eye(len(theta))
        fd = np.column_stack(
            [(fun(theta + e)[1] - fun(theta - e)[1]) / 2e-6 for e in eps]
        )
        np.testing.assert_allclose(hess(theta), fd, rtol=1e-5, atol=1e-6)
        return SimpleNamespace(x=theta, success=True, nit=1, message="checked")

    monkeypatch.setattr("mltpy._attempt.minimize", minimize_with_hessian_check)
    result = optimize(
        basis,
        y,
        X=x,
        censoring=censoring,
        base_distribution=base_distribution,
        weights=np.linspace(0.0, 4.0, 20),
        offset=np.linspace(0.1, 0.2, 20),
        scaling=x if scaled else None,
        config=OptimizerConfig(solver="trust-constr", fixed_params=pins, polish=False),
    )
    if pins:
        for j, value in pins.items():
            assert result.theta[j] == value


@pytest.mark.parametrize("use_gradient", [True, False])
def test_trust_constr_normal_mle(use_gradient):
    """Analytic curvature also works with the finite-difference debug gradient."""
    y = np.array([0.2, 0.3, 0.5, 0.7, 0.8])
    result = optimize(
        make_basis(order=1),
        y,
        config=OptimizerConfig(solver="trust-constr", use_gradient=use_gradient),
    )
    # A linear normal transformation is the normal location/scale MLE.
    expected = np.array([-0.5, 0.5]) / np.sqrt(0.052)
    assert result.converged
    np.testing.assert_allclose(result.theta, expected, rtol=1e-6)


def test_trust_constr_recovers_from_infeasible_fixed_start():
    """A pin can make h' zero initially without making the fit infeasible."""
    result = optimize(
        make_basis(order=3),
        np.array([0.1, 0.2, 0.4, 0.5, 0.7, 0.9]),
        config=OptimizerConfig(
            solver="trust-constr", fixed_params={1: 5 / 3}, random_state=0
        ),
    )
    assert result.converged
    assert result.theta[1] == 5 / 3
    # Existing BFGS result, independently reproduced against the starting commit.
    np.testing.assert_allclose(result.log_likelihood, -2.95272635, rtol=1e-6)


class TestFixedParamsScipy:
    """``OptimizerConfig.fixed_params`` on the SLSQP and trust-constr paths.

    Both paths reduce the problem to the free subvector (eliminating pinned
    indices entirely) rather than adding equality constraints to scipy —
    that guarantees ``θ[j] == v`` to machine precision regardless of solver
    tolerance, and avoids SLSQP's known weakness with mixed equality +
    inequality systems.  Scope: shift basis only (InteractionBasis stays
    rejected, see :class:`TestFixedParamsAuglag`).
    """

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    def test_fixed_params_pins_theta_index_to_value_exactly(self, solver):
        """Reduction approach: the pinned entry is never optimised over, so
        the returned ``θ[j]`` equals ``v`` to machine precision (tighter than
        the ``1e-8`` tolerance the auglag equality-row path achieves)."""
        cfg = OptimizerConfig(solver=solver, fixed_params={1: 0.3})
        basis = make_basis(order=3)
        y = simple_data(n=60)
        result = optimize(basis, y, config=cfg)
        assert result.theta[1] == 0.3

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    def test_fixed_params_free_theta_matches_auglag(self, solver):
        """Acceptance criterion #1b: with the same pin, the free entries of
        the SLSQP / trust-constr fit agree with the auglag fit to ``rtol=1e-4``.

        This is the substantive correctness check — it proves all three
        solvers are solving the *same* constrained problem (pinned monotone
        likelihood maximisation) rather than three subtly-different
        approximations of it.
        """
        basis = make_basis(order=3)
        y = simple_data(n=60)
        pin = {1: 0.3}

        ref = optimize(
            basis, y, config=OptimizerConfig(solver="auglag", fixed_params=pin)
        )
        got = optimize(
            basis, y, config=OptimizerConfig(solver=solver, fixed_params=pin)
        )

        # Compare on free entries only — pinned index is trivially equal.
        free_mask = np.ones_like(ref.theta, dtype=bool)
        free_mask[list(pin.keys())] = False
        np.testing.assert_allclose(
            got.theta[free_mask], ref.theta[free_mask], rtol=1e-4
        )

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    def test_fixed_params_multiple_indices(self, solver):
        """Two pinned indices stress the multi-column slicing of the
        constraint matrix.  Both pins must hold exactly and the constraint
        Jacobian must remain consistent across indices (monotonicity still
        applies to the unpinned θ_b entries via the sliced ``A_ineq``).
        """
        basis = make_basis(order=4)  # 5 Bernstein coefficients
        y = simple_data(n=60)
        cfg = OptimizerConfig(solver=solver, fixed_params={0: 0.0, 3: 0.7})
        result = optimize(basis, y, config=cfg)

        assert result.theta[0] == 0.0
        assert result.theta[3] == 0.7
        # Monotonicity must still hold across the full vector — reduction must
        # not have dropped any inequality rows.
        assert np.all(np.diff(result.theta) >= -1e-8), (
            f"non-monotone fit: diffs={np.diff(result.theta)}"
        )

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    def test_fixed_params_stacks_with_lower_upper(self, solver):
        """``lower`` / ``upper`` boundary pins are equality constraints
        emitted by :class:`~mltpy.constraints.BoundaryConstraint`.  When the
        SLSQP / trust-constr branch reduces away ``fixed_params`` indices,
        the boundary equality rows must be sliced through the same shift so
        the pins continue to hold on the reduced subvector."""
        basis = make_basis(order=3)  # 4 Bernstein coefficients
        y = simple_data(n=60)
        cfg = OptimizerConfig(
            solver=solver, lower=0.0, upper=1.0, fixed_params={2: 0.4}
        )
        result = optimize(basis, y, config=cfg)

        # All three pins honoured.  lower/upper pass through scipy's equality
        # constraint machinery (tolerance ~ftol/gtol = config.tol = 1e-8),
        # fixed_params is exact by construction.
        np.testing.assert_allclose(result.theta[0], 0.0, atol=1e-6)
        np.testing.assert_allclose(result.theta[-1], 1.0, atol=1e-6)
        assert result.theta[2] == 0.4

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    @pytest.mark.parametrize("bad_index", [9, -1])
    def test_fixed_params_out_of_range_index_raises(self, solver, bad_index):
        """Index validation runs before scipy is invoked.  Same error text
        (``"out-of-range"``) as the auglag path so user-facing diagnostics
        do not depend on the solver choice."""
        basis = make_basis(order=3)  # total_params = 4 (no covariates)
        y = simple_data(n=40)
        cfg = OptimizerConfig(solver=solver, fixed_params={bad_index: 0.0})
        with pytest.raises(ValueError, match="out-of-range"):
            optimize(basis, y, config=cfg)

    @pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
    def test_fixed_params_empty_dict_is_treated_as_no_pin(self, solver):
        """``{}`` is falsy in Python — the reduction branch short-circuits
        on it and the run reduces to a plain unconstrained-pin scipy fit.
        Verifies no spurious validation error from
        :func:`_fixed_params_split` (which would reject because an empty
        keys() iterable has no out-of-range indices, but should never run)."""
        basis = make_basis(order=3)
        y = simple_data(n=40)
        cfg = OptimizerConfig(solver=solver, fixed_params={})
        result = optimize(basis, y, config=cfg)
        assert result.converged


# ---------------------------------------------------------------------------
# Interaction design reuse (issue #147)
# ---------------------------------------------------------------------------


class TestInteractionDesignReuse:
    """The dense Kronecker designs are built once per fit and then released.

    ``design = a(y) ⊗ b(x)`` and ``d_design = a'(y) ⊗ b(x)`` do not depend on
    θ, so an interaction fit builds them once (one
    :meth:`InteractionBasis.evaluate_with_derivative` call) and reuses them for
    every objective, gradient, infeasibility-penalty and polish-Hessian
    evaluation, instead of rebuilding two dense ``(n, p·q)`` matrices per
    evaluation.  They are not retained once the fit returns.
    """

    @staticmethod
    def _setup(
        scaled: bool,
    ) -> tuple[InteractionBasis, np.ndarray, np.ndarray, np.ndarray | None]:

        rng = np.random.default_rng(20261031)
        n = 300
        X = rng.uniform(-1.0, 1.0, (n, 1))
        y = np.clip(rng.normal(0.4 * X[:, 0], 1.0), -3.9, 3.9)
        basis = InteractionBasis(
            y_basis=BernsteinBasis(order=2, support=(-4.0, 4.0)),
            x_basis=BernsteinBasis(order=1, support=(-1.0, 1.0)),
        )
        scaling = rng.uniform(-1.0, 1.0, (n, 1)) if scaled else None
        return basis, y, X, scaling

    @staticmethod
    def _spy_builds(
        monkeypatch: pytest.MonkeyPatch,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Record every design pair returned by ``evaluate_with_derivative``."""
        built: list[tuple[np.ndarray, np.ndarray]] = []
        original = InteractionBasis.evaluate_with_derivative

        def spy(
            self: InteractionBasis, y: np.ndarray, X: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            out = original(self, y, X)
            built.append(out)
            return out

        monkeypatch.setattr(InteractionBasis, "evaluate_with_derivative", spy)
        return built

    @pytest.mark.parametrize("scaled", [False, True], ids=["unscaled", "scaled"])
    @pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
    def test_optimize_builds_design_once(self, monkeypatch, solver, scaled):
        """One build per ``optimize()`` call, however many evaluations it makes."""
        basis, y, X, scaling = self._setup(scaled)
        built = self._spy_builds(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = optimize(
                basis,
                y,
                X=X,
                config=OptimizerConfig(solver=solver, random_state=0),
                scaling=scaling,
            )
        assert np.isfinite(result.log_likelihood)
        assert len(built) == 1

    def test_polish_hessian_reuses_design(self, monkeypatch):
        """The FD polish Hessian (2m(m+1) likelihood calls each) adds no builds."""
        import mltpy.optimizer as optimizer_module

        basis, y, X, _ = self._setup(scaled=False)
        polish_calls: list[int] = []
        original_polish = optimizer_module.active_set_polish

        def counting_polish(*args, **kwargs):  # type: ignore[no-untyped-def]
            polish_calls.append(1)
            result = original_polish(*args, **kwargs)
            assert result.n_iter >= 1  # the Hessian was evaluated
            return result

        monkeypatch.setattr(optimizer_module, "active_set_polish", counting_polish)
        built = self._spy_builds(monkeypatch)
        optimize(basis, y, X=X, config=OptimizerConfig(random_state=0))
        assert polish_calls == [1]
        assert len(built) == 1

    def test_fit_does_not_retain_designs(self, monkeypatch):
        """Every design built during ``fit()`` is garbage once ``fit()`` returns."""
        import gc
        import weakref

        from mltpy.model import ConditionalTransformationModel

        basis, y, X, _ = self._setup(scaled=False)
        built = self._spy_builds(monkeypatch)
        model = ConditionalTransformationModel(
            basis=basis, optimizer_config=OptimizerConfig(random_state=0)
        )
        model.fit(y, X)
        refs = [weakref.ref(a) for pair in built for a in pair]
        built.clear()
        gc.collect()
        assert refs
        assert all(r() is None for r in refs)


# ---------------------------------------------------------------------------
# Diagnostics describe the returned θ after polish; failures surface (#204)
# ---------------------------------------------------------------------------


def _f_scale_residual(
    result: OptimizationResult,
    basis: BernsteinBasis | InteractionBasis,
    y: np.ndarray,
    X: np.ndarray | None = None,
) -> float:
    """‖∇F(θ) − Aᵀμ/W‖∞ with the reported multipliers at the reported θ."""
    _, grad = negative_log_likelihood(result.theta, basis, y, X, gradient=True)
    assert result.constraint_A_ineq is not None and result.mu_ineq is not None
    resid = (np.asarray(grad) - result.constraint_A_ineq.T @ result.mu_ineq) / len(y)
    return float(np.max(np.abs(resid)))


class TestDiagnosticsAfterPolish:
    """A polished θ is a new candidate with its own KKT value and message."""

    def test_shift_polish_recomputes_kkt(self) -> None:
        """One loose outer step leaves ‖∇F‖ ≈ 1e-2; the active-set polish follows.

        The pre-polish KKT residual must not be reported for the polished θ.
        """
        rng = np.random.default_rng(42)
        y = np.clip(rng.logistic(0.0, 1.0, 300), -5.0, 5.0)
        basis = BernsteinBasis(order=6, support=(-5.0, 5.0))
        loose = AugLagOptions(
            outer_tol=1e-1,
            max_outer_iter=1,
            inner_options={"maxiter": 20, "gtol": 1e-2, "ftol": 1e-3},
        )
        unpolished = optimize(
            basis,
            y,
            config=OptimizerConfig(auglag_options=loose, polish=False, max_restarts=0),
        )
        result = optimize(
            basis, y, config=OptimizerConfig(auglag_options=loose, max_restarts=0)
        )
        assert unpolished.kkt_residual is not None and result.kkt_residual is not None
        assert "active-set polish" in result.solver_message
        assert "moved θ" in result.solver_message
        assert unpolished.solver_message in result.solver_message
        # Before: KKT residual ≈ 1e-2; after the Newton polish: round-off.
        assert result.kkt_residual < 1e-3 * unpolished.kkt_residual
        # The test sums ∇NLL/n in another order than the library's unit-sum
        # weights: at round-off the two residuals differ by a few ulps of 1.
        assert _f_scale_residual(result, basis, y) <= (
            result.kkt_residual * (1 + 1e-9) + 1e-15
        )

    def test_interaction_polish_cannot_replace_verified_point(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A polish that moves θ off the optimum cannot replace a verified fit."""
        import mltpy.optimizer as opt
        from mltpy._polish import PolishResult

        rng = np.random.default_rng(2)
        x = rng.uniform(0.0, 1.0, 400)
        y = np.clip(rng.normal(0.0, 1.0, 400) + x, -4.0, 5.0)
        X = x[:, None]
        basis = InteractionBasis(make_basis(3, (-4.0, 5.0)), make_basis(1))

        # Shift every column up by 1e-3: monotone and feasible, not stationary.
        def shifted(problem, theta):  # type: ignore[no-untyped-def]
            return PolishResult(
                theta=theta + 1e-3,
                converged=True,
                reason="stub",
                n_iter=1,
                working=np.zeros(0, dtype=np.intp),
                multipliers_ineq=np.zeros(0),
                multipliers_eq=np.zeros(0),
                n_added=0,
                n_released=0,
                price=0.0,
            )

        monkeypatch.setattr(opt, "active_set_polish", shifted)
        result = optimize(basis, y, X, config=OptimizerConfig(random_state=0))
        assert result.kkt_residual is not None
        assert "polish" not in result.solver_message
        assert result.kkt_residual < 1e-6
        np.testing.assert_allclose(
            _f_scale_residual(result, basis, y, X),
            result.kkt_residual,
            rtol=1e-9,
            atol=1e-15,
        )
        assert result.converged

    def test_increment_reevaluate_keeps_theta_and_certifies_kkt(self) -> None:
        """Scaled exponential route: diagnostics in increment coordinates."""
        from mltpy.constraints import ConstraintMatrices
        from mltpy.optimizer import _increment_auglag

        center = np.array([0.5, 0.2, 1.0])

        def obj(t: np.ndarray) -> tuple[float, np.ndarray]:
            d = t - center
            return 0.5 * float(d @ d), d.copy()

        cm = ConstraintMatrices(
            A_ineq=MonotonicityConstraint(3).as_matrix(),
            b_ineq=np.zeros(2),
            C_eq=np.zeros((0, 3)),
            d_eq=np.zeros(0),
        )
        run, reevaluate = _increment_auglag(obj, cm, None, 3, 3, AugLagOptions())
        solved = run(np.array([0.0, 1.0, 2.0]))
        assert solved.converged
        theta = solved.theta + np.array([0.1, 0.3, 0.2])
        out = reevaluate(theta, solved)
        np.testing.assert_array_equal(out.theta, theta)
        # δ = Tθ with T the first-difference map; ∇_δ F = T⁻ᵀ∇_θ F.
        T_inv = np.tril(np.ones((3, 3)))
        grad_d = T_inv.T @ obj(theta)[1]
        resid = grad_d - (cm.A_ineq @ T_inv).T @ out.mu_ineq
        resid = resid - out.nu_lower + out.nu_upper
        assert np.max(np.abs(resid)) <= out.kkt_residual
        assert out.kkt_residual > 1e-2

    def test_auglag_linalg_error_reaches_solver_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(*args: object, **kwargs: object) -> None:
            raise np.linalg.LinAlgError("injected singular matrix")

        monkeypatch.setattr("mltpy._auglag.minimize", broken)
        config = OptimizerConfig(max_restarts=0, random_state=0)
        raw = optimize(
            make_basis(), simple_data(), config=replace(config, polish=False)
        )
        assert not raw.converged and raw.raw_success is False
        # The active-set polish (ADR 0008) is a new candidate: from auglag's
        # unmoved start it reaches a point the gate verifies, while the raw
        # status and the inner failure stay on the result.
        polished = optimize(make_basis(), simple_data(), config=config)
        assert polished.converged and polished.raw_success is False
        for result in (raw, polished):
            assert "raised LinAlgError at outer iteration 1" in result.solver_message
            assert "injected singular matrix" in result.solver_message
            assert "Maximum outer iterations" not in result.solver_message


def test_interaction_barrier_bias_case_is_reported_truthfully() -> None:
    """The audit's interaction_exp_offset_cubic case (#174 finding 5, #204).

    Interaction trust-constr runs on BFGS and so takes no small initial barrier
    (the shift path pairs it with the exact Hessian; on BFGS it leaves support
    rows infeasible here). Its support rows are dependent; the gate called it
    inconclusive on rank until ADR 0015 and now verifies it under MFCQ. The
    estimate must agree with SLSQP's.
    """
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 0.4, 200)
    y = rng.uniform(0.05, 0.95, 200)
    basis = InteractionBasis(make_basis(3), make_basis(2))
    fits = {
        solver: optimize(
            basis,
            y,
            x[:, None],
            config=OptimizerConfig(solver=solver, random_state=0),
            offset=-(x**3),
            base_distribution="exponential",
        )
        for solver in ("trust-constr", "slsqp")
    }
    result = fits["trust-constr"]
    assert result.verification is not None
    assert result.verification["verdict"] == "verified"
    assert result.verification["constraint_qualification"] == "MFCQ"
    assert result.converged
    np.testing.assert_allclose(
        result.log_likelihood, fits["slsqp"].log_likelihood, rtol=1e-10
    )


# ---------------------------------------------------------------------------
# Empty input (#250)
# ---------------------------------------------------------------------------

_SOLVERS = ("auglag", "slsqp", "trust-constr")
_EMPTY = np.zeros(0)
_EMPTY_Y = {
    "array": lambda: _EMPTY,
    "exact": lambda: CensoredData.from_exact(_EMPTY),
    "right": lambda: CensoredData.right_censored(_EMPTY, np.zeros(0, dtype=bool)),
    "interval": lambda: CensoredData.interval_censored(_EMPTY, _EMPTY),
    "left_truncated": lambda: CensoredData.left_truncated(_EMPTY, _EMPTY),
}
_EMPTY_MESSAGE = (
    r"y must contain at least one observation \(expected n ≥ 1\), got n = 0"
)


@pytest.mark.parametrize("solver", _SOLVERS)
@pytest.mark.parametrize("kind", list(_EMPTY_Y))
@pytest.mark.parametrize("base", ["normal", "exponential"])
@pytest.mark.parametrize("with_x", [False, True])
def test_empty_y_raises_value_error_on_shift_path(solver, kind, base, with_x):
    """Zero observations are bad input, not a division by zero (#250)."""
    with pytest.raises(ValueError, match=_EMPTY_MESSAGE):
        optimize(
            BernsteinBasis(order=2, support=(0.0, 2.0)),
            _EMPTY_Y[kind](),
            X=np.zeros((0, 1)) if with_x else None,
            config=OptimizerConfig(solver=solver),
            base_distribution=base,
        )


@pytest.mark.parametrize("solver", _SOLVERS)
@pytest.mark.parametrize("kind", ["array", "exact", "interval"])
def test_empty_y_raises_value_error_on_interaction_path(solver, kind):
    """The interaction path rejects empty input before its exact-data check."""
    basis = InteractionBasis(BernsteinBasis(3, (0.0, 1.0)), OneHotBasis(K=2))
    with pytest.raises(ValueError, match=_EMPTY_MESSAGE):
        optimize(
            basis,
            _EMPTY_Y[kind](),
            X=np.zeros((0, 1)),
            config=OptimizerConfig(solver=solver),
        )


@pytest.mark.parametrize("solver", _SOLVERS)
@pytest.mark.parametrize("kind", ["array", "right"])
def test_empty_y_raises_when_every_coefficient_is_pinned(solver, kind):
    """The all-fixed short-circuit returned a 'fit' of zero rows (#250)."""
    config = OptimizerConfig(solver=solver, fixed_params={0: -1.0, 1: 0.0, 2: 1.0})
    with pytest.raises(ValueError, match=_EMPTY_MESSAGE):
        optimize(
            BernsteinBasis(order=2, support=(0.0, 2.0)),
            _EMPTY_Y[kind](),
            config=config,
        )


@pytest.mark.parametrize("solver", _SOLVERS)
def test_empty_y_is_checked_before_weights_and_config(solver):
    """Emptiness is checked first, before weights and config are read."""
    config = OptimizerConfig(solver=solver, search_budget=0)
    with pytest.raises(ValueError, match=_EMPTY_MESSAGE):
        optimize(
            BernsteinBasis(order=2, support=(0.0, 2.0)),
            _EMPTY,
            config=config,
            weights=np.zeros(0),
        )


@pytest.mark.parametrize("solver", _SOLVERS)
def test_single_observation_passes_the_empty_check(solver):
    """n = 1 is the boundary: it passes the check and is fitted."""
    result = optimize(
        BernsteinBasis(order=1, support=(0.0, 2.0)),
        np.array([1.0]),
        config=OptimizerConfig(solver=solver, random_state=0),
    )
    assert np.isfinite(result.log_likelihood)


# ---------------------------------------------------------------------------
# OptimizationResult.fixed_coefficients (#299)
# ---------------------------------------------------------------------------
# Every result carries its fit's fixed coefficients (ADR 0010): the user's
# pins, the squeezed and the forced coefficients, exactly FitRows.pins.


def _pinned_normal_fit(solver: str) -> OptimizationResult:
    """θ0 = −3 by ``lower``; θ2 = θ4 = 0.5 squeeze θ3 (Decision 9)."""
    y = np.random.default_rng(299).normal(size=80)
    return optimize(
        BernsteinBasis(order=5, support=(-4.0, 4.0)),
        y,
        config=OptimizerConfig(
            solver=solver, lower=-3.0, fixed_params={2: 0.5, 4: 0.5}, random_state=0
        ),
    )


def _forced_exponential_fit(solver: str) -> OptimizationResult:
    """θ1 pinned on the support floor 0 forces θ0 = 0 (Decision 10)."""
    y = np.random.default_rng(299).exponential(size=60)
    return optimize(
        BernsteinBasis(order=3, support=(0.0, float(y.max()) + 0.1)),
        y,
        config=OptimizerConfig(solver=solver, fixed_params={1: 0.0}, random_state=0),
        base_distribution="exponential",
    )


def _assert_pins(result: OptimizationResult, expected: dict[int, float]) -> None:
    pins = result.fixed_coefficients
    assert dict(pins) == expected
    assert list(pins) == sorted(expected)
    assert all(type(k) is int and type(v) is float for k, v in pins.items())


class TestFixedCoefficients:
    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_user_and_squeezed_pins(self, solver):
        result = _pinned_normal_fit(solver)
        assert result.solver == solver
        _assert_pins(result, {0: -3.0, 2: 0.5, 3: 0.5, 4: 0.5})

    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_forced_pins(self, solver):
        result = _forced_exponential_fit(solver)
        assert result.solver == solver
        _assert_pins(result, {0: 0.0, 1: 0.0})

    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_all_fixed_path_runs_no_solver(self, solver):
        """Decision 8: every coefficient pinned, no solver run."""
        pins = {0: -1.0, 1: 0.0, 2: 1.0}
        result = optimize(
            BernsteinBasis(order=2, support=(-2.0, 2.0)),
            np.linspace(-1.0, 1.0, 20),
            config=OptimizerConfig(solver=solver, fixed_params=pins),
        )
        assert result.solver is None
        _assert_pins(result, pins)

    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_unpinned_fit_is_empty(self, solver):
        result = optimize(
            BernsteinBasis(order=3, support=(-4.0, 4.0)),
            np.random.default_rng(1).normal(size=40),
            config=OptimizerConfig(solver=solver, random_state=0),
        )
        _assert_pins(result, {})

    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_interaction_fit_is_empty(self, solver):
        rng = np.random.default_rng(1)
        y = rng.uniform(0.05, 0.95, 40)
        group = (np.arange(40) % 2).astype(float)[:, None]
        basis = InteractionBasis(BernsteinBasis(3, (0.0, 1.0)), OneHotBasis(K=2))
        result = optimize(
            basis, y, X=group, config=OptimizerConfig(solver=solver, random_state=0)
        )
        _assert_pins(result, {})

    def test_equals_the_problem_rows_pins(self, monkeypatch):
        """The mapping is a copy of FitRows.pins, not the dict itself."""
        import mltpy.optimizer as opt

        built = []
        real_build = opt._ShiftProblem.build

        def spy(*args, **kwargs):
            built.append(real_build(*args, **kwargs))
            return built[-1]

        monkeypatch.setattr(opt._ShiftProblem, "build", spy)
        result = _forced_exponential_fit("auglag")
        (problem,) = built
        assert dict(result.fixed_coefficients) == problem.rows.pins
        assert result.fixed_coefficients is not problem.rows.pins

    def test_is_read_only(self):
        pins = _pinned_normal_fit("auglag").fixed_coefficients
        with pytest.raises(TypeError):
            pins[0] = 1.0  # type: ignore[index]
        with pytest.raises(TypeError):
            del pins[0]  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            pins.update({5: 1.0})  # type: ignore[attr-defined]

    def test_holds_plain_values_only(self):
        """Nothing of the fit's rows or problem is kept alive (#297)."""
        import gc

        pins = _pinned_normal_fit("auglag").fixed_coefficients
        (inner,) = (r for r in gc.get_referents(pins) if isinstance(r, dict))
        assert all(type(r) in (int, float) for r in gc.get_referents(inner))

    def test_survives_copy_and_pickle(self):
        import copy
        import pickle

        result = _pinned_normal_fit("auglag")
        expected = {0: -3.0, 2: 0.5, 3: 0.5, 4: 0.5}
        assert dict(copy.deepcopy(result).fixed_coefficients) == expected
        assert dict(pickle.loads(pickle.dumps(result)).fixed_coefficients) == expected

    def test_default_is_empty(self):
        result = OptimizationResult(
            theta=np.zeros(2),
            log_likelihood=0.0,
            converged=True,
            n_iter=0,
            n_restarts=0,
            solver_message="",
        )
        assert dict(result.fixed_coefficients) == {}
