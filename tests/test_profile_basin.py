"""Profile intervals on likelihoods with several local maxima (#280, ADR 0019).

Truncation makes the likelihood nonconvex, so a pinned refit can land in
another basin than the fit. trust-constr lost its warm start that way, and on
every solver a jump between two basins can pass for a profile crossing.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

import mltpy.optimizer as opt
from mltpy import (
    ConditionalTransformationModel,
    ConvergenceWarning,
    OptimizerConfig,
)
from mltpy.basis import BernsteinBasis
from mltpy.variables import CensoredData

SOLVERS = ["auglag", "slsqp", "trust-constr"]
CRIT = 3.841458820694124


def _truncated_laplace(seed: int) -> tuple[np.ndarray, CensoredData]:
    """40 left-truncated Laplace responses with one covariate."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(160, 1))
    y = 0.5 * x[:, 0] + rng.laplace(size=160)
    left = rng.normal(-0.5, 0.8, size=160)
    keep = np.flatnonzero(y > left)[:40]
    y, left = y[keep], left[keep]
    return x[keep], CensoredData(exact=y, lower=y, upper=y, trunc_lower=left)


@lru_cache(maxsize=None)
def _fit(seed: int, solver: str, polish: bool = True) -> ConditionalTransformationModel:
    x, y = _truncated_laplace(seed)
    model = ConditionalTransformationModel(
        BernsteinBasis(order=4, support=(-6.0, 9.0)),
        base_distribution="laplace",
        optimizer_config=OptimizerConfig(
            solver=solver,  # type: ignore[arg-type]
            random_state=0,
            polish=polish,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(y, X=x)


# ---------------------------------------------------------------------------
# The warm start of a refit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", SOLVERS)
def test_refit_at_the_estimate_keeps_the_fitted_basin(solver: str) -> None:
    """θ̂ is feasible for the refit pinned at θ̂_j, so ℓ_p(θ̂_j) ≥ ℓ̂.

    trust-constr fell short by 0.42, 0.11 and 1.01 nats on coefficients 1, 2
    and 5: SciPy starts each slack at max(−1.5·c, 1), so the tied rows of θ̂
    made its warm start infeasible by 1 each.
    """
    model = _fit(9, solver)
    assert model.theta_ is not None and model.result_ is not None
    assert model.result_.converged
    for j, value in enumerate(model.theta_):
        shortfall = model.result_.log_likelihood - model._profile_loglik_at(j, value)
        assert shortfall <= 1e-9, (j, shortfall)


@pytest.mark.parametrize("polish", [True, False])
def test_warm_start_runs_only_on_a_callers_start(
    polish: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only trust-constr refits compete with a start; a plain fit does not.

    Every attempt is finished by :func:`~mltpy._attempt.finish_attempt`; the
    path hands it the caller's start only on a refit, where the polished
    start replaces trust-constr's point.
    """
    model = _fit(9, "trust-constr", polish)
    assert model.theta_ is not None and model.result_ is not None
    seen: list[tuple[bool, bool]] = []
    real = opt.finish_attempt

    def spy(raw: OptimizeResult, start: object, ctx: Any) -> OptimizeResult:
        out = real(raw, start, ctx)  # type: ignore[arg-type]
        replaced = "replaced by the polished warm start" in str(out.message)
        seen.append((ctx.warm_start is not None, replaced))
        return out

    monkeypatch.setattr(opt, "finish_attempt", spy)
    x, y = _truncated_laplace(9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt.optimize(
            model.basis,
            y,
            X=x,
            base_distribution="laplace",
            config=OptimizerConfig(solver="trust-constr", random_state=0),
        )
    assert seen and not any(warm or replaced for warm, replaced in seen)
    if model.result_.converged:
        seen.clear()
        model._profile_loglik_at(5, float(model.theta_[5]))
        assert seen[0] == (True, True)


# ---------------------------------------------------------------------------
# The root search
# ---------------------------------------------------------------------------


def _root(
    f: Callable[[float], float], side: str, *, strict: bool = True, **kwargs: float
) -> float:
    model = ConditionalTransformationModel(BernsteinBasis(order=3, support=(0, 1)))
    return model._profile_root(
        f,
        anchor=0.0,
        step=1.0,
        j=2,
        side=side,  # type: ignore[arg-type]
        strict=strict,
        **kwargs,
    )


def _jump(at: float, inside: float, outside: float) -> Callable[[float], float]:
    """``x² − CRIT`` near 0, then ``inside`` until ``at`` and ``outside``."""

    def f(v: float) -> float:
        if abs(v) > at:
            return outside
        return max(v * v - CRIT, inside) if v else -CRIT

    return f


@pytest.mark.parametrize("side", ["lower", "upper"])
@pytest.mark.parametrize(
    ("inside", "outside"), [(-1.2, 1.2), (-3.0, 0.05), (-0.2, 40.0)]
)
def test_jump_is_an_inner_fit_failure(side: str, inside: float, outside: float) -> None:
    """A jump over zero is no endpoint, however close to zero it lands."""
    f = _jump(1.3, inside, outside)
    with pytest.raises(
        RuntimeError,
        match=rf"parameter 2 on the {side} side: the profile jumps at theta\[2\]=",
    ):
        _root(f, side)
    with pytest.warns(ConvergenceWarning, match="different local maxima"):
        assert math.isnan(_root(f, side, strict=False))


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_small_jump_keeps_its_endpoint(side: str) -> None:
    """Within 0.1 of the crossing the jump is the endpoint (documented)."""
    root = _root(_jump(1.3, -0.05, 2.0), side)
    assert abs(root) == pytest.approx(1.3, abs=2e-6)


@pytest.mark.parametrize("half_width", [1.0, 1e-3, 1e-6, 1e-7])
def test_steep_continuous_profile_is_not_a_jump(half_width: float) -> None:
    """Below brentq's absolute tolerance the residual is large at a true
    crossing; the finer bracket tells it from a jump."""
    root = _root(lambda v: CRIT * ((v / half_width) ** 2 - 1.0), "upper")
    assert root == pytest.approx(half_width, abs=2e-6)


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_refit_short_at_the_anchor_is_not_a_brentq_error(side: str) -> None:
    """f(θ̂_j) > 0 left brentq without a sign change (a bare ValueError)."""

    def f(v: float) -> float:
        return 10.0

    with pytest.raises(RuntimeError, match="left the fitted basin"):
        _root(f, side)
    with pytest.warns(ConvergenceWarning, match="left the fitted basin"):
        assert math.isnan(_root(f, side, strict=False))


def test_anchor_shortfall_above_the_tolerance_fails() -> None:
    """The anchor may sit above −crit by the caller's tolerance only."""

    def f(v: float) -> float:
        return v * v - 2.0

    assert _root(f, "upper", anchor_max=-1.9) == pytest.approx(math.sqrt(2.0))
    with pytest.raises(RuntimeError, match="left the fitted basin"):
        _root(f, "upper", anchor_max=-2.1)


def test_no_refit_is_repeated() -> None:
    """brentq re-evaluates the bracket's ends; their refits are reused."""
    seen: list[float] = []

    def f(v: float) -> float:
        seen.append(v)
        return v * v - CRIT

    _root(f, "upper")
    assert len(seen) == len(set(seen))


def test_shortfall_at_the_estimate_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Above 1e-4 nats per unit weight, with either ``parm`` rule."""
    model = _fit(9, "slsqp")
    assert model.theta_ is not None and model.result_ is not None
    theta, ll_hat = model.theta_, model.result_.log_likelihood
    tolerance = 1e-4 * 40

    def use(shortfall: float) -> None:
        def loglik(j: int, v: float) -> float:
            return ll_hat - shortfall - 0.5 * ((v - theta[j]) / 0.3) ** 2

        monkeypatch.setattr(model, "_profile_loglik_at", loglik)

    use(0.5 * tolerance)
    assert np.isfinite(model.confint(parm=[5], type="profile")).all()
    use(2.0 * tolerance)
    with pytest.raises(RuntimeError, match="left the fitted basin"):
        model.confint(parm=[5], type="profile")
    with pytest.warns(ConvergenceWarning, match="left the fitted basin"):
        assert np.isnan(model.confint(type="profile")).all()


def test_jump_on_the_default_solver_is_reported() -> None:
    """auglag returned 1.69 as the upper end of θ₁, where f jumps from −3.66
    to 0.21: the better maximum was nowhere near its crossing."""
    model = _fit(5, "auglag")
    assert model.result_ is not None and model.result_.converged
    with pytest.raises(
        RuntimeError, match=r"parameter 1 on the upper side: the profile jumps"
    ):
        model.confint(parm=[1], type="profile")
