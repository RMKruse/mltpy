"""Profile intervals on likelihoods with several local maxima (#280, ADR 0019).

Truncation makes the likelihood nonconvex, so a pinned refit can land in
another basin than the fit. trust-constr lost its warm start that way, and on
every solver a jump between two basins can pass for a profile crossing.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

import mltpy.optimizer as opt
from mltpy import (
    ConditionalTransformationModel,
    OptimizerConfig,
)
from mltpy._attempt import Candidate
from mltpy.basis import BernsteinBasis
from mltpy.variables import CensoredData

SOLVERS = ["auglag", "slsqp", "trust-constr"]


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

    def spy(raw: OptimizeResult, start: object, ctx: Any) -> Candidate:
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
# Jumps on a fit (the rules: test_profile.py, ADR 0019, Decisions 2-4)
# ---------------------------------------------------------------------------


def test_jump_on_the_default_solver_is_reported() -> None:
    """auglag returned 1.69 as the upper end of θ₁, where f jumps from −3.66
    to 0.21: the better maximum was nowhere near its crossing."""
    model = _fit(5, "auglag")
    assert model.result_ is not None and model.result_.converged
    with pytest.raises(
        RuntimeError, match=r"parameter 1 on the upper side: the profile jumps"
    ):
        model.confint(parm=[1], type="profile")
