"""An exact Hessian that is undefined at a trust-constr iterate (#284).

trust-constr keeps the constraints only through its slacks, so an iterate can
break monotonicity. The likelihood is undefined there: the objective returns a
finite penalty, but there is no Hessian to return. That is a numerical failure
of the attempt, never an error of the caller.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from numpy.linalg import LinAlgError
from numpy.testing import assert_allclose
from scipy.stats import chi2

import mltpy.optimizer as opt
from mltpy import (
    CompetingSolutionsWarning,
    ConditionalTransformationModel,
    ConvergenceWarning,
    OptimizerConfig,
)
from mltpy._attempt import REAL_SOLVERS, _minimize, using_solvers
from mltpy._profile import InnerFitFailure
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.likelihood import InfeasibleParameterError
from mltpy.variables import CensoredData, CensoringType


@lru_cache(maxsize=None)
def _witness(solver: str) -> ConditionalTransformationModel:
    """40 interval-censored Gumbel responses with one covariate (#284)."""
    rng = np.random.default_rng([40, 6, 1])
    x = rng.normal(size=(40, 1))
    y = 0.5 * x[:, 0] + rng.gumbel(size=40)
    support = (float(y.min() - 1), float(y.max() + 1))
    w = rng.uniform(0.01, 0.5, size=40)
    data = CensoredData(
        exact=np.full(40, np.nan),
        lower=np.maximum(y - w, support[0] + 1e-9),
        upper=np.minimum(y + w, support[1] - 1e-9),
    )
    model = ConditionalTransformationModel(
        BernsteinBasis(order=6, support=support),
        base_distribution="max_extreme_value",
        censoring=CensoringType.INTERVAL,
        optimizer_config=OptimizerConfig(
            solver=solver,  # type: ignore[arg-type]
            random_state=0,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(data, X=x)


def _outlier_interaction_fit(
    solver: str,
) -> tuple[ConditionalTransformationModel, list[type[Warning]]]:
    """Two strata of 12 normal responses with a scale term and one outlier.

    Returns the fitted model and the categories of the warnings ``fit()``
    emitted.
    """
    rng = np.random.default_rng(8)
    stratum = np.tile([0.0, 1.0], 12)[:, None]
    y = rng.normal(size=24)
    y[0] = 30.0
    model = ConditionalTransformationModel(
        InteractionBasis(
            BernsteinBasis(
                order=8, support=(float(y.min() - 0.01), float(y.max() + 0.01))
            ),
            OneHotBasis(K=2),
        ),
        scaling=rng.normal(size=(24, 1)),
        optimizer_config=OptimizerConfig(
            solver=solver,  # type: ignore[arg-type]
            random_state=0,
            search_budget=4,
        ),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(y, X=stratum)
    return model, [w.category for w in caught]


def _small_fit(interaction: bool, **config: Any) -> Any:
    rng = np.random.default_rng(3)
    y = rng.normal(size=60)
    basis: Any = BernsteinBasis(order=3, support=(-4.0, 4.0))
    X = None
    if interaction:
        basis = InteractionBasis(basis, OneHotBasis(K=2))
        X = np.repeat([0.0, 1.0], 30)[:, None]
    return opt.optimize(
        basis,
        y,
        X=X,
        config=OptimizerConfig(solver="trust-constr", random_state=0, **config),
    )


def _breaking_hessian(
    when: Callable[[int], bool],
    error: type[Exception] = InfeasibleParameterError,
) -> tuple[Callable[..., Any], list[int]]:
    """``minimize`` whose exact Hessian raises ``error`` on the runs ``when`` names.

    ``when`` gets the 1-based run number; the returned list holds the runs.
    Only the callback that SciPy receives breaks, not the polish's Hessian. A
    run whose start has no likelihood gets no exact Hessian and is left alone.
    """
    runs: list[int] = []

    def undefined(theta: Any) -> Any:
        raise error("no Hessian here")

    def run(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("hess") is not None:
            runs.append(len(runs) + 1)
            if when(runs[-1]):
                kwargs["hess"] = undefined
        return REAL_SOLVERS.minimize(*args, **kwargs)

    return run, runs


# ---------------------------------------------------------------------------
# The witnesses
# ---------------------------------------------------------------------------


def test_witness_refit_is_an_inner_fit_failure() -> None:
    """No attempt verifies at θ₅'s first lower bracket point, on any solver.
    The refit fails as such, not with the Hessian's error."""
    model = _witness("trust-constr")
    se = model._profile_seed_se()
    assert model.theta_ is not None and se is not None
    with pytest.raises(InnerFitFailure, match=r"pinned refit at theta\[5\]"):
        model._profile_loglik_at(5, float(model.theta_[5] - 3 * se[5]))


def test_witness_intervals_are_complete() -> None:
    """``parm=None`` keeps every side, and they are right. θ₂–θ₆'s lower sides
    were ``nan`` until the search retreated from the failed refit (#286)."""
    model = _witness("trust-constr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", ConvergenceWarning)
        intervals = model.confint(type="profile")
    assert np.isfinite(intervals).all()
    reference = _witness("auglag")
    assert reference.result_ is not None
    ll_hat = reference.result_.log_likelihood
    for j in (0, 5, 7):
        ratio = 2 * (ll_hat - reference._profile_loglik_at(j, intervals[j, 1]))
        assert_allclose(ratio, chi2.ppf(0.95, 1), rtol=1e-6)


def test_interaction_fit_survives_an_undefined_hessian() -> None:
    """``fit()`` itself raised it on the interaction path, from start 4.

    The top coefficients of one stratum sit on a flat ridge: the NLL falls
    from 40.86 at 1e3 to its minimum 39.056 near 1.3e4 with a gradient of at
    most 3.5e-4 on the way, so the gate verifies points short of the maximum,
    and which one a solver stops at depends on gradient rounding. Until #221
    both solvers stopped near 930 (ℓ ≈ −39.180); since then trust-constr
    reaches the minimum and auglag stops at 1230 (ℓ = −39.177). So the
    trust-constr fit must not be worse than auglag's, not equal to it.

    A first-order gate cannot rule out such points (#295): the ridge lies in
    stratum 1, whose data reach only the bottom 12% of the shared support, so
    the top coefficients act on them through Bernstein weights of 6e-5 and
    less. What flags it is the search: both solvers verify two distinct
    objective values and emit ``CompetingSolutionsWarning`` (ADR 0007).
    """
    ours_model, ours_warnings = _outlier_interaction_fit("trust-constr")
    reference_model, reference_warnings = _outlier_interaction_fit("auglag")
    assert CompetingSolutionsWarning in ours_warnings
    assert CompetingSolutionsWarning in reference_warnings
    ours, reference = ours_model.result_, reference_model.result_
    assert ours is not None and ours.search is not None and reference is not None
    assert ours.search.statuses == ("verified", "verified", "verified", "failed")
    assert ours.converged
    assert ours.log_likelihood >= reference.log_likelihood - 1e-5 * abs(
        reference.log_likelihood
    )


# ---------------------------------------------------------------------------
# Both exact-Hessian paths count it as a failed attempt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interaction", [False, True])
def test_undefined_hessian_fails_only_its_attempt(interaction: bool) -> None:
    clean = _small_fit(interaction)
    broken, runs = _breaking_hessian(lambda run: run == 1)
    with using_solvers(replace(REAL_SOLVERS, minimize=broken)):
        result = _small_fit(interaction)
    assert runs == [1, 2]
    assert result.search is not None
    assert result.search.statuses[0] == "failed"
    assert result.converged and result.n_restarts == 1
    assert_allclose(result.log_likelihood, clean.log_likelihood, rtol=1e-9)


@pytest.mark.parametrize("interaction", [False, True])
def test_fit_without_a_surviving_attempt_is_a_convergence_failure(
    interaction: bool, script_solvers: Callable[..., None]
) -> None:
    broken, runs = _breaking_hessian(lambda _: True)
    script_solvers(minimize=broken)
    with pytest.raises(RuntimeError, match="expected a defined exact Hessian"):
        _small_fit(interaction, max_restarts=2)
    assert runs == [1, 2, 3]


def test_failure_is_chained_from_the_likelihoods_error() -> None:
    def undefined(theta: Any) -> Any:
        raise InfeasibleParameterError("no Hessian here")

    with pytest.raises(LinAlgError, match="received none: no Hessian here") as caught:
        _minimize(
            lambda t: (t @ t, 2 * t),
            np.ones(2),
            method="trust-constr",
            jac=True,
            hess=undefined,
            solvers=REAL_SOLVERS,
        )
    assert isinstance(caught.value.__cause__, InfeasibleParameterError)


def test_profile_side_without_a_surviving_attempt() -> None:
    model = _witness("trust-constr")
    broken, _ = _breaking_hessian(lambda _: True)
    scripted = replace(REAL_SOLVERS, minimize=broken)
    with using_solvers(scripted), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(RuntimeError, match="inner-fit failure for parameter 0"):
            model.confint(type="profile", parm=[0])
        with pytest.warns(ConvergenceWarning, match="expected a defined exact Hess"):
            intervals = model.confint(type="profile")
    assert intervals.shape == (8, 2)
    assert np.isnan(intervals[[0, 7]]).all()


# ---------------------------------------------------------------------------
# Argument errors still propagate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("error", [ValueError, TypeError])
def test_other_hessian_errors_propagate(
    error: type[Exception], interaction: bool, script_solvers: Callable[..., None]
) -> None:
    broken, runs = _breaking_hessian(lambda _: True, error)
    script_solvers(minimize=broken)
    with pytest.raises(error, match="^no Hessian here$") as caught:
        _small_fit(interaction)
    assert type(caught.value) is error
    assert runs == [1]


def test_other_hessian_errors_leave_profile_confint() -> None:
    model = _witness("trust-constr")
    broken, _ = _breaking_hessian(lambda _: True, ValueError)
    with using_solvers(replace(REAL_SOLVERS, minimize=broken)):
        with pytest.raises(ValueError, match="^no Hessian here$"):
            model.confint(type="profile")
