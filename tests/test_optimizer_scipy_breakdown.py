"""SciPy's arithmetic overflowing inside one attempt (#282).

On a far excursion trust-constr can square a finite but huge gradient. Its own
linear algebra then refuses the overflowed operand with a bare ``ValueError``.
That is a numerical failure of the attempt, never an error of the caller.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from numpy.linalg import LinAlgError
from numpy.testing import assert_allclose, assert_array_equal

import mltpy._attempt as attempt
import mltpy.optimizer as opt
from mltpy import (
    ConditionalTransformationModel,
    ConvergenceWarning,
    OptimizerConfig,
)
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.variables import CensoredData

NONFINITE = "array must not contain infs or NaNs"
# The pinned value of θ0 whose trust-constr refit overflows on the witness.
WITNESS_PIN = 17.733452373204017


@lru_cache(maxsize=None)
def _witness(solver: str) -> ConditionalTransformationModel:
    """40 left-truncated Gumbel responses with one covariate (#282)."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(800, 1))
    y = 0.5 * x[:, 0] - np.log(rng.exponential(size=800))
    left = rng.normal(-0.5, 0.8, size=800)
    keep = np.flatnonzero(y > left)[:40]
    y, left, x = y[keep], left[keep], x[keep]
    support = (float(min(y.min(), left.min())) - 1, float(y.max()) + 1)
    model = ConditionalTransformationModel(
        BernsteinBasis(order=4, support=support),
        base_distribution="max_extreme_value",
        optimizer_config=OptimizerConfig(
            solver=solver,  # type: ignore[arg-type]
            random_state=0,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(CensoredData(exact=y, lower=y, upper=y, trunc_lower=left), X=x)


def _breaking(
    when: Callable[[int, str], bool], message: str = NONFINITE
) -> tuple[Callable[..., Any], list[str]]:
    """``minimize`` that raises ``ValueError(message)`` on the calls ``when`` names."""
    real = attempt.minimize
    calls: list[str] = []

    def run(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["method"])
        if when(len(calls), kwargs["method"]):
            raise ValueError(message)
        return real(*args, **kwargs)

    return run, calls


def _small_fit(solver: str, interaction: bool, **config: Any) -> Any:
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
        config=OptimizerConfig(
            solver=solver,  # type: ignore[arg-type]
            random_state=0,
            **config,
        ),
    )


# ---------------------------------------------------------------------------
# The witness
# ---------------------------------------------------------------------------


def test_witness_refit_survives_the_overflow() -> None:
    """The refit that raised ``ValueError`` finds auglag's maximum."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ll = _witness("trust-constr")._profile_loglik_at(0, WITNESS_PIN)
        reference = _witness("auglag")._profile_loglik_at(0, WITNESS_PIN)
    assert_allclose(ll, reference, rtol=1e-9)


def _outlier_fit(
    solver: str, fixed_params: dict[int, float] | None = None
) -> ConditionalTransformationModel:
    """40 Gumbel responses; one covariate value is larger than 100."""
    rng = np.random.default_rng([0, 3, 4])
    x = rng.normal(size=(40, 1))
    y = 0.5 * x[:, 0] + rng.gumbel(size=40)
    x[0, 0] = 10.0 ** rng.uniform(2, 6)
    model = ConditionalTransformationModel(
        BernsteinBasis(order=4, support=(float(y.min() - 1), float(y.max() + 1))),
        base_distribution="max_extreme_value",
        optimizer_config=OptimizerConfig(
            solver=solver,  # type: ignore[arg-type]
            random_state=0,
            fixed_params=fixed_params,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(y, X=x)


def test_profile_interval_survives_the_overflow() -> None:
    """A broken refit on the way leaves a correct interval."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = _outlier_fit("trust-constr").confint(type="profile", parm=[4])
        reference = _outlier_fit("auglag").confint(type="profile", parm=[4])
    assert np.isfinite(ours).all()
    assert_allclose(ours, reference, rtol=1e-5, atol=1e-8)


def test_pinned_fit_survives_the_overflow() -> None:
    """``fit()`` runs the same solver path, and a user's own pin reaches it."""
    pin = {4: -3.1048878652891823}
    ours = _outlier_fit("trust-constr", pin).result_
    reference = _outlier_fit("auglag", pin).result_
    assert ours is not None and reference is not None
    assert ours.converged
    assert_allclose(ours.log_likelihood, reference.log_likelihood, rtol=1e-9)


# ---------------------------------------------------------------------------
# Every SciPy path counts the breakdown as a failed attempt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
def test_broken_attempt_is_skipped(
    solver: str, interaction: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = _small_fit(solver, interaction)
    run, _ = _breaking(lambda call, _: call == 1)
    monkeypatch.setattr("mltpy._attempt.minimize", run)
    result = _small_fit(solver, interaction)
    assert result.search is not None
    assert result.search.statuses[0] == "failed"
    assert result.converged and result.n_restarts == 1
    assert_allclose(result.log_likelihood, clean.log_likelihood, rtol=1e-9)


@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
def test_fit_without_a_surviving_attempt_is_a_convergence_failure(
    solver: str, interaction: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, calls = _breaking(lambda *_: True)
    monkeypatch.setattr("mltpy._attempt.minimize", run)
    with pytest.raises(RuntimeError, match=f"{solver} broke down numerically"):
        _small_fit(solver, interaction, max_restarts=2)
    assert calls == [solver] * 3


def test_broken_refinement_keeps_the_raw_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _small_fit("trust-constr", False, polish=False)
    run, calls = _breaking(lambda _, method: method == "slsqp")
    monkeypatch.setattr("mltpy._attempt.minimize", run)
    result = _small_fit("trust-constr", False, max_restarts=0)
    assert calls == ["trust-constr", "slsqp"]
    assert_array_equal(result.theta, raw.theta)


def test_breakdown_is_chained_from_scipys_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _ = _breaking(lambda *_: True)
    monkeypatch.setattr("mltpy._attempt.minimize", run)
    with pytest.raises(LinAlgError, match="expected finite operands") as caught:
        opt._minimize(lambda t: t @ t, np.zeros(2), method="trust-constr")
    assert str(caught.value.__cause__) == NONFINITE


# ---------------------------------------------------------------------------
# Profile intervals: the existing parm rules
# ---------------------------------------------------------------------------


def test_profile_side_without_a_surviving_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _witness("trust-constr")
    run, _ = _breaking(lambda *_: True)
    monkeypatch.setattr("mltpy._attempt.minimize", run)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(RuntimeError, match="inner-fit failure for parameter 0"):
            model.confint(type="profile", parm=[0])
        with pytest.warns(ConvergenceWarning, match="broke down numerically"):
            intervals = model.confint(type="profile")
    assert intervals.shape == (6, 2)
    assert np.isnan(intervals).all()


# ---------------------------------------------------------------------------
# Argument errors still propagate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
def test_other_value_errors_propagate(
    solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, calls = _breaking(lambda *_: True, message="x0 has the wrong shape")
    monkeypatch.setattr("mltpy._attempt.minimize", run)
    with pytest.raises(ValueError, match="^x0 has the wrong shape$") as caught:
        _small_fit(solver, False)
    assert type(caught.value) is ValueError
    assert calls == [solver]


def test_other_value_errors_leave_profile_confint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _witness("trust-constr")
    run, _ = _breaking(lambda *_: True, message="x0 has the wrong shape")
    monkeypatch.setattr("mltpy._attempt.minimize", run)
    with pytest.raises(ValueError, match="^x0 has the wrong shape$"):
        model.confint(type="profile")
