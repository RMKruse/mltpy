"""The solver adapter of :mod:`mltpy._attempt` (#329).

A fit calls SciPy's ``minimize`` and ``auglag_minimize`` only through the
:class:`~mltpy._attempt.Solvers` its run holds. These tests check the holder
that chooses the pair and that a scripted pair reaches every solver call.
"""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import scipy.optimize
from _scripted_attempts import evidence, scipy_context
from numpy.testing import assert_array_equal
from scipy.optimize import OptimizeResult

from mltpy._attempt import (
    REAL_SOLVERS,
    Solvers,
    _minimize,
    finish_attempt,
    solvers_in_use,
    using_solvers,
)
from mltpy._auglag import auglag_minimize
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.likelihood import InfeasibleParameterError
from mltpy.optimizer import OptimizerConfig, optimize
from mltpy.variables import CensoredData, CensoringType


def _unused(*args: object, **kwargs: object) -> None:
    pytest.fail("this solver must not run")


# ---------------------------------------------------------------------------
# The holder
# ---------------------------------------------------------------------------


def test_the_real_pair_is_the_default() -> None:
    assert solvers_in_use() is REAL_SOLVERS
    assert REAL_SOLVERS.minimize is scipy.optimize.minimize
    assert REAL_SOLVERS.auglag is auglag_minimize


def test_the_innermost_pair_wins_and_the_outer_one_returns() -> None:
    outer, inner = Solvers(_unused, _unused), Solvers(_unused, _unused)
    with using_solvers(outer):
        assert solvers_in_use() is outer
        with using_solvers(inner):
            assert solvers_in_use() is inner
        assert solvers_in_use() is outer
    assert solvers_in_use() is REAL_SOLVERS


def test_the_holder_is_reset_after_an_exception() -> None:
    with pytest.raises(KeyError, match="from the block"):
        with using_solvers(Solvers(_unused, _unused)):
            raise KeyError("from the block")
    assert solvers_in_use() is REAL_SOLVERS


# ---------------------------------------------------------------------------
# A scripted pair reaches every solver call
# ---------------------------------------------------------------------------


def _design(interaction: bool) -> tuple[dict[str, Any], np.ndarray]:
    """Four points on ``h(y) = θ0 + (θ1 − θ0)·y`` and the normal MLE, which
    standardises ``y``; the interaction repeats both in two strata."""
    y = np.array([0.2, 0.4, 0.6, 0.8])
    basis = BernsteinBasis(1, (0.0, 1.0))
    optimum = np.array([-y.mean(), 1 - y.mean()]) / y.std()
    if not interaction:
        return dict(basis=basis, y=y), optimum
    strata = np.repeat([0.0, 1.0], len(y))[:, None]
    both = InteractionBasis(basis, OneHotBasis(K=2))
    return dict(basis=both, y=np.tile(y, 2), X=strata), np.repeat(optimum, 2)


@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
def test_a_scripted_minimize_runs_the_attempt(solver: Any, interaction: bool) -> None:
    design, optimum = _design(interaction)
    methods = []

    def minimize(fun: Any, x0: np.ndarray, **kwargs: Any) -> OptimizeResult:
        methods.append(kwargs["method"])
        return OptimizeResult(
            x=optimum.copy(), nit=1, success=True, status=1, message="scripted"
        )

    config = OptimizerConfig(solver=solver, polish=False, random_state=0)
    with using_solvers(Solvers(minimize, _unused)):
        result = optimize(**design, config=config)
    assert methods == [solver]
    assert result.solver_message == "scripted"
    assert_array_equal(result.theta, optimum)


@pytest.mark.parametrize("interaction", [False, True])
@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
def test_a_scripted_minimize_runs_the_refinement(
    solver: Any, interaction: bool
) -> None:
    """The attempt misses the optimum; the refinement's scripted point is it."""
    design, optimum = _design(interaction)
    calls = []

    def minimize(fun: Any, x0: np.ndarray, **kwargs: Any) -> OptimizeResult:
        calls.append(kwargs["method"])
        first = len(calls) == 1
        return OptimizeResult(
            # The offset keeps the slope: the raw point is feasible, not optimal.
            x=optimum + 0.1 * first,
            nit=1,
            success=True,
            status=1,
            message="attempt" if first else "refinement",
        )

    config = OptimizerConfig(solver=solver, random_state=0)
    with using_solvers(Solvers(minimize, _unused)):
        result = optimize(**design, config=config)
    assert calls == [solver, "slsqp"]
    assert result.solver_message == f"{solver}: attempt; SLSQP polish: refinement"
    assert_array_equal(result.theta, optimum)


def test_a_context_built_by_hand_carries_its_own_pair() -> None:
    """``finish_attempt`` refines with its context's pair, not the holder's."""

    def minimize(*args: Any, **kwargs: Any) -> OptimizeResult:
        return OptimizeResult(x=np.zeros(1), nit=1, success=True, message="mine")

    raw = OptimizeResult(x=np.ones(1), nit=1, success=True, status=0, message="raw")
    ctx = scipy_context(
        solver="slsqp",
        true_nll=lambda t: float(t @ t),
        verify=lambda t: evidence("verified"),
        solvers=Solvers(minimize, _unused),
    )
    with using_solvers(Solvers(_unused, _unused)):
        result = finish_attempt(raw, np.ones(1), ctx)
    assert_array_equal(result.theta, [0.0])
    assert result.message == "slsqp: raw; SLSQP polish: mine"


def _marked_auglag(calls: list[Any]) -> Any:
    """The real auglag, its start recorded and its message replaced."""

    def auglag(fun: Any, x0: np.ndarray, **kwargs: Any) -> Any:
        calls.append(kwargs.get("bounds"))
        return replace(REAL_SOLVERS.auglag(fun, x0, **kwargs), message="scripted")

    return auglag


@pytest.mark.parametrize("interaction", [False, True])
def test_a_scripted_auglag_runs_the_attempt(interaction: bool) -> None:
    design, _ = _design(interaction)
    calls: list[Any] = []
    config = OptimizerConfig(solver="auglag", polish=False, random_state=0)
    with using_solvers(Solvers(_unused, _marked_auglag(calls))):
        result = optimize(**design, config=config)
    assert calls == [None]
    assert result.solver_message == "scripted"


def test_a_scripted_auglag_runs_the_increment_solve() -> None:
    """Scaled exponential fits have their own auglag runner, on a box."""
    y = np.array([0.2, 0.4, 0.6, 0.8])
    calls: list[Any] = []
    config = OptimizerConfig(solver="auglag", polish=False, random_state=0)
    with using_solvers(Solvers(_unused, _marked_auglag(calls))):
        result = optimize(
            BernsteinBasis(1, (0.0, 1.0)),
            y,
            scaling=np.array([[-1.0], [1.0], [-1.0], [1.0]]),
            base_distribution="exponential",
            config=config,
        )
    assert calls and all(box is not None for box in calls)
    assert result.solver_message == "scripted"


def test_both_solvers_of_the_fallback_are_scripted() -> None:
    """The ADR 0016 fallback is a new run, and it calls the same pair."""
    mid = np.linspace(0.3, 0.9, 20)
    calls = []

    def auglag(fun: Any, x0: np.ndarray, **kwargs: Any) -> Any:
        calls.append("auglag")
        raise np.linalg.LinAlgError("scripted breakdown")

    def minimize(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["method"])
        return REAL_SOLVERS.minimize(*args, **kwargs)

    config = OptimizerConfig(
        solver="auglag", polish=False, max_restarts=0, random_state=0
    )
    with using_solvers(Solvers(minimize, auglag)):
        result = optimize(
            BernsteinBasis(2, (0.0, 1.0)),
            CensoredData.interval_censored(0.9 * mid, 1.1 * mid),
            censoring=CensoringType.INTERVAL,
            base_distribution="exponential",
            config=config,
        )
    assert calls == ["auglag", "trust-constr"]
    assert result.solver == "trust-constr"


# ---------------------------------------------------------------------------
# What surrounds a solver call stays in place
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        ValueError("array must not contain infs or NaNs"),
        InfeasibleParameterError("no Hessian here"),
    ],
)
def test_a_scripted_breakdown_is_still_a_linalg_error(error: Exception) -> None:
    def minimize(*args: Any, **kwargs: Any) -> None:
        raise error

    scripted = Solvers(minimize, _unused)
    with pytest.raises(np.linalg.LinAlgError, match="slsqp broke down") as caught:
        _minimize(lambda t: t @ t, np.zeros(1), method="slsqp", solvers=scripted)
    assert caught.value.__cause__ is error
    config = OptimizerConfig(solver="slsqp", max_restarts=0, random_state=0)
    with using_solvers(scripted), pytest.raises(RuntimeError, match="broke down"):
        optimize(**_design(False)[0], config=config)


def test_auglag_takes_its_inner_minimize() -> None:
    """Every outer iteration's inner solve goes through ``inner_minimize``."""
    points = iter([np.array([3.0]), np.array([2.0])])
    seen = []

    def inner(fun: Any, x0: np.ndarray, **kwargs: Any) -> OptimizeResult:
        seen.append((float(x0[0]), kwargs["method"]))
        return OptimizeResult(x=next(points), nit=1, success=True, message="inner")

    result = auglag_minimize(
        lambda t: (0.5 * float((t[0] - 2.0) ** 2), t - 2.0),
        np.zeros(1),
        A_ineq=None,
        b_ineq=None,
        C_eq=None,
        d_eq=None,
        inner_minimize=inner,
    )
    assert seen == [(0.0, "L-BFGS-B"), (3.0, "L-BFGS-B")]
    assert result.converged
    assert_array_equal(result.theta, [2.0])
