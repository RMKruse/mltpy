"""Scripted attempts for the restart loop and for ``finish_attempt`` (#328)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

import mltpy.optimizer as opt
from mltpy._attempt import (
    REAL_SOLVERS,
    Candidate,
    _AuglagContext,
    _ScipyContext,
)
from mltpy._auglag import AugLagResult
from mltpy._polish import PolishProblem, PolishResult

Arr = np.ndarray


def evidence(verdict: str, primal: float = 0.0) -> dict[str, Any]:
    """The gate evidence the ranking reads."""
    return {"verdict": verdict, "primal_violation": primal, "reason": verdict}


@dataclass(frozen=True, eq=False)
class Outcome:
    """What one scripted attempt produces: its original NLL (or the error its
    evaluation raises), the gate's evidence and the raw backend status."""

    nll: float | Exception
    verification: dict[str, Any]
    raw_success: bool = True
    name: str = "scripted"


def scripted_restart_loop(
    outcomes: Sequence[Outcome | Exception],
    config: opt.OptimizerConfig,
    *,
    start: Arr | None = None,
    perturb: Callable[[Arr], Arr] = lambda t: t,
    search: Any = None,
) -> tuple[tuple[Outcome, float, int], list[Arr]]:
    """Run ``_restart_loop`` on ``outcomes``, one per attempt in order.

    An exception in ``outcomes`` is raised by the attempt itself. Each
    candidate's θ is its index, through which the likelihood and the gate find
    its outcome. Returns ``(selected outcome, NLL, retries)`` and the starts
    the attempts ran from.
    """
    calls: list[Arr] = []

    def at(theta: Arr) -> Outcome:
        out = outcomes[int(theta[0])]
        assert isinstance(out, Outcome)
        return out

    def run(theta: Arr) -> Candidate:
        index = len(calls)
        calls.append(theta.copy())
        out = outcomes[index]
        if isinstance(out, Exception):
            raise out
        return Candidate(
            theta=np.array([float(index)]),
            solver="slsqp",
            raw_message=out.name,
            raw_success=out.raw_success,
        )

    def true_nll(theta: Arr) -> float:
        nll = at(theta).nll
        if isinstance(nll, Exception):
            raise nll
        return nll

    best, nll, retries = opt._restart_loop(
        np.zeros(1) if start is None else start,
        config,
        perturb,
        run,
        true_nll,
        lambda t: at(t).verification,
        search=search,
    )
    return (at(best.theta), nll, retries), calls


def scipy_context(**fields: Any) -> _ScipyContext:
    """A SciPy attempt's context; by default trust-constr with no polish."""
    defaults: dict[str, Any] = dict(
        solver="trust-constr",
        true_nll=lambda t: 0.0,
        verify=lambda t: evidence("rejected"),
        weight_sum=1.0,
        polish_problem=None,
        kink_problem=None,
        polish=True,
        max_iter=10,
        tol=1e-12,
        objective=lambda t: (0.0, np.zeros_like(t)),
        jac=True,
        constraints=[],
        support_rows=False,
        solvers=REAL_SOLVERS,
    )
    return _ScipyContext(**(defaults | fields))


def auglag_context(**fields: Any) -> _AuglagContext:
    """An auglag attempt's context; its re-evaluation keeps the diagnostics."""
    defaults: dict[str, Any] = dict(
        solver="auglag",
        true_nll=lambda t: 0.0,
        verify=lambda t: evidence("rejected"),
        weight_sum=1.0,
        polish_problem=None,
        kink_problem=None,
        reevaluate=lambda t, result: result,
    )
    return _AuglagContext(**(defaults | fields))


def auglag_raw(theta: Any, **fields: Any) -> AugLagResult:
    """An unconverged raw auglag result at ``theta``, without rows."""
    defaults: dict[str, Any] = dict(
        theta=np.asarray(theta, dtype=np.float64),
        fun=0.0,
        n_outer_iter=1,
        n_inner_iter=2,
        converged=False,
        kkt_residual=0.0,
        message="raw",
        lambda_eq=np.zeros(0),
        mu_ineq=np.zeros(0),
        rho_final=1.0,
    )
    return AugLagResult(**(defaults | fields))


def dummy_problem(n: int) -> PolishProblem:
    """A polish problem that is never evaluated (``active_set_polish`` is stubbed)."""
    return PolishProblem(
        fun=lambda t: (0.0, np.zeros(n)),
        hess=lambda t: np.eye(n),
        A=np.zeros((0, n)),
        b=np.zeros(0),
        C=np.zeros((0, n)),
        d=np.zeros(0),
    )


def polish_stub(theta: Any) -> PolishResult:
    """A converged active-set polish that proposes ``theta``."""
    return PolishResult(
        theta=np.asarray(theta, dtype=np.float64).copy(),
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
