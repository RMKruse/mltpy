"""Finishing one SciPy attempt: :mod:`mltpy._attempt` (#298).

The routing table runs :func:`~mltpy._attempt.finish_attempt` on constructed
raw results of two small problems and judges the candidate it returns: its
point, the stages its message names, and the raw status and success it
keeps. The helpers' own unit tests follow.
"""

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import LinearConstraint, OptimizeResult
from test_optimizer_selection import _dummy_problem, _polish_stub, evidence

import mltpy._attempt as attempt
import mltpy.optimizer as opt
from mltpy._attempt import _AttemptContext, _identity, finish_attempt
from mltpy._polish import PolishProblem
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import InfeasibleParameterError

# ---------------------------------------------------------------------------
# The routing table (ADR 0008, ADR 0012)
# ---------------------------------------------------------------------------

# F(θ) = ½‖θ − c‖² + Σ wᵢ|θ₁ − aᵢ| on θ₀ ≥ 0, with W = 1. Without a kink the
# optimum is (0, 2); a kink at 2.5 of weight 1 holds it at (0, 2.5); a kink at
# 5 of weight 0.1 moves it to (0, 2.1) and stays off the working set.
CENTER = np.array([-1.0, 2.0])
SMOOTH_OPTIMUM = np.array([0.0, 2.0])
MAX_ITER = 10
STAGES = ("SLSQP polish", "active-set polish", "kink rows", "warm start")


class _Kink:
    """One Laplace kink candidate ``h(θ) = θ₁ − at`` of weight ``w``."""

    def __init__(self, at: float, w: float) -> None:
        self.at, self.w = at, w

    @property
    def weights(self) -> np.ndarray:
        return np.array([self.w])

    @property
    def curved(self) -> bool:
        return False

    def __call__(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([theta[1] - self.at]), np.array([[0.0, 1.0]])

    def hessian(self, theta: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.zeros((2, 2))


HELD_KINK = (_Kink(2.5, 1.0), np.array([0.0, 2.5]))
FAR_KINK = (_Kink(5.0, 0.1), np.array([0.0, 2.1]))


def _smooth(theta: np.ndarray) -> tuple[float, np.ndarray]:
    return 0.5 * float((theta - CENTER) @ (theta - CENTER)), theta - CENTER


def _context(
    solver: str = "trust-constr",
    *,
    kink: tuple[_Kink, np.ndarray] | None = None,
    support_rows: bool = False,
    rows: int = 1,
    polish: bool = True,
    warm_start: np.ndarray | None = None,
) -> _AttemptContext:
    """The toy fit's context; the gate verifies only the optimum (to 1e-9)."""
    optimum = SMOOTH_OPTIMUM if kink is None else kink[1]

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = _smooth(theta)
        if kink is not None:
            h = theta[1] - kink[0].at
            value += kink[0].w * abs(h)
            grad = grad + np.array([0.0, kink[0].w * np.sign(h)])
        return value, grad

    def verify(theta: np.ndarray) -> Any:
        close = float(np.max(np.abs(theta - optimum))) <= 1e-9
        return {
            "verdict": "verified" if close else "inconclusive",
            "primal_violation": max(0.0, -float(theta[0])),
            "reason": "toy gate",
        }

    def problem(k: _Kink | None) -> PolishProblem:
        return PolishProblem(
            fun=_smooth,
            hess=lambda t: np.eye(2),
            A=np.array([[1.0, 0.0]]),
            b=np.zeros(1),
            C=np.zeros((0, 2)),
            d=np.zeros(0),
            kink=k,
        )

    return _AttemptContext(
        solver=solver,
        polish=polish,
        max_iter=MAX_ITER,
        tol=1e-12,
        objective=objective,
        jac=True,
        # The same row ``rows`` times: only the count reaches the routing.
        constraints=[LinearConstraint(np.tile([1.0, 0.0], (rows, 1)), lb=0.0)],
        to_full=_identity,
        to_free=_identity,
        true_nll=lambda t: objective(t)[0],
        verify=verify,
        weight_sum=1.0,
        polish_problem=(problem(None) if polish and solver == "trust-constr" else None),
        kink_problem=problem(kink[0]) if polish and kink is not None else None,
        support_rows=support_rows,
        warm_start=warm_start,
    )


def _raw(x: Any, *, success: bool = True, nit: int = 5) -> OptimizeResult:
    return OptimizeResult(
        x=np.asarray(x, dtype=np.float64),
        success=success,
        status=1 if success else 0,
        nit=nit,
        message="raw",
    )


NEAR = [1e-3, 2.001]
NEAR_HELD = [1e-3, 2.501]
NEAR_FAR = [1e-3, 2.101]


@pytest.mark.parametrize(
    ("ctx", "raw", "optimum", "stages"),
    [
        # Every attempt of an SLSQP fit without kinks: the refinement or nothing.
        pytest.param(
            _context("slsqp"), _raw(NEAR), SMOOTH_OPTIMUM, ["SLSQP polish"],
            id="slsqp-refined",
        ),
        pytest.param(
            _context("slsqp"), _raw(NEAR, success=False), None, [],
            id="slsqp-raw-failure",
        ),
        pytest.param(
            _context("slsqp", polish=False), _raw(NEAR), None, [],
            id="slsqp-polish-off",
        ),
        # trust-constr without support rows: the refinement where it runs,
        # the polish exactly where it does not (Decision 6).
        pytest.param(
            _context(), _raw(NEAR), SMOOTH_OPTIMUM, ["SLSQP polish"],
            id="trust-constr-refined",
        ),
        pytest.param(
            _context(), _raw(NEAR, success=False), SMOOTH_OPTIMUM,
            ["active-set polish"], id="trust-constr-raw-failure",
        ),
        pytest.param(
            _context(), _raw(NEAR, nit=MAX_ITER), SMOOTH_OPTIMUM,
            ["active-set polish"], id="trust-constr-no-budget",
        ),
        pytest.param(
            _context(rows=1001), _raw(NEAR), SMOOTH_OPTIMUM,
            ["active-set polish"], id="trust-constr-above-1000-rows",
        ),
        pytest.param(
            _context(), _raw(SMOOTH_OPTIMUM, success=False), None, [],
            id="trust-constr-raw-failure-polish-declined",
        ),
        pytest.param(
            _context(polish=False), _raw(NEAR, success=False), None, [],
            id="trust-constr-polish-off",
        ),
        # Support rows: the polish first; the refinement only as its fallback.
        pytest.param(
            _context(support_rows=True), _raw(NEAR), SMOOTH_OPTIMUM,
            ["active-set polish"], id="support-rows-polish-accepted",
        ),
        pytest.param(
            _context(support_rows=True), _raw(SMOOTH_OPTIMUM), SMOOTH_OPTIMUM,
            ["SLSQP polish"], id="support-rows-polish-declined",
        ),
        # Kink fits: the refinement where it runs, then the kink-aware polish.
        pytest.param(
            _context("slsqp", kink=HELD_KINK), _raw(NEAR_HELD), HELD_KINK[1],
            ["SLSQP polish", "active-set polish", "kink rows"],
            id="kink-slsqp-refined",
        ),
        pytest.param(
            _context("slsqp", kink=HELD_KINK), _raw(NEAR_HELD, success=False),
            HELD_KINK[1], ["active-set polish", "kink rows"],
            id="kink-slsqp-raw-failure",
        ),
        pytest.param(
            _context(kink=HELD_KINK), _raw(NEAR_HELD, success=False),
            HELD_KINK[1], ["active-set polish", "kink rows"],
            id="kink-trust-constr-raw-failure",
        ),
        # A kink-aware candidate holding no kink row is the plain polish: it
        # is offered only where the plain polish would run.
        pytest.param(
            _context("slsqp", kink=FAR_KINK), _raw(NEAR_FAR), FAR_KINK[1],
            ["SLSQP polish"], id="far-kink-refined-not-offered",
        ),
        pytest.param(
            _context(kink=FAR_KINK), _raw(NEAR_FAR, success=False), FAR_KINK[1],
            ["active-set polish"], id="far-kink-where-the-plain-polish-runs",
        ),
    ],
)  # fmt: skip
def test_finish_attempt_routing(
    ctx: _AttemptContext,
    raw: OptimizeResult,
    optimum: np.ndarray | None,
    stages: list[str],
) -> None:
    """Which stages finish an attempt, and the candidate they leave."""
    x = raw.x.copy()
    candidate = finish_attempt(raw, np.zeros(2), ctx)
    if not stages:
        assert candidate is raw
        assert_array_equal(candidate.x, x)
        assert candidate.message == "raw"
        return
    assert_allclose(candidate.x, optimum, rtol=0, atol=1e-12)
    assert [s for s in STAGES if s in candidate.message] == stages
    assert candidate.message.startswith(f"{ctx.solver}: raw; ")
    assert candidate.raw_status == raw.status
    assert candidate.raw_success is raw.success


@pytest.mark.parametrize(
    ("raw", "start", "replaced"),
    [
        pytest.param([3.0, 3.0], SMOOTH_OPTIMUM, True, id="start-wins"),
        pytest.param(SMOOTH_OPTIMUM, [3.0, 3.0], False, id="start-loses"),
    ],
)
def test_finish_attempt_warm_start(raw: Any, start: Any, replaced: bool) -> None:
    """A caller's start competes with trust-constr's point (Decision 10)."""
    start = np.asarray(start, dtype=np.float64)
    ctx = _context(polish=False, warm_start=start)
    out = finish_attempt(_raw(raw, success=False), start, ctx)
    assert_array_equal(out.x, start if replaced else raw)
    assert ("warm start" in out.message) is replaced
    if replaced:
        assert out.message == "trust-constr: raw; replaced by the polished warm start."
        assert out.raw_status == 0 and out.raw_success is False


def test_finish_attempt_warm_start_only_from_the_callers_start() -> None:
    """A failure retry's start is not the caller's: nothing competes."""
    ctx = _context(polish=False, warm_start=SMOOTH_OPTIMUM)
    raw = _raw([3.0, 3.0], success=False)
    assert finish_attempt(raw, np.array([1.0, 1.0]), ctx) is raw


# ---------------------------------------------------------------------------
# Both SciPy paths finish their attempts here
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["slsqp", "trust-constr"])
@pytest.mark.parametrize("interaction", [False, True])
def test_stage_text_reaches_the_solver_message(solver: str, interaction: bool) -> None:
    """The returned candidate's stages are the fit's ``solver_message``."""
    rng = np.random.default_rng(5)
    y = rng.uniform(0.05, 0.95, 40)
    X = rng.uniform(-0.5, 0.5, (40, 1))
    basis: Any = BernsteinBasis(2, (0.0, 1.0))
    if interaction:
        basis = InteractionBasis(basis, BernsteinBasis(1, (-0.5, 0.5)))
    result = opt.optimize(
        basis,
        y,
        X,
        offset=np.full(40, 0.5),
        base_distribution="exponential",
        config=opt.OptimizerConfig(solver=solver, random_state=0),  # type: ignore[arg-type]
    )
    stage = "active-set polish" if solver == "trust-constr" else "SLSQP polish"
    assert result.solver_message.startswith(f"{solver}: ")
    assert stage in result.solver_message


# ---------------------------------------------------------------------------
# The helpers
# ---------------------------------------------------------------------------


def _trust_constr_raw(theta):
    return OptimizeResult(
        x=np.asarray(theta, dtype=np.float64),
        nit=3,
        success=True,
        status=2,
        message="xtol",
    )


@pytest.mark.parametrize(
    "nll,primal", [(0.0, 2e-8), (np.inf, 0.0), (np.nan, 0.0), ("raises", 0.0)]
)
def test_trust_constr_polish_skips_an_unusable_raw_point(nll, primal, monkeypatch):
    """ADR 0012, Decision 3: only a usable candidate is polished."""

    def never(*args):
        raise AssertionError("an unusable raw point must not be polished")

    def score(t):
        if nll == "raises":
            raise InfeasibleParameterError("h' <= 0")
        return nll

    monkeypatch.setattr("mltpy._attempt.active_set_polish", never)
    raw = _trust_constr_raw([0.0])
    result = attempt._polish_scipy_attempt(
        raw,
        _dummy_problem(1),
        solver="trust-constr",
        true_nll=score,
        verification_fn=lambda t: evidence("rejected", primal),
        weight_sum=1.0,
    )
    assert result is raw


@pytest.mark.parametrize(
    "outcome", ["not converged", "InfeasibleParameterError", "LinAlgError", "unchanged"]
)
def test_trust_constr_polish_without_a_candidate_keeps_the_raw_point(
    outcome, monkeypatch
):
    """A non-converged or failed polish proposes nothing; θ, status and message stay."""

    def polish(*args):
        if outcome == "InfeasibleParameterError":
            raise InfeasibleParameterError("trial outside the domain")
        if outcome == "LinAlgError":
            raise np.linalg.LinAlgError("singular")
        if outcome == "unchanged":
            return _polish_stub([0.0])
        return replace(_polish_stub([1.0]), converged=False, reason="iteration limit")

    monkeypatch.setattr("mltpy._attempt.active_set_polish", polish)
    raw = _trust_constr_raw([0.0])
    result = attempt._polish_scipy_attempt(
        raw,
        _dummy_problem(1),
        solver="trust-constr",
        true_nll=lambda t: float(t[0] ** 2) - 1.0 if t[0] == 0 else -5.0,
        verification_fn=lambda t: evidence("verified" if t[0] else "rejected"),
        weight_sum=1.0,
    )
    assert result is raw


def test_trust_constr_polish_allowance_is_the_feasibility_price(monkeypatch):
    """Within one class the polished NLL may exceed the raw one by W·(price + 1e-12)."""
    weight_sum, price = 50.0, 1e-6

    def run(excess):
        monkeypatch.setattr(
            "mltpy._attempt.active_set_polish",
            lambda *a: replace(_polish_stub([1.0]), price=price),
        )
        return attempt._polish_scipy_attempt(
            _trust_constr_raw([0.0]),
            _dummy_problem(1),
            solver="trust-constr",
            true_nll=lambda t: excess if t[0] else 0.0,
            verification_fn=lambda t: evidence("inconclusive"),
            weight_sum=weight_sum,
        ).x

    allowance = weight_sum * (price + 1e-12)
    assert_array_equal(run(0.99 * allowance), [1.0])
    assert_array_equal(run(1.01 * allowance), [0.0])


def test_trust_constr_polish_restores_eliminated_pins_exactly(monkeypatch):
    """The polish works on full θ; the free vector maps back with exact pins."""
    pinned = 0.3
    polished = np.array([0.5 + 1e-17, pinned + 4e-17, 1.5])

    def to_full(x):
        return np.array([x[0], pinned, x[1]])

    seen = []

    def polish(problem, theta0):
        seen.append(theta0.copy())
        return _polish_stub(polished)

    monkeypatch.setattr("mltpy._attempt.active_set_polish", polish)
    result = attempt._polish_scipy_attempt(
        _trust_constr_raw([0.4, 1.4]),
        _dummy_problem(3),
        solver="trust-constr",
        true_nll=lambda t: -float(t[2]),
        verification_fn=lambda t: evidence("inconclusive"),
        weight_sum=1.0,
        to_full=to_full,
        to_free=lambda t: t[[0, 2]],
    )
    assert_array_equal(seen[0], [0.4, pinned, 1.4])
    assert_array_equal(result.x, polished[[0, 2]])
    assert to_full(result.x)[1] == pinned


@pytest.mark.parametrize(
    "case",
    ["better", "worse", "infeasible", "undefined", "nonfinite", "failed", "linalg"],
)
def test_polish_keeps_only_valid_improvements(case, monkeypatch):
    initial = OptimizeResult(x=np.array([1.0]), nit=4, success=True, message="initial")
    endpoint = {"worse": 2.0, "infeasible": -0.5}.get(case, 0.5)
    constraints = [{"type": "ineq", "fun": lambda t: t, "jac": lambda t: np.eye(1)}]

    def score(t):
        if t[0] == 0.5 and case == "undefined":
            raise InfeasibleParameterError("undefined test likelihood")
        return np.nan if t[0] == 0.5 and case == "nonfinite" else float(t @ t)

    def solve(fun, x, **kwargs):
        assert kwargs["options"] == {"maxiter": 6, "ftol": 1e-12}
        if case == "linalg":
            raise np.linalg.LinAlgError("test failure")
        return OptimizeResult(
            x=np.array([endpoint]), nit=2, success=case != "failed", message="polished"
        )

    monkeypatch.setattr("mltpy._attempt.minimize", solve)
    result = attempt._scipy_polish(
        initial,
        score,
        score,
        constraints,
        True,
        lambda t: {
            "verdict": "rejected",
            "primal_violation": max(0.0, -t[0]),
            "reason": "synthetic certificate",
        },
        solver="slsqp",
        polish=True,
        max_iter=10,
        tol=1e-12,
    )
    assert_allclose(result.x, [0.5 if case in ("better", "failed") else 1.0])
    assert result.nit == (4 if case == "linalg" else 6)
    assert (
        "polish" in result.message
        if case in ("better", "failed")
        else result.message == "initial"
    )


@pytest.mark.parametrize("case", ["disabled", "budget", "failed", "large"])
def test_polish_preserves_disabled_failed_and_budget_exits(case, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("polish exceeded the requested scope or budget")

    monkeypatch.setattr("mltpy._attempt.minimize", unexpected)
    initial = OptimizeResult(x=np.ones(1), nit=4, success=case != "failed")
    constraints = (
        [{"type": "ineq", "fun": lambda t: np.ones(1001)}] if case == "large" else []
    )
    assert (
        attempt._scipy_polish(
            initial,
            unexpected,
            unexpected,
            constraints,
            True,
            unexpected,
            solver="slsqp",
            polish=case != "disabled",
            max_iter=4 if case == "budget" else 10,
            tol=1e-12,
        )
        is initial
    )


def test_refinement_skips_above_1000_rows() -> None:
    """The row cap of the SLSQP refinement, shared with the polish trigger."""
    result = OptimizeResult(x=np.zeros(2), success=True, nit=0)
    config = {"polish": True, "max_iter": 1000}
    rows = [
        LinearConstraint(np.ones((600, 2)), lb=0.0),
        {"type": "ineq", "fun": lambda t: np.zeros(400)},
    ]
    assert not attempt._refinement_skips(result, rows, **config)
    rows.append(LinearConstraint(np.ones((1, 2)), lb=0.0))
    assert attempt._refinement_skips(result, rows, **config)
    assert attempt._refinement_skips(result, [], polish=False, max_iter=1000)


def _compete(
    nll: Callable[[float], float], verified: Callable[[float], bool]
) -> tuple[OptimizeResult, OptimizeResult]:
    """trust-constr's point 1.0 against the warm start 0.0, weight 100."""
    result = OptimizeResult(
        x=np.array([1.0]), success=True, status=1, nit=7, message="done"
    )
    out = attempt._warm_start_competes(
        result,
        np.array([0.0]),
        None,
        true_nll=lambda t: nll(float(t[0])),
        verification_fn=lambda t: {
            "verdict": "verified" if verified(float(t[0])) else "rejected",
            "reason": "",
            "primal_violation": 0.0,
        },
        weight_sum=100.0,
        to_full=lambda t: t,
        to_free=lambda t: t,
    )
    return result, out


@pytest.mark.parametrize(
    ("gain", "start_verified", "solver_verified", "replaced"),
    [
        (1.0, True, True, True),
        (1e-5, True, True, True),
        (1e-7, True, True, False),  # one basin: below 1e-8 per unit weight
        (0.0, True, True, False),
        (-1.0, True, True, False),
        (-1.0, True, False, True),  # a better certificate class
        (1.0, False, True, False),  # a worse one
        (math.nan, True, True, False),  # the start cannot be scored
    ],
)
def test_warm_start_competition(
    gain: float, start_verified: bool, solver_verified: bool, replaced: bool
) -> None:
    """Certificate class first, then NLL by more than 1e-8 per unit weight."""
    result, out = _compete(
        lambda t: 50.0 - (gain if t == 0.0 else 0.0),
        lambda t: start_verified if t == 0.0 else solver_verified,
    )
    if not replaced:
        assert out is result
        return
    assert out.x[0] == 0.0
    assert out.raw_status == 1 and out.raw_success and out.nit == 7
    assert out.message == "trust-constr: done; replaced by the polished warm start."
