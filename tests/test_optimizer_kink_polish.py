"""The kink-aware active-set polish on Laplace kink fits (ADR 0008).

Amendment of 2026-12-08: on a Laplace kink fit every usable attempt of every
solver is polished with kink rows held at ``h = 0`` (after any SLSQP
refinement), and a converged polish competes with the attempt's point. The
returned points are judged with the test checker's ``accept`` against the
independent oracle, whose kink certificate (ADR 0017) is the acceptance
evidence for a point on the kink.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any  # heterogeneous captured gate calls

import _likelihood_oracle as O
import _solver_checker as S
import numpy as np
import pytest
from numpy.testing import assert_allclose
from test_solver_checker import LAD_X, LAD_Y, lad_optimum

import mltpy._attempt as attempt
import mltpy.optimizer as opt
from mltpy._polish import PolishProblem
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.optimizer import OptimizerConfig, optimize
from mltpy.variables import CensoredData, CensoringType

SOLVERS = ["auglag", "slsqp", "trust-constr"]


@pytest.fixture
def gate_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Every ``_verify_point`` call of a fit: (θ, objective, cm, anchor, W)."""
    calls: list[tuple[Any, ...]] = []
    original = opt._verify_point

    def capture(theta: Any, objective: Any, cm: Any, anchor: Any, W: Any, **k: Any):
        calls.append((np.array(theta), objective, cm, np.array(anchor), float(W)))
        return original(theta, objective, cm, anchor, W, **k)

    monkeypatch.setattr(opt, "_verify_point", capture)
    return calls


@pytest.fixture
def polish_problems(monkeypatch: pytest.MonkeyPatch) -> list[PolishProblem]:
    """Every problem handed to the active-set polish during a fit."""
    seen: list[PolishProblem] = []
    original = opt.active_set_polish

    def capture(problem: PolishProblem, theta0: Any, **k: Any) -> Any:
        seen.append(problem)
        return original(problem, theta0, **k)

    monkeypatch.setattr(opt, "active_set_polish", capture)
    monkeypatch.setattr(attempt, "active_set_polish", capture)
    return seen


def _judge(
    design: O.Design | O.InteractionDesign,
    theta: Any,
    calls: list[tuple[Any, ...]],
) -> dict[str, Any]:
    """The checker's four verdicts at the returned θ, on the gate's rows."""
    point = next(c for c in reversed(calls) if np.array_equal(c[0], theta))
    _, objective, cm, anchor, W = point
    F = (lambda t: O.mean_nll(design, t)) if isinstance(design, O.Design) else design.F

    def independent(t: Any) -> tuple[float, Any]:
        # Laplace is not analytic in θ: Richardson, never a complex step.
        return float(np.real(F(t))) * W, O.grad_richardson(F, t) * W

    h = np.abs(S._exact_h(design, theta))
    prob = S.Problem(
        W,
        objective,
        independent,
        cm.A_ineq,
        cm.b_ineq,
        cm.C_eq,
        cm.d_eq,
        anchor,
        nl=cm.nonlinear_ineq,
        nonsmooth=bool(np.any(h <= S.KINK_BAND)),
        definition=design,
    )
    return S.accept(prob, theta)


def _fit(solver: str, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optimize(
            config=OptimizerConfig(solver=solver, random_state=0),  # type: ignore[arg-type]
            base_distribution="laplace",
            **kwargs,
        )


# ---------------------------------------------------------------------------
# The convex LAD design: a known optimum on the kink
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", SOLVERS)
def test_convex_lad_mle_is_reached_and_certified(
    solver: str, gate_calls: list[tuple[Any, ...]]
) -> None:
    """The exact MLE (an LP vertex, two rows on the kink) on every solver."""
    theta_star, rows = lad_optimum()
    r = _fit(
        solver,
        basis=BernsteinBasis(1, (0.0, 1.0)),
        y=LAD_Y,
        X=LAD_X[:, None],
        censoring=CensoringType.NONE,
    )
    assert_allclose(r.theta, theta_star, rtol=1e-12, atol=1e-12)
    assert "kink rows" in r.solver_message
    # The library issues the kink certificate (ADR 0018), and the test checker
    # certifies the same point.
    assert r.converged and r.n_restarts == 0
    assert r.verification["certificate"] == "kink"
    for row in r.verification["per_threshold"].values():
        assert row["kink_rows"].tolist() == rows.tolist()
    design = O.Design(
        "laplace", 1, (0.0, 1.0), LAD_Y.copy(), LAD_Y.copy(), LAD_Y.copy(),
        X=LAD_X[:, None],
    )  # fmt: skip
    h = np.abs(S._exact_h(design, r.theta))
    assert np.flatnonzero(h <= 1e-12).tolist() == rows.tolist()
    out = _judge(design, r.theta, gate_calls)
    assert out["kink"]["verdict"] == "certified"
    assert out["accepted"]


# ---------------------------------------------------------------------------
# Scaled and interaction kink rows
# ---------------------------------------------------------------------------


def _latent(seed: int, n: int) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    y = np.exp(0.3 * x[:, 0] - 0.2 * x[:, 1] + 0.5 * rng.laplace(size=n))
    return y, x


def _on_kink(design: O.Design | O.InteractionDesign, theta: Any) -> int:
    """Rows the oracle puts within 1e-12 of h = 0."""
    return int(np.sum(np.abs(S._exact_h(design, theta)) <= 1e-12))


# On these two designs the oracle's h and the library's can round to opposite
# signs at |h| ~ 1e-16; the certificate's roundoff rule (ADR 0017, amendment
# of 2026-12-09, #275) takes the library's sign there, so every solver's
# vertex is certified.


def test_scaled_kink_fit_reaches_the_same_vertex_on_every_solver(
    gate_calls: list[tuple[Any, ...]],
) -> None:
    y, x = _latent(1, 100)
    support = (0.95 * float(y.min()), 1.05 * float(y.max()))
    design = O.Design(
        "laplace", 4, support, y.copy(), y.copy(), y.copy(), X=x, Xs=x[:, :1]
    )
    values = []
    for solver in SOLVERS:
        gate_calls.clear()
        r = _fit(
            solver,
            basis=BernsteinBasis(4, support),
            y=y,
            X=x,
            scaling=x[:, :1],
            censoring=CensoringType.NONE,
        )
        assert "kink rows" in r.solver_message
        assert _on_kink(design, r.theta) == 3
        out = _judge(design, r.theta, gate_calls)
        assert (out["kink"]["verdict"], out["kink"]["reasons"]) == ("certified", [])
        values.append(-r.log_likelihood / y.size)
    assert max(values) - min(values) <= 1e-12


def test_interaction_kink_fit_reaches_the_same_vertex_on_every_solver(
    polish_problems: list[PolishProblem], gate_calls: list[tuple[Any, ...]]
) -> None:
    y, x = _latent(3, 100)
    support = (0.95 * float(y.min()), 1.05 * float(y.max()))
    xs = np.clip(x[:, :1], -2.9, 2.9)
    basis = InteractionBasis(BernsteinBasis(4, support), BernsteinBasis(1, (-3, 3)))
    a, ad = O.bernstein(y, 4, support)
    bx, _ = O.bernstein(xs[:, 0], 1, (-3.0, 3.0))
    design = O.InteractionDesign("laplace", a, ad, bx)
    values = []
    for solver in SOLVERS:
        polish_problems.clear()
        gate_calls.clear()
        r = _fit(solver, basis=basis, y=y, X=xs, censoring=CensoringType.NONE)
        assert polish_problems and all(p.kink is not None for p in polish_problems)
        assert "kink rows" in r.solver_message
        assert _on_kink(design, r.theta) == 3
        out = _judge(design, r.theta, gate_calls)
        assert (out["kink"]["verdict"], out["kink"]["reasons"]) == ("certified", [])
        values.append(-r.log_likelihood / y.size)
    assert max(values) - min(values) <= 1e-12


# ---------------------------------------------------------------------------
# Which fits are kink fits, and which rows are kink rows
# ---------------------------------------------------------------------------


def test_pinned_constant_row_is_not_a_kink_row(
    polish_problems: list[PolishProblem],
) -> None:
    """With both basis coefficients pinned, a row with x = 0 is constant."""
    x = LAD_X.copy()
    x[4] = 0.0
    theta_star, _ = lad_optimum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimize(
            BernsteinBasis(1, (0.0, 1.0)),
            LAD_Y,
            X=x[:, None],
            censoring=CensoringType.NONE,
            base_distribution="laplace",
            config=OptimizerConfig(
                random_state=0, fixed_params={0: theta_star[0], 1: theta_star[1]}
            ),
        )
    assert polish_problems
    for problem in polish_problems:
        assert problem.kink is not None
        assert 4 not in problem.kink.rows.tolist()  # type: ignore[attr-defined]
        assert problem.kink.rows.size == LAD_Y.size - 1  # type: ignore[attr-defined]


@pytest.mark.parametrize("solver", SOLVERS)
def test_censored_only_laplace_fit_keeps_the_active_set_polish(
    solver: str, polish_problems: list[PolishProblem]
) -> None:
    y, x = _latent(5, 60)
    cd = CensoredData(
        exact=np.full(y.size, np.nan), lower=0.9 * y, upper=np.full(y.size, np.inf)
    )
    support = (0.5 * float(y.min()), 1.05 * float(y.max()))
    _fit(
        solver,
        basis=BernsteinBasis(3, support),
        y=cd,
        X=x,
        censoring=CensoringType.RIGHT,
    )
    assert all(p.kink is None for p in polish_problems)


def test_polish_off_disables_the_kink_polish(
    polish_problems: list[PolishProblem],
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimize(
            BernsteinBasis(1, (0.0, 1.0)),
            LAD_Y,
            X=LAD_X[:, None],
            censoring=CensoringType.NONE,
            base_distribution="laplace",
            config=OptimizerConfig(solver="slsqp", random_state=0, polish=False),
        )
    assert polish_problems == []


@pytest.mark.parametrize(
    ("solver", "offered"),
    [("auglag", True), ("slsqp", False), ("trust-constr", False)],
)
def test_candidate_without_kink_rows_is_offered_only_where_the_plain_polish_runs(
    solver: str, offered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kink-aware polish that settles with no kink row is the plain polish.

    ADR 0008, amendment of 2026-12-08 (development record): on attempts the
    plain polish would not run on (refined SciPy attempts), such a candidate
    is not offered, so a refined point is not slid along a flat direction.
    auglag polishes every attempt, so there it competes as before.
    """
    original = opt.active_set_polish

    def without_kink_rows(problem: PolishProblem, theta0: Any, **k: Any) -> Any:
        res = original(problem, theta0, **k)
        empty = np.zeros(0, dtype=np.intp)
        return replace(res, kink_working=empty, multipliers_kink=np.zeros(0))

    monkeypatch.setattr(opt, "active_set_polish", without_kink_rows)
    monkeypatch.setattr(attempt, "active_set_polish", without_kink_rows)
    r = _fit(
        solver,
        basis=BernsteinBasis(1, (0.0, 1.0)),
        y=LAD_Y,
        X=LAD_X[:, None],
        censoring=CensoringType.NONE,
    )
    assert "kink rows" not in r.solver_message
    assert ("active-set polish" in r.solver_message) is offered
