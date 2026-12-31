"""A fit's frozen problem and its runs (#297).

``_optimize_held`` builds one :class:`~mltpy.optimizer._ShiftProblem` or
:class:`~mltpy.optimizer._InteractionProblem` per fit; each solver call gets a
fresh :class:`~mltpy.optimizer._Run`. The problem's starts are read-only, and
nothing holds the problem once the call returns.
"""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

import mltpy.optimizer as opt
from mltpy import MLT, ConditionalTransformationModel
from mltpy._attempt import REAL_SOLVERS
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.optimizer import OptimizerConfig, optimize
from mltpy.variables import CensoredData

_N = 40


def _y() -> np.ndarray:
    return np.random.default_rng(297).uniform(0.05, 0.95, _N)


def _shift() -> dict[str, Any]:
    return dict(basis=BernsteinBasis(order=4, support=(0.0, 1.0)), y=_y())


def _truncated() -> dict[str, Any]:
    """A truncated exact fit: data-driven start plus linear start (ADR 0013)."""
    y = _y()
    data = CensoredData(
        exact=y.copy(),
        lower=y.copy(),
        upper=y.copy(),
        trunc_lower=np.full(_N, 0.01),
        trunc_upper=np.full(_N, 0.99),
    )
    return dict(basis=BernsteinBasis(order=4, support=(0.0, 1.0)), y=data)


def _interaction() -> dict[str, Any]:
    group = (np.arange(_N) % 2).astype(float)[:, None]
    basis = InteractionBasis(BernsteinBasis(3, (0.0, 1.0)), OneHotBasis(K=2))
    return dict(basis=basis, y=_y(), X=group)


DESIGNS: dict[str, Callable[[], dict[str, Any]]] = {
    "shift": _shift,
    "truncated": _truncated,
    "interaction": _interaction,
}


@pytest.fixture
def problems(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Any]]:
    """Every problem a fit dispatches, held strongly (shift and interaction)."""
    seen: list[Any] = []
    for name in ("_optimize_shift", "_optimize_interaction"):
        real = getattr(opt, name)

        def spy(problem: Any, config: OptimizerConfig, _real: Any = real) -> Any:
            seen.append(problem)
            return _real(problem, config)

        monkeypatch.setattr(opt, name, spy)
    yield seen


@pytest.fixture
def problem_refs(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Any]]:
    """Weak references to every problem a fit dispatches."""
    refs: list[Any] = []
    for name in ("_optimize_shift", "_optimize_interaction"):
        real = getattr(opt, name)

        def spy(problem: Any, config: OptimizerConfig, _real: Any = real) -> Any:
            refs.append(weakref.ref(problem))
            return _real(problem, config)

        monkeypatch.setattr(opt, name, spy)
    yield refs


def _fit(route: str, design: dict[str, Any], **config: Any) -> Any:
    cfg = OptimizerConfig(random_state=0, **config)
    if route == "optimize":
        return optimize(config=cfg, **design)
    basis = design["basis"]
    if isinstance(basis, InteractionBasis):
        model: Any = ConditionalTransformationModel(basis=basis, optimizer_config=cfg)
        return model.fit(design["y"], design["X"])
    model = MLT(order=basis.order, support=basis.support, optimizer_config=cfg)
    return model.fit(design["y"])


@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_problem_starts_are_read_only(name: str, problems: list[Any]) -> None:
    design = DESIGNS[name]()
    optimize(config=OptimizerConfig(random_state=0), **design)
    (problem,) = problems
    arrays = {
        field: getattr(problem, field)
        for field in ("anchor", "start", "linear_start", "search_center")
        if getattr(problem, field, None) is not None
    }
    expected = {
        "shift": {"anchor", "start", "search_center"},
        "truncated": {"anchor", "start", "linear_start", "search_center"},
        "interaction": {"start"},
    }
    assert set(arrays) == expected[name]
    for field, array in arrays.items():
        before = array.copy()
        with pytest.raises(ValueError, match="read-only"):
            array[0] = before[0] + 1.0
        np.testing.assert_array_equal(array, before, err_msg=field)


@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
def test_each_run_gets_a_writable_copy_of_the_start(
    solver: str, problems: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    starts: list[np.ndarray] = []
    target = "_optimize_auglag" if solver == "auglag" else "_optimize_scipy"
    real = getattr(opt, target)

    def spy(problem: Any, run: Any) -> Any:
        starts.append(run.start)
        return real(problem, run)

    monkeypatch.setattr(opt, target, spy)
    optimize(config=OptimizerConfig(solver=solver, random_state=0), **_shift())
    (problem,) = problems
    (start,) = starts
    assert start.flags.writeable
    assert not np.shares_memory(start, problem.start)


# The truncated design's K = 5 search finds two verified basins.
@pytest.mark.filterwarnings("ignore::mltpy.model.CompetingSolutionsWarning")
@pytest.mark.parametrize("route", ["optimize", "fit"])
@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_nothing_holds_the_problem_after_the_call(
    route: str, name: str, problem_refs: list[Any]
) -> None:
    """The problem dies with the call; with gc off, a cycle would keep it."""
    design = DESIGNS[name]()
    gc.collect()
    gc.disable()
    try:
        result = _fit(route, design)
        assert len(problem_refs) == 1
        assert problem_refs[0]() is None
    finally:
        gc.enable()
    assert result is not None


# ---------------------------------------------------------------------------
# One polish builder; the interaction problem's two designs (#327)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base", ["normal", "laplace"])
@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_every_polish_problem_comes_from_one_builder(
    name: str, base: str, problems: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both problems' polish problems are ``_polish_problem``'s, closures and
    all; the interaction problem defines no evaluation of its own."""
    built: list[Any] = []
    real = opt._polish_problem

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = real(*args, **kwargs)
        built.append(out)
        return out

    monkeypatch.setattr(opt, "_polish_problem", spy)
    optimize(
        config=OptimizerConfig(random_state=0),
        base_distribution=base,
        **DESIGNS[name](),
    )
    (problem,) = problems
    polishes = [problem.polish]
    if base == "laplace":
        # Every row is a positive-weight exact row: a Laplace kink fit.
        assert problem.kink_polish is not None
        polishes.append(problem.kink_polish)
    else:
        assert problem.kink_polish is None
    assert [id(p) for p in built] == [id(p) for p in polishes]
    for polish in polishes:
        assert polish.fun.__qualname__.startswith("_polish_problem.")
        assert polish.hess.__qualname__.startswith("_polish_problem.")


def _interaction_weights(weighting: str) -> np.ndarray | None:
    if weighting == "none":
        return None
    weights = np.random.default_rng(327).uniform(0.5, 2.0, _N)
    if weighting == "zero":
        weights[::5] = 0.0
    return weights


@pytest.mark.parametrize("weighting", ["none", "positive", "zero"])
def test_the_interaction_problem_evaluates_two_designs(
    weighting: str, problems: list[Any]
) -> None:
    """The caller's weights for ``original`` and ``true_nll``; the solver
    weights for ``solver_true_nll``, the Hessian and the polish problems."""
    weights = _interaction_weights(weighting)
    optimize(config=OptimizerConfig(random_state=0), weights=weights, **_interaction())
    (problem,) = problems
    design, obj_design, dist = problem.design, problem.obj_design, problem.dist
    obj_weights, weight_sum = opt._solver_weights(weights, _N)
    assert design.weights is weights
    np.testing.assert_array_equal(obj_design.weights, obj_weights)
    assert problem.weight_sum == weight_sum
    # The solver weights share the caller's positive-weight rows.
    assert obj_design.design is design.design
    assert obj_design.d_design is design.d_design
    theta = problem.start
    assert problem.true_nll(theta) == design.nll(theta, dist)
    assert problem.original(theta)[0] == design.nll_and_grad(theta, dist)[0]
    assert problem.solver_true_nll(theta) == obj_design.nll(theta, dist)
    assert problem.polish.fun(theta)[0] == obj_design.nll_and_grad(theta, dist)[0]
    np.testing.assert_array_equal(
        problem.hessian(theta), obj_design.hessian(theta, dist)
    )


def test_interaction_trust_constr_probes_the_solver_weights(
    monkeypatch: pytest.MonkeyPatch, script_solvers: Callable[..., None]
) -> None:
    """The undefined-start probe evaluates the solver weights, as the shift
    path's does, and not the caller's: the first evaluation of the fit, just
    before ``minimize``, is ``solver_true_nll`` at the start."""
    events: list[tuple[str, np.ndarray | None]] = []

    def spying(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def spy(self: Any, theta: np.ndarray) -> Any:
            events.append((name, theta.copy()))
            return real(self, theta)

        return spy

    for name in ("solver_true_nll", "true_nll"):
        real = getattr(opt._InteractionProblem, name)
        monkeypatch.setattr(opt._InteractionProblem, name, spying(name, real))

    def minimize(*args: Any, **kwargs: Any) -> Any:
        events.append(("minimize", None))
        return REAL_SOLVERS.minimize(*args, **kwargs)

    script_solvers(minimize=minimize)
    problems: list[Any] = []
    real_dispatch = opt._optimize_interaction

    def dispatch(problem: Any, config: OptimizerConfig) -> Any:
        problems.append(problem)
        return real_dispatch(problem, config)

    monkeypatch.setattr(opt, "_optimize_interaction", dispatch)
    optimize(
        config=OptimizerConfig(solver="trust-constr", random_state=0),
        weights=_interaction_weights("zero"),
        **_interaction(),
    )
    (problem,) = problems
    (name, theta), (after, _) = events[:2]
    assert (name, after) == ("solver_true_nll", "minimize")
    np.testing.assert_array_equal(theta, problem.start)
