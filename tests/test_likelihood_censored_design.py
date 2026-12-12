"""Tests for the per-fit censored design in mltpy.likelihood (#220).

A shift fit prepares its censoring-group masks and row slices once, in a
:class:`~mltpy.likelihood._CensoredDesign`, and its closures pass it to the
likelihood, gradient and Hessian dispatchers. The results must be identical
(``assert_array_equal``, not ``allclose``) to evaluating without it, and the
design must not outlive the fit.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator
from typing import Any  # heterogeneous case records

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from numpy.typing import NDArray

from mltpy import likelihood
from mltpy.basis import BernsteinBasis
from mltpy.likelihood import (
    _CensoredDesign,
    _get_dist,
    _hessian_from_dist,
    _log_likelihood_from_dist,
    _negative_log_likelihood_from_dist,
)
from mltpy.optimizer import OptimizerConfig, _solver_weights, optimize
from mltpy.tram import Coxph
from mltpy.variables import CensoredData, CensoringType

N = 60
KINDS = [
    "exact_array",
    "exact_cd",
    "right",
    "left",
    "interval",
    "interval_only",
    "left_truncated",
    "right_truncated",
    "two_sided_truncated",
]
DISTS = ["normal", "logistic", "min_extreme_value", "exponential", "laplace"]


def _response(kind: str, rng: np.random.Generator) -> tuple[Any, CensoringType]:
    y = np.sort(rng.uniform(0.1, 0.9, N))
    flag = rng.uniform(size=N) < 0.3
    if kind == "exact_array":
        return y, CensoringType.NONE
    if kind == "exact_cd":
        return CensoredData.from_exact(y), CensoringType.NONE
    if kind == "right":
        return CensoredData.right_censored(y, flag), CensoringType.RIGHT
    if kind == "left":
        return CensoredData.left_censored(y, flag), CensoringType.LEFT
    if kind in ("interval", "two_sided_truncated"):
        pick = rng.choice(4, size=N)
        exact = np.where(pick == 0, y, np.nan)
        lower = np.where(pick == 2, -np.inf, np.where(pick == 3, y - 0.05, y))
        upper = np.where(pick == 1, np.inf, np.where(pick == 3, y + 0.05, y))
        if kind == "interval":
            return CensoredData(exact, lower, upper), CensoringType.INTERVAL
        tl = np.where(np.isfinite(lower), lower - 0.04, -np.inf)
        tu = np.where(np.isfinite(upper), upper + 0.04, np.inf)
        tl[rng.uniform(size=N) < 0.3] = -np.inf
        tu[rng.uniform(size=N) < 0.3] = np.inf
        return CensoredData(exact, lower, upper, tl, tu), CensoringType.INTERVAL
    if kind == "interval_only":
        return CensoredData.interval_censored(y - 0.05, y + 0.05), (
            CensoringType.INTERVAL
        )
    if kind == "left_truncated":
        tl = np.where(rng.uniform(size=N) < 0.3, -np.inf, y - 0.08)
        return CensoredData.left_truncated(y, tl, flag), CensoringType.RIGHT
    if kind == "right_truncated":
        cd = CensoredData.left_censored(y, flag)
        tu = np.where(rng.uniform(size=N) < 0.3, np.inf, y + 0.08)
        return CensoredData(cd.exact, cd.lower, cd.upper, trunc_upper=tu), (
            CensoringType.LEFT
        )
    raise AssertionError(kind)


def _case(
    kind: str, *, zero_weights: bool, offset: bool, scaling: bool, seed: int = 3
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    y, censoring = _response(kind, rng)
    X = rng.normal(size=(N, 2))
    weights: NDArray[np.float64] | None = None
    if zero_weights:
        weights = rng.uniform(0.5, 2.0, N)
        weights[rng.choice(N, size=N // 6, replace=False)] = 0.0
    q_s = 1 if scaling else 0
    theta = np.r_[np.linspace(0.2, 2.2, 6), 0.3, -0.2, [0.25] * q_s]
    return {
        "theta": theta,
        "basis": BernsteinBasis(5, (0.0, 1.0)),
        "y": y,
        "X": X,
        "censoring": censoring,
        "weights": weights,
        "offset": rng.normal(scale=0.1, size=N) if offset else None,
        "scaling": X[:, :1].copy() if scaling else None,
    }


def _variant_iter() -> Iterator[Any]:
    for kind in KINDS:
        truncated = "truncated" in kind
        for zero_weights in (False, True):
            for offset in (False, True):
                # Scaling is not supported with truncation.
                for scaling in (False,) if truncated else (False, True):
                    yield pytest.param(
                        kind,
                        zero_weights,
                        offset,
                        scaling,
                        id=f"{kind}-w{zero_weights:d}-o{offset:d}-s{scaling:d}",
                    )


def _variants() -> list[Any]:
    return list(_variant_iter())


def _outcome(fn: Callable[[], Any]) -> Any:
    """``fn()``, or the type and message of the error it raises."""
    try:
        return fn()
    except (ValueError, RuntimeError) as exc:
        return f"{type(exc).__name__}: {exc}"


def _evaluate(
    case: dict[str, Any], dist: str, design: _CensoredDesign | None
) -> list[Any]:
    """NLL and gradient, value-only NLL and ℓ, and the Hessian (or errors)."""
    ops = _get_dist(dist)
    args = (case["theta"], case["basis"], case["y"], case["X"], case["censoring"])
    kw = {k: case[k] for k in ("weights", "offset", "scaling")}
    return [
        _outcome(
            lambda: _negative_log_likelihood_from_dist(
                *args, True, ops, **kw, design=design
            )
        ),
        _outcome(
            lambda: _negative_log_likelihood_from_dist(
                *args, False, ops, **kw, design=design
            )
        ),
        _outcome(lambda: _log_likelihood_from_dist(*args, ops, **kw, design=design)),
        _outcome(lambda: _hessian_from_dist(*args, ops, **kw, design=design)),
    ]


def _assert_identical(got: list[Any], expected: list[Any]) -> None:
    for g, e in zip(got, expected, strict=True):
        if isinstance(e, tuple):
            assert isinstance(g, tuple)
            for gi, ei in zip(g, e, strict=True):
                assert_array_equal(gi, ei)
        else:
            assert_array_equal(g, e)


def _build(case: dict[str, Any]) -> _CensoredDesign:
    return _CensoredDesign.build(
        case["y"],
        case["censoring"],
        case["X"],
        case["weights"],
        case["offset"],
        case["scaling"],
    )


@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize(("kind", "zero_weights", "offset", "scaling"), _variants())
def test_design_reproduces_the_unprepared_evaluation(
    kind: str, zero_weights: bool, offset: bool, scaling: bool, dist: str
) -> None:
    case = _case(kind, zero_weights=zero_weights, offset=offset, scaling=scaling)
    expected = _evaluate(case, dist, None)
    _assert_identical(_evaluate(case, dist, _build(case)), expected)


@pytest.mark.parametrize(("kind", "zero_weights", "offset", "scaling"), _variants())
def test_reweighted_design_reproduces_the_solver_weights(
    kind: str, zero_weights: bool, offset: bool, scaling: bool
) -> None:
    """The unit-sum solver weights share the caller's masks and slices."""
    case = _case(kind, zero_weights=zero_weights, offset=offset, scaling=scaling)
    design = _build(case)
    n = case["X"].shape[0]
    obj_weights, _ = _solver_weights(case["weights"], n)
    obj_case = {**case, "weights": obj_weights}
    reweighted = design.reweighted(obj_weights)
    assert reweighted.groups.exact is None or (
        design.groups.exact is not None
        and reweighted.groups.exact.rows.X is design.groups.exact.rows.X
    )
    _assert_identical(
        _evaluate(obj_case, "normal", reweighted), _evaluate(obj_case, "normal", None)
    )


def test_reweighting_to_other_positive_rows_builds_afresh() -> None:
    case = _case("right", zero_weights=True, offset=True, scaling=False)
    design = _build(case)
    other = np.ones(N)
    reweighted = design.reweighted(other)
    assert reweighted.groups.point is not None
    assert design.groups.point is not None
    assert reweighted.groups.point.rows.X is not design.groups.point.rows.X
    expected = _evaluate({**case, "weights": other}, "logistic", None)
    _assert_identical(
        _evaluate({**case, "weights": other}, "logistic", reweighted), expected
    )


@pytest.mark.parametrize("field", ["weights", "offset", "X", "y"])
def test_design_refuses_inputs_it_was_not_built_from(field: str) -> None:
    case = _case("left_truncated", zero_weights=True, offset=True, scaling=False)
    design = _build(case)
    other = dict(case)
    value = case[field]
    other[field] = (
        CensoredData(value.exact, value.lower, value.upper, value.trunc_lower)
        if field == "y"
        else value.copy()
    )
    ops = _get_dist("normal")
    with pytest.raises(RuntimeError, match="_CensoredDesign was built from"):
        _negative_log_likelihood_from_dist(
            other["theta"],
            other["basis"],
            other["y"],
            other["X"],
            other["censoring"],
            True,
            ops,
            weights=other["weights"],
            offset=other["offset"],
            design=design,
        )


def test_design_of_one_observation() -> None:
    case = _case("right", zero_weights=False, offset=True, scaling=True)
    one = {
        **case,
        "y": CensoredData.right_censored(np.array([0.4]), np.array([True])),
        "X": case["X"][:1],
        "offset": case["offset"][:1],
        "scaling": case["scaling"][:1],
    }
    _assert_identical(
        _evaluate(one, "normal", _build(one)), _evaluate(one, "normal", None)
    )


def test_design_raises_as_the_unprepared_evaluation_does() -> None:
    """An infeasible θ raises the same error with a design as without one."""
    case = _case("interval", zero_weights=True, offset=False, scaling=False)
    case["theta"] = case["theta"].copy()
    case["theta"][2] = -5.0  # breaks monotonicity: h' < 0 on exact rows
    expected = _evaluate(case, "normal", None)
    assert isinstance(expected[0], str)
    _assert_identical(_evaluate(case, "normal", _build(case)), expected)


# ---------------------------------------------------------------------------
# Fits: one preparation per fit, released when it returns
# ---------------------------------------------------------------------------


def _counting(
    monkeypatch: pytest.MonkeyPatch, owner: Any, name: str
) -> Callable[[], int]:
    calls = [0]
    original = getattr(owner, name)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapped)
    return lambda: calls[0]


FITS = [
    pytest.param("right", "min_extreme_value", "auglag", id="right-auglag"),
    pytest.param("interval", "logistic", "trust-constr", id="interval-trust-constr"),
    pytest.param("left", "normal", "slsqp", id="left-slsqp"),
    pytest.param("left_truncated", "normal", "auglag", id="truncated-auglag-K5"),
    pytest.param("exact_cd", "laplace", "auglag", id="laplace-kink-auglag"),
    pytest.param("exact_array", "laplace", "trust-constr", id="laplace-trust-constr"),
]


@pytest.mark.parametrize(("kind", "dist", "solver"), FITS)
def test_a_fit_slices_its_rows_once(
    monkeypatch: pytest.MonkeyPatch, kind: str, dist: str, solver: str
) -> None:
    case = _case(kind, zero_weights=True, offset=True, scaling=False)
    slices = _counting(monkeypatch, likelihood, "_slice_optional")
    _build(case)
    per_build = slices()
    builds = _counting(monkeypatch, _CensoredDesign, "build")
    trunc_builds = _counting(monkeypatch, likelihood._TruncRows, "build")
    before = slices()
    optimize(
        case["basis"],
        case["y"],
        case["X"],
        case["censoring"],
        OptimizerConfig(solver=solver, random_state=0),
        dist,
        weights=case["weights"],
        offset=case["offset"],
    )
    assert builds() == 1
    assert slices() - before == per_build
    assert trunc_builds() == int(kind == "left_truncated")


def _live_designs() -> list[object]:
    gc.collect()
    return [o for o in gc.get_objects() if isinstance(o, _CensoredDesign)]


def test_nothing_holds_the_design_after_a_fit() -> None:
    case = _case("right", zero_weights=True, offset=True, scaling=False)
    assert _live_designs() == []
    result = optimize(
        case["basis"],
        case["y"],
        case["X"],
        case["censoring"],
        OptimizerConfig(random_state=0),
        "min_extreme_value",
        weights=case["weights"],
        offset=case["offset"],
    )
    assert _live_designs() == []
    assert not any(isinstance(v, _CensoredDesign) for v in vars(result).values())


def test_nothing_holds_the_design_after_a_model_fit() -> None:
    rng = np.random.default_rng(5)
    t = rng.exponential(size=80) + 0.1
    X = rng.normal(size=(80, 2))
    y = CensoredData.right_censored(t, rng.uniform(size=80) < 0.3)
    model = Coxph(order=4, support=(0.0, float(t.max()) + 0.1)).fit(y, X)
    assert _live_designs() == []
    assert not any(isinstance(v, _CensoredDesign) for v in vars(model).values())


def test_interval_design_whose_censored_rows_all_have_zero_weight() -> None:
    case = _case("interval", zero_weights=False, offset=True, scaling=False)
    cd = case["y"]
    weights = np.where(cd.is_exact_mask, 1.0, 0.0)
    case["weights"] = weights
    design = _build(case)
    assert design.groups.interval is None
    _assert_identical(
        _evaluate(case, "normal", design), _evaluate(case, "normal", None)
    )


@pytest.mark.parametrize(
    ("built", "used"),
    [("none", "none"), ("none", "array"), ("array", "none")],
)
def test_reweighting_between_unit_and_array_weights(built: str, used: str) -> None:
    """``None`` (unit weights) and a positive array share every row."""
    case = _case("two_sided_truncated", zero_weights=False, offset=True, scaling=False)
    positive = np.random.default_rng(8).uniform(0.5, 2.0, N)
    design = _build({**case, "weights": None if built == "none" else positive})
    target = None if used == "none" else positive / positive.sum()
    reweighted = design.reweighted(target)
    assert design.groups.interval is not None
    assert reweighted.groups.interval is not None
    assert design.groups.interval.both is not None
    assert reweighted.groups.interval.both is not None
    assert reweighted.groups.interval.both.rows.X is design.groups.interval.both.rows.X
    other = {**case, "weights": target}
    _assert_identical(
        _evaluate(other, "normal", reweighted), _evaluate(other, "normal", None)
    )


def test_censored_groups_refuse_the_exact_path() -> None:
    case = _case("right", zero_weights=False, offset=False, scaling=False)
    with pytest.raises(ValueError, match="expected censoring RIGHT, LEFT or INTERVAL"):
        likelihood._censored_groups(
            case["y"], CensoringType.NONE, case["X"], None, None, None
        )
