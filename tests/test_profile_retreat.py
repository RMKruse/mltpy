"""The profile bracket search retreats from a failed point (#286).

ADR 0019, Decisions 5-9. The first bracket point is θ̂_j ± 3·se_j. Where the SE
is large against the profile, the pinned refit fails there although the
endpoint exists, and the side used to be given up.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from functools import lru_cache

import numpy as np
import pytest

import mltpy._profile as _profile
from mltpy import (
    ConditionalTransformationModel,
    ConvergenceWarning,
    OptimizerConfig,
)
from mltpy._profile import InnerFitFailure
from mltpy.basis import BernsteinBasis
from mltpy.variables import CensoredData, CensoringType

CRIT = 3.841458820694124
ROOT = math.sqrt(CRIT)
SIDES = ["lower", "upper"]
BUDGET = _profile._PROFILE_BRACKET_MAX_DOUBLINGS


# ---------------------------------------------------------------------------
# The search, on a synthetic profile with θ̂_j = 0
# ---------------------------------------------------------------------------


def _failure(v: float, *, chained: bool = False) -> InnerFitFailure:
    exc = InnerFitFailure(f"pinned refit at theta[2]={v:.6g} bad")
    if chained:
        exc.__cause__ = RuntimeError("no finite, feasible candidate")
    return exc


class _Profile:
    """``f`` with the refits at ``fails(|v|)`` failing; logs every ``|v|``."""

    def __init__(
        self,
        fails: Callable[[float], bool],
        f: Callable[[float], float] = lambda v: v * v - CRIT,
        *,
        chained: bool = False,
    ) -> None:
        self.fails, self.f, self.chained = fails, f, chained
        self.seen: list[float] = []

    def __call__(self, v: float) -> float:
        self.seen.append(abs(v))
        if self.fails(abs(v)):
            raise _failure(v, chained=self.chained)
        return self.f(abs(v))


def _root(
    f: Callable[[float], float],
    side: str,
    *,
    strict: bool = True,
    step: float = 1.0,
    **kwargs: float,
) -> float:
    return _profile._profile_root(
        f,
        anchor=0.0,
        step=step,
        j=2,
        side=side,  # type: ignore[arg-type]
        warning=ConvergenceWarning,
        strict=strict,
        **kwargs,
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize(
    ("step", "bracket"),
    [
        (1.0, [3.0, 1.5, 2.25]),  # one failure, then f ≤ 0, then f > 0
        (0.5, [1.5, 3.0, 2.25]),  # a failure after a point that solved
        (3.0, [9.0, 4.5, 2.25]),  # repeated failures
        (0.8, [2.4]),  # no failure: the search as before
    ],
)
def test_failed_bracket_point_is_retreated_from(
    side: str, strict: bool, step: float, bracket: list[float]
) -> None:
    """Bisect between the last point with f ≤ 0 and the failed one.

    θ̂_j is checked once, at the first failure, and nothing warns.
    """
    profile = _Profile(lambda v: v > 2.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        root = _root(profile, side, strict=strict, step=step)
    assert root == pytest.approx(-ROOT if side == "lower" else ROOT, abs=2e-6)
    searched = [v for v in profile.seen if v != 0.0]
    assert searched[: len(bracket)] == pytest.approx(bracket)
    # No failed refit lies between θ̂_j and the endpoint (Decision 7).
    assert all(v > abs(root) for v in profile.seen if v > 2.5)
    assert len(profile.seen) == len(set(profile.seen))


@pytest.mark.parametrize("side", SIDES)
def test_end_of_the_range_follows_the_same_rule(side: str) -> None:
    """A failure at the end and a later one inside the range (#262 gave the
    side up at the second)."""
    bound = -8.0 if side == "lower" else 8.0
    profile = _Profile(lambda v: v > 2.5)
    root = _root(profile, side, step=10.0, bound=bound)
    assert abs(root) == pytest.approx(ROOT, abs=2e-6)
    assert profile.seen[:4] == pytest.approx([8.0, 0.0, 4.0, 2.0])


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("at_end", [False, True])
@pytest.mark.parametrize("chained", [False, True])
def test_retreat_without_a_crossing_is_an_inner_fit_failure(
    side: str, at_end: bool, chained: bool
) -> None:
    """Every point that solves has f ≤ 0: ``nan``, never ``±inf``. An infinite
    end would hide the failed refits (Decision 8)."""
    kwargs = {"bound": -2.5 if side == "lower" else 2.5} if at_end else {}

    def profile() -> _Profile:
        return _Profile(lambda v: v >= 2.5, lambda v: -0.5, chained=chained)

    used = profile()
    match = (
        rf"inner-fit failure for parameter 2 on the {side} side: .*"
        r"pinned refit at theta\[2\]=-?2\.5\d* bad"
    )
    with pytest.raises(RuntimeError, match=match) as info:
        _root(used, side, **kwargs)
    assert len([v for v in used.seen if v != 0.0]) == BUDGET
    cause = info.value.__cause__
    if chained:
        assert "no finite, feasible candidate" in str(cause)
    else:
        assert isinstance(cause, InnerFitFailure)
    with pytest.warns(ConvergenceWarning, match=match) as record:
        assert math.isnan(_root(profile(), side, strict=False, **kwargs))
    assert len(record) == 1


@pytest.mark.parametrize("side", SIDES)
def test_infinite_end_remains_without_a_failed_refit(side: str) -> None:
    flat = _Profile(lambda v: False, lambda v: -0.5)
    with pytest.raises(RuntimeError, match="did not change sign"):
        _root(flat, side)
    with pytest.warns(ConvergenceWarning, match="did not change sign"):
        root = _root(flat, side, strict=False)
    assert root == (-math.inf if side == "lower" else math.inf)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("at_end", [False, True])
@pytest.mark.parametrize("anchor", ["fails", "falls short"])
def test_no_retreat_unless_the_estimate_solves(
    side: str, at_end: bool, anchor: str
) -> None:
    """The refit at θ̂_j decides first; the side fails with the bracket
    point's message, as before."""
    kwargs = {"bound": -3.0 if side == "lower" else 3.0} if at_end else {}

    def profile() -> _Profile:
        if anchor == "fails":
            return _Profile(lambda v: v == 0.0 or v > 2.5)
        return _Profile(lambda v: v > 2.5, lambda v: 1.0)

    used = profile()
    with pytest.raises(RuntimeError, match=r"refit at theta\[2\]=-?3 bad"):
        _root(used, side, **kwargs)
    assert used.seen == [3.0, 0.0]
    with pytest.warns(ConvergenceWarning, match=r"refit at theta\[2\]=-?3 bad"):
        assert math.isnan(_root(profile(), side, strict=False, **kwargs))


def test_anchor_tolerance_applies_before_the_retreat() -> None:
    """A shortfall at θ̂_j below zero, but above the caller's tolerance."""
    profile = _Profile(lambda v: v > 2.5, lambda v: v * v - 2.0)
    with pytest.raises(RuntimeError, match=r"refit at theta\[2\]=3 bad"):
        _root(profile, "upper", anchor_max=-2.1)
    assert profile.seen == [3.0, 0.0]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("retreats", [False, True])
def test_failure_inside_the_root_search_is_not_retreated_from(
    side: str, retreats: bool
) -> None:
    """Only the bracket search retreats (Decision 6)."""
    profile = _Profile(lambda v: 1.9 < v < 2.1 or (retreats and v > 2.5))
    with pytest.raises(RuntimeError, match=r"theta\[2\]=-?(1\.9|2\.0)\d* bad"):
        _root(profile, side)


@pytest.mark.parametrize("side", SIDES)
def test_jump_check_runs_on_a_retreated_bracket(side: str) -> None:
    profile = _Profile(lambda v: v > 2.5, lambda v: -3.0 if v < 1.3 else 1.0)
    with pytest.raises(RuntimeError, match="the profile jumps"):
        _root(profile, side)


def test_better_solution_during_the_retreat_raises() -> None:
    """It invalidates every interval, so it is no failed point."""

    def f(v: float) -> float:
        if v == 1.5:
            raise RuntimeError("better solution found")
        if v > 2.5:
            raise _failure(v)
        return v * v - CRIT

    with pytest.raises(RuntimeError, match="^better solution found"):
        _root(f, "upper", strict=False)


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _interval_fit(solver: str) -> ConditionalTransformationModel:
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
    return ConditionalTransformationModel(
        BernsteinBasis(order=6, support=support),
        base_distribution="max_extreme_value",
        censoring=CensoringType.INTERVAL,
        optimizer_config=OptimizerConfig(
            solver=solver,  # type: ignore[arg-type]
            random_state=0,
        ),
    ).fit(data, X=x)


# Lower ends from #285, found by halving the first step until the refit
# succeeds. auglag never lost θ₂.
LOWER_ENDS = {2: -1.786765, 3: -0.636172, 4: 0.160465, 5: 0.839432, 6: 3.230240}


@pytest.mark.parametrize("j", list(LOWER_ENDS))
@pytest.mark.parametrize("solver", ["auglag", "slsqp", "trust-constr"])
def test_lost_side_of_the_witness_is_recovered(
    solver: str, j: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every lost side, on every solver, at a root of the likelihood ratio."""
    model = _interval_fit(solver)
    assert model.theta_ is not None and model.result_ is not None
    real = model._profile_loglik_at
    values: dict[float, float] = {}
    failed: list[float] = []

    def logged(index: int, v: float) -> float:
        try:
            values[v] = real(index, v)
        except InnerFitFailure:
            failed.append(v)
            raise
        return values[v]

    monkeypatch.setattr(model, "_profile_loglik_at", logged)
    se = model._profile_seed_se()
    assert se is not None
    anchor = float(model.theta_[j])

    def f(v: float) -> float:
        assert model.result_ is not None
        return 2.0 * (model.result_.log_likelihood - logged(j, v)) - CRIT

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # SciPy's, in refits
        warnings.simplefilter("error", ConvergenceWarning)
        end = _profile._profile_root(
            f,
            anchor=anchor,
            step=float(se[j]),
            j=j,
            side="lower",
            warning=ConvergenceWarning,
            strict=True,
        )
    assert end == pytest.approx(LOWER_ENDS[j], abs=2e-6)
    assert f(end) == pytest.approx(0.0, abs=1e-3)
    if (solver, j) != ("auglag", 2):
        assert failed
    assert all(v < end for v in failed)


@lru_cache(maxsize=None)
def _truncated_fit() -> ConditionalTransformationModel:
    """40 left-truncated Gumbel responses, SLSQP."""
    rng = np.random.default_rng([40, 4, 0])
    x = rng.normal(size=(40, 1))
    y = 0.5 * x[:, 0] + rng.gumbel(size=40)
    left = y - rng.exponential(size=40)
    return ConditionalTransformationModel(
        BernsteinBasis(order=4, support=(float(left.min() - 1), float(y.max() + 1))),
        base_distribution="max_extreme_value",
        optimizer_config=OptimizerConfig(solver="slsqp", random_state=0),
    ).fit(CensoredData(exact=y, lower=y, upper=y, trunc_lower=left), X=x)


@pytest.mark.parametrize(("column", "side"), [(0, "lower"), (1, "upper")])
def test_flat_truncated_side_is_nan(column: int, side: str) -> None:
    """θ₅'s likelihood ratio levels off below its critical value on both sides,
    and the refit fails further out, so the side's end is not known."""
    model = _truncated_fit()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ci = model._confint_profile(0.95, np.array([5]), strict=False)
    assert math.isnan(ci[0, column])
    (text,) = [
        str(w.message)
        for w in caught
        if w.category is ConvergenceWarning and f"on the {side} side" in str(w.message)
    ]
    assert "inner-fit failure for parameter 5" in text
    assert "pinned refit at theta[5]=" in text


def test_flat_truncated_side_raises_for_an_explicit_parm() -> None:
    with pytest.raises(
        RuntimeError,
        match=r"inner-fit failure for parameter 5 .*pinned refit at theta\[5\]=",
    ):
        _truncated_fit().confint(parm=[5], type="profile")
