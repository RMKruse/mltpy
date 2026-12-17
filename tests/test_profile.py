"""The profile-likelihood interval search, on scripted refits.

:func:`mltpy._profile.profile_interval` takes a refit ``v ↦ ℓ_p(v)``. Here
each refit is scripted from the likelihood-ratio excess
``f(v) = 2(ℓ̂ − ℓ_p(v)) − χ²₁(0.95)`` it should give, as a function of the
distance ``|v − θ̂_j|``, so no model is fitted. ``θ̂_j = 0``, ``ℓ̂ = 0``,
``se = 1`` and a total weight of 1 unless a test says otherwise; every
profile has ``f(θ̂_j) = −χ²₁(0.95)`` unless it tests the refit at ``θ̂_j``.

Each test names the decision it checks: ADR 0019, Decisions 2–9 (Decision 1,
the warm start, is the optimizer's), ADR 0010, Decisions 6 and 11, ADR 0014,
Decision 12, and decision 10 of #184 ("better solution found").
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Literal

import pytest
from scipy.stats import chi2

import mltpy._profile as _profile
from mltpy import ConvergenceWarning
from mltpy._profile import InnerFitFailure, profile_interval

Side = Literal["lower", "upper"]

CRIT = float(chi2.ppf(0.95, df=1))
ROOT = math.sqrt(CRIT)
BUDGET = _profile._PROFILE_BRACKET_MAX_DOUBLINGS
SIDES: list[Side] = ["lower", "upper"]


def quadratic(d: float) -> float:
    """The healthy profile: its ends are ``θ̂_j ± sqrt(CRIT)``."""
    return d * d - CRIT


def flat(d: float) -> float:
    """``ℓ_p = ℓ̂`` everywhere: ``f`` never changes sign."""
    return -CRIT


def never(d: float) -> bool:
    return False


class Scripted:
    """A refit giving ``f(|v − θ̂_j|)``, failing where ``fails(|v − θ̂_j|)``.

    It logs every ``v`` it is asked for. A failure is chained from an
    optimizer-like ``RuntimeError`` when ``chained``.
    """

    def __init__(
        self,
        f: Callable[[float], float] = quadratic,
        fails: Callable[[float], bool] = never,
        *,
        theta_hat: float = 0.0,
        ll_hat: float = 0.0,
        chained: bool = False,
    ) -> None:
        self.f, self.fails, self.chained = f, fails, chained
        self.theta_hat, self.ll_hat = theta_hat, ll_hat
        self.seen: list[float] = []

    def __call__(self, v: float) -> float:
        self.seen.append(v)
        d = abs(v - self.theta_hat)
        if self.fails(d):
            exc = InnerFitFailure(f"pinned refit at theta[2]={v:.6g} bad")
            if self.chained:
                exc.__cause__ = RuntimeError("no finite, feasible candidate")
            raise exc
        return self.ll_hat - 0.5 * (self.f(d) + CRIT)

    @property
    def distances(self) -> list[float]:
        """``|v − θ̂_j|`` of every refit, in order, ``θ̂_j`` included."""
        return [abs(v - self.theta_hat) for v in self.seen]

    @property
    def searched(self) -> list[float]:
        """:attr:`distances` without the refits at ``θ̂_j``."""
        return [d for d in self.distances if d != 0.0]


def interval(
    refit: Callable[[float], float],
    *,
    theta_hat: float = 0.0,
    ll_hat: float = 0.0,
    total_weight: float = 1.0,
    se: float | None = 1.0,
    lower: float | None = None,
    upper: float | None = None,
    feasible_range: bool = False,
    strict: bool = True,
) -> tuple[float, float]:
    return profile_interval(
        refit,
        j=2,
        theta_hat=theta_hat,
        ll_hat=ll_hat,
        total_weight=total_weight,
        se=se,
        lower=lower,
        upper=upper,
        feasible_range=feasible_range,
        level=0.95,
        strict=strict,
        warning=ConvergenceWarning,
    )


def one_side(
    refit: Callable[[float], float],
    side: Side,
    *,
    bound: float | None = None,
    strict: bool = True,
    se: float = 1.0,
    total_weight: float = 1.0,
) -> float:
    """The end of ``side`` alone, with ``θ̂_j = 0``.

    The other side's range ends at ``θ̂_j``, where its endpoint is ``θ̂_j``
    with no refit (ADR 0010, Decision 6), so every refit, warning and error
    is ``side``'s. ``bound`` is the end of ``side``'s range.
    """
    lower, upper = (bound, 0.0) if side == "lower" else (0.0, bound)
    lo, hi = interval(
        refit,
        se=se,
        lower=lower,
        upper=upper,
        strict=strict,
        total_weight=total_weight,
    )
    return lo if side == "lower" else hi


def at(side: Side, d: float) -> float:
    """The point at distance ``d`` from ``θ̂_j = 0`` on ``side``."""
    return -d if side == "lower" else d


# ---------------------------------------------------------------------------
# A healthy profile
# ---------------------------------------------------------------------------


def test_quadratic_profile_gives_the_likelihood_ratio_interval() -> None:
    refit = Scripted(theta_hat=5.0, ll_hat=-7.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo, hi = interval(refit, theta_hat=5.0, ll_hat=-7.0, se=0.5)
    assert (lo, hi) == pytest.approx((5.0 - ROOT, 5.0 + ROOT), abs=2e-6)


@pytest.mark.parametrize("side", SIDES)
def test_no_refit_is_repeated(side: Side) -> None:
    """brentq re-evaluates its bracket's ends; their refits are reused."""
    refit = Scripted()
    one_side(refit, side)
    assert len(refit.seen) == len(set(refit.seen))


# ---------------------------------------------------------------------------
# Better solution found (decision 10 of #184; ADR 0019, Decision 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("total_weight", [1.0, 120.0, 360.0])
@pytest.mark.parametrize(
    ("excess", "raises"),
    [(0.0, False), (0.5e-4, False), (0.99e-4, False), (1.01e-4, True), (1.0, True)],
)
@pytest.mark.parametrize("strict", [True, False])
def test_better_solution_threshold_is_per_unit_of_total_weight(
    total_weight: float, excess: float, raises: bool, strict: bool
) -> None:
    """Excesses up to 1e-4 nats per unit of total weight are same-basin noise
    and are used as computed; beyond it the search raises, for any
    ``strict``. Tripling the weight triples the allowed excess in nats."""
    gain = excess * total_weight
    refit = Scripted(lambda d: d * d - CRIT - 2.0 * gain)
    if raises:
        with pytest.raises(
            RuntimeError,
            match=r"better solution found for parameter 2: .* nats "
            r"\(tolerance 0\.0001 per unit weight",
        ):
            interval(refit, total_weight=total_weight, strict=strict)
        return
    lo, hi = interval(refit, total_weight=total_weight, strict=strict)
    expected = math.sqrt(CRIT + 2.0 * gain)
    assert (lo, hi) == pytest.approx((-expected, expected), abs=2e-6)


def test_better_solution_during_the_retreat_raises() -> None:
    """ADR 0019, Decision 6: it invalidates every interval, so it is no
    failed point to retreat from."""

    def f(d: float) -> float:
        return -CRIT - 1.0 if d == 1.5 else quadratic(d)

    refit = Scripted(f, lambda d: d > 2.5)
    with pytest.raises(RuntimeError, match=r"better solution found .*theta\[2\]=1\.5"):
        one_side(refit, "upper", strict=False)


# ---------------------------------------------------------------------------
# The refit at θ̂_j (ADR 0019, Decision 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strict", [True, False])
def test_shortfall_at_the_estimate_above_the_tolerance_fails(strict: bool) -> None:
    """ADR 0019, Decision 2: ``ℓ̂ − ℓ_p(θ̂_j)`` may reach 1e-4 nats per unit
    of total weight, on both sides."""
    tolerance = 1e-4 * 40

    def shortfall(s: float) -> Scripted:
        return Scripted(lambda d: d * d - CRIT + 2.0 * s)

    lo, hi = interval(shortfall(0.5 * tolerance), total_weight=40.0, strict=strict)
    expected = math.sqrt(CRIT - tolerance)
    assert (lo, hi) == pytest.approx((-expected, expected), abs=2e-6)
    if strict:
        with pytest.raises(
            RuntimeError, match="parameter 2 on the lower side: .*left the fitted basin"
        ):
            interval(shortfall(2.0 * tolerance), total_weight=40.0)
        return
    with pytest.warns(ConvergenceWarning, match="left the fitted basin") as record:
        ends = interval(shortfall(2.0 * tolerance), total_weight=40.0, strict=False)
    assert all(math.isnan(end) for end in ends)
    assert ["lower side" in str(w.message) for w in record] == [True, False]


@pytest.mark.parametrize("side", SIDES)
def test_refit_short_at_the_anchor_is_not_a_brentq_error(side: Side) -> None:
    """ADR 0019, Decision 2: f(θ̂_j) > 0 left brentq without a sign change (a
    bare ValueError)."""
    with pytest.raises(RuntimeError, match="left the fitted basin"):
        one_side(Scripted(lambda d: 10.0), side)
    with pytest.warns(ConvergenceWarning, match="left the fitted basin"):
        assert math.isnan(one_side(Scripted(lambda d: 10.0), side, strict=False))


# ---------------------------------------------------------------------------
# Jumps (ADR 0019, Decisions 3 and 4)
# ---------------------------------------------------------------------------


def _jump(at: float, inside: float, outside: float) -> Callable[[float], float]:
    """``d² − CRIT`` near 0, then ``inside`` until ``at`` and ``outside``."""

    def f(d: float) -> float:
        if d > at:
            return outside
        return max(d * d - CRIT, inside) if d else -CRIT

    return f


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("inside", "outside"), [(-1.2, 1.2), (-3.0, 0.05), (-0.2, 40.0)]
)
def test_jump_is_an_inner_fit_failure(
    side: Side, inside: float, outside: float
) -> None:
    """ADR 0019, Decision 3: a jump over zero is no endpoint, however close to
    zero it lands."""
    refit = Scripted(_jump(1.3, inside, outside))
    with pytest.raises(
        RuntimeError,
        match=rf"parameter 2 on the {side} side: the profile jumps at theta\[2\]=",
    ):
        one_side(refit, side)
    with pytest.warns(ConvergenceWarning, match="different local maxima"):
        assert math.isnan(one_side(refit, side, strict=False))


@pytest.mark.parametrize("side", SIDES)
def test_small_jump_keeps_its_endpoint(side: Side) -> None:
    """ADR 0019, What stays silent: within 0.1 of the crossing the jump is the
    endpoint."""
    end = one_side(Scripted(_jump(1.3, -0.05, 2.0)), side)
    assert end == pytest.approx(at(side, 1.3), abs=2e-6)


@pytest.mark.parametrize("half_width", [1.0, 1e-3, 1e-6, 1e-7])
def test_steep_continuous_profile_is_not_a_jump(half_width: float) -> None:
    """ADR 0019, Decision 4: below brentq's absolute tolerance the residual is
    large at a true crossing; the finer bracket tells it from a jump."""
    refit = Scripted(lambda d: CRIT * ((d / half_width) ** 2 - 1.0))
    assert one_side(refit, "upper") == pytest.approx(half_width, abs=2e-6)


# ---------------------------------------------------------------------------
# Failed bracket points (ADR 0019, Decisions 5–9)
# ---------------------------------------------------------------------------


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
    side: Side, strict: bool, step: float, bracket: list[float]
) -> None:
    """ADR 0019, Decisions 5, 7 and 9: bisect between the last point with
    f ≤ 0 and the failed one, so no failed refit lies between θ̂_j and the
    endpoint, and a successful retreat does not warn. θ̂_j is refitted once,
    at the first failure."""
    refit = Scripted(fails=lambda d: d > 2.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        end = one_side(refit, side, strict=strict, se=step)
    assert end == pytest.approx(at(side, ROOT), abs=2e-6)
    assert refit.searched[: len(bracket)] == pytest.approx(bracket)
    failed = [d for d in refit.distances if d > 2.5]
    assert all(d > abs(end) for d in failed)
    assert len(refit.seen) == len(set(refit.seen))


@pytest.mark.parametrize("side", SIDES)
def test_end_of_the_range_follows_the_same_rule(side: Side) -> None:
    """ADR 0019, Decision 5: a failure at the end of the range and a later one
    inside it (#262 gave the side up at the second)."""
    refit = Scripted(fails=lambda d: d > 2.5)
    end = one_side(refit, side, bound=at(side, 8.0), se=10.0)
    assert end == pytest.approx(at(side, ROOT), abs=2e-6)
    assert refit.distances[:4] == pytest.approx([8.0, 0.0, 4.0, 2.0])


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("at_end", [False, True])
@pytest.mark.parametrize("chained", [False, True])
def test_retreat_without_a_crossing_is_an_inner_fit_failure(
    side: Side, at_end: bool, chained: bool
) -> None:
    """ADR 0019, Decisions 8 and 9: every point that solves has f ≤ 0, so the
    side is ``nan`` after the whole budget, never ``±inf``, which would hide
    the failed refits. The error names the closest failure and is chained
    from its optimizer error."""
    bound = at(side, 2.5) if at_end else None

    def profile() -> Scripted:
        return Scripted(flat, lambda d: d >= 2.5, chained=chained)

    refit = profile()
    match = (
        rf"inner-fit failure for parameter 2 on the {side} side: .*"
        r"pinned refit at theta\[2\]=-?2\.5\d* bad"
    )
    with pytest.raises(RuntimeError, match=match) as info:
        one_side(refit, side, bound=bound)
    assert len(refit.searched) == BUDGET
    cause = info.value.__cause__
    if chained:
        assert "no finite, feasible candidate" in str(cause)
    else:
        assert isinstance(cause, InnerFitFailure)
    with pytest.warns(ConvergenceWarning, match=match) as record:
        assert math.isnan(one_side(profile(), side, bound=bound, strict=False))
    assert len(record) == 1


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("strict", [True, False])
def test_failure_at_every_bisection_point_is_an_inner_fit_failure(
    side: Side, strict: bool
) -> None:
    """ADR 0019, Decision 8: θ̂_j solves and every other point fails, so no
    endpoint is built from an unverified refit."""
    refit = Scripted(fails=lambda d: d > 0.0)
    match = rf"parameter 2 on the {side} side: a bracket refit failed"
    if strict:
        with pytest.raises(RuntimeError, match=match):
            one_side(refit, side)
    else:
        with pytest.warns(ConvergenceWarning, match=match):
            assert math.isnan(one_side(refit, side, strict=False))
    assert refit.searched == pytest.approx([3.0 / 2**k for k in range(BUDGET)])


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("at_end", [False, True])
@pytest.mark.parametrize("anchor", ["fails", "falls short"])
def test_no_retreat_unless_the_estimate_solves(
    side: Side, at_end: bool, anchor: str
) -> None:
    """ADR 0019, Decisions 2 and 6: the refit at θ̂_j decides first; the side
    fails with the bracket point's message, as before."""
    bound = at(side, 3.0) if at_end else None

    def profile() -> Scripted:
        if anchor == "fails":
            return Scripted(fails=lambda d: d == 0.0 or d > 2.5)
        return Scripted(lambda d: 1.0, lambda d: d > 2.5)

    refit = profile()
    match = rf"parameter 2 on the {side} side: pinned refit at theta\[2\]=-?3 bad"
    with pytest.raises(RuntimeError, match=match):
        one_side(refit, side, bound=bound)
    assert refit.distances == [3.0, 0.0]
    with pytest.warns(ConvergenceWarning, match=match):
        assert math.isnan(one_side(profile(), side, bound=bound, strict=False))


def test_anchor_tolerance_applies_before_the_retreat() -> None:
    """ADR 0019, Decisions 2 and 6: a shortfall at θ̂_j short of the critical
    value, but beyond the tolerance, allows no retreat."""
    refit = Scripted(lambda d: d * d - CRIT + 0.1, lambda d: d > 2.5)
    with pytest.raises(RuntimeError, match=r"refit at theta\[2\]=3 bad"):
        one_side(refit, "upper", total_weight=40.0)
    assert refit.distances == [3.0, 0.0]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("retreats", [False, True])
def test_failure_inside_the_root_search_is_not_retreated_from(
    side: Side, retreats: bool
) -> None:
    """ADR 0019, Decision 6: only the bracket search retreats."""
    refit = Scripted(fails=lambda d: 1.9 < d < 2.1 or (retreats and d > 2.5))
    with pytest.raises(RuntimeError, match=r"theta\[2\]=-?(1\.9|2\.0)\d* bad"):
        one_side(refit, side)


@pytest.mark.parametrize("side", SIDES)
def test_jump_check_runs_on_a_retreated_bracket(side: Side) -> None:
    """ADR 0019, Decision 7: the jump check runs unchanged."""

    def f(d: float) -> float:
        return -CRIT if d == 0.0 else (-3.0 if d < 1.3 else 1.0)

    with pytest.raises(RuntimeError, match="the profile jumps"):
        one_side(Scripted(f, lambda d: d > 2.5), side)


# ---------------------------------------------------------------------------
# No sign change and no failed refit (#89; ADR 0019, Decision 8)
# ---------------------------------------------------------------------------


def test_flat_profile_without_a_failed_refit_raises_for_an_explicit_parm() -> None:
    """The message names the parameter, the largest ``|f|`` and the widest
    bracket multiplier, so the caller can decide whether to widen."""
    with pytest.raises(RuntimeError) as info:
        interval(Scripted(flat))
    text = str(info.value)
    assert "parameter 2 on the lower side did not change sign" in text
    assert f"after {BUDGET} doublings" in text
    assert f"the largest |f| observed was {CRIT:.6g}" in text
    assert f"widest bracket multiplier {3.0 * 2 ** (BUDGET - 1):.6g}·se" in text


def test_flat_profile_without_a_failed_refit_is_infinite() -> None:
    """ADR 0019, Decision 8: ``±inf`` remains for a search without any failed
    refit, with one warning per side naming the parameter."""
    with pytest.warns(ConvergenceWarning) as record:
        ends = interval(Scripted(flat), strict=False)
    assert ends == (-math.inf, math.inf)
    texts = [str(w.message) for w in record]
    assert len(texts) == 2
    assert "parameter 2 on the lower side did not change sign" in texts[0]
    assert "parameter 2 on the upper side did not change sign" in texts[1]


# ---------------------------------------------------------------------------
# Inner-fit failures and strict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chained", [False, True])
def test_inner_fit_failure_raises_for_an_explicit_parm(chained: bool) -> None:
    """``strict=True`` raises, chained from the optimizer's error where the
    refit raised one and from the failure otherwise."""
    with pytest.raises(
        RuntimeError,
        match=r"^Profile-CI inner-fit failure for parameter 2 on the lower side: "
        r"pinned refit at theta\[2\]=-3 bad$",
    ) as info:
        interval(Scripted(fails=lambda d: True, chained=chained))
    cause = info.value.__cause__
    if chained:
        assert type(cause) is RuntimeError
        assert str(cause) == "no finite, feasible candidate"
    else:
        assert isinstance(cause, InnerFitFailure)


def test_inner_fit_failure_warns_on_each_side_and_gives_nan() -> None:
    with pytest.warns(ConvergenceWarning, match="inner-fit failure") as record:
        ends = interval(Scripted(fails=lambda d: True), strict=False)
    assert all(math.isnan(end) for end in ends)
    assert len(record) == 2


@pytest.mark.parametrize("strict", [True, False])
def test_other_refit_errors_propagate(strict: bool) -> None:
    """Only :class:`InnerFitFailure` is the search's: a refit's ``ValueError``
    reaches the caller unchanged, for either ``strict``."""
    error = ValueError("fixed_params conflicts with lower")

    def refit(v: float) -> float:
        raise error

    with pytest.raises(ValueError) as info:
        interval(refit, strict=strict)
    assert info.value is error


# ---------------------------------------------------------------------------
# The range (ADR 0010, Decisions 6 and 11)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("side", "theta_hat"),
    [("upper", 2.0), ("upper", 2.0 + 1e-9), ("lower", 2.0), ("lower", 2.0 - 1e-9)],
)
def test_estimate_on_the_end_needs_no_refit(side: Side, theta_hat: float) -> None:
    """ADR 0010, Decisions 6 and 11: θ̂_j on an end ``c`` of its range, or
    past it by rounding: that side's endpoint is ``c``, with no refit beyond
    it, and the other side is searched from ``c``."""
    refit = Scripted(theta_hat=2.0)
    lower, upper = (2.0, None) if side == "lower" else (None, 2.0)
    lo, hi = interval(refit, theta_hat=theta_hat, se=0.1, lower=lower, upper=upper)
    on_end, other = (lo, hi) if side == "lower" else (hi, lo)
    assert on_end == 2.0
    assert other == pytest.approx(2.0 - at(side, ROOT), abs=2e-6)
    outward = 1.0 if side == "upper" else -1.0
    assert all(outward * (v - 2.0) <= 0.0 for v in refit.seen)


@pytest.mark.parametrize("side", SIDES)
def test_end_with_the_ratio_below_critical_is_the_endpoint(side: Side) -> None:
    """ADR 0010, Decision 6: the likelihood-ratio set ends at the range."""
    refit = Scripted()
    assert one_side(refit, side, bound=at(side, 1.5)) == at(side, 1.5)
    assert refit.distances == [1.5]


def test_estimate_past_a_fixed_neighbour_ends_at_it() -> None:
    """ADR 0010, Decision 6: off a feasible range, θ̂_j past its end is no
    failure, and the side's endpoint is the end."""
    refit = Scripted(theta_hat=1.0)
    lo, hi = interval(refit, theta_hat=1.0, upper=1.0 - 1e-6)
    assert hi == 1.0 - 1e-6
    assert lo == pytest.approx(1.0 - ROOT, abs=2e-6)


def test_estimate_past_the_end_of_its_feasible_range_fails() -> None:
    """ADR 0010, Decision 11: past an end of the feasible range by more than
    ``1e-8·max(1, |c|)``, the side facing it is an inner-fit failure."""
    kwargs = dict(theta_hat=1.0, upper=1.0 - 1e-6, feasible_range=True)
    match = (
        r"parameter 2 on the upper side: theta_hat\[2\]=1 lies 1e-06 past the "
        r"upper end 0\.999999 of its feasible range"
    )
    with pytest.raises(RuntimeError, match=match):
        interval(Scripted(theta_hat=1.0), **kwargs)  # type: ignore[arg-type]
    with pytest.warns(ConvergenceWarning, match=match):
        lo, hi = interval(Scripted(theta_hat=1.0), strict=False, **kwargs)  # type: ignore[arg-type]
    assert math.isnan(hi)
    assert lo == pytest.approx(1.0 - ROOT, abs=2e-6)


# ---------------------------------------------------------------------------
# The seed (ADR 0010, Decision 11; ADR 0014, Decision 12)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta_hat", [0.5, -40.0])
def test_absent_se_seeds_with_the_small_step(theta_hat: float) -> None:
    """ADR 0014, Decision 12: where the covariance is refused or ridged, both
    sides start at three times ``1e-4·max(1, |θ̂_j|)``."""
    step = 1e-4 * max(1.0, abs(theta_hat))
    refit = Scripted(lambda d: (d / step) ** 2 - CRIT, theta_hat=theta_hat)
    lo, hi = interval(refit, theta_hat=theta_hat, se=None)
    assert refit.distances[0] == pytest.approx(3.0 * step, rel=1e-9)
    assert (lo, hi) == pytest.approx(
        (theta_hat - ROOT * step, theta_hat + ROOT * step), abs=2e-6
    )


@pytest.mark.parametrize("theta_hat", [0.0, 5e-9, -5e-9])
def test_zero_se_on_an_end_seeds_the_far_side(theta_hat: float) -> None:
    """ADR 0010, Decision 11: a zero SE is allowed with θ̂_j on an end, within
    ``1e-8·max(1, |c|)``; the search starts from the end."""
    refit = Scripted(lambda d: (d / 1e-4) ** 2 - CRIT)
    lo, hi = interval(refit, theta_hat=theta_hat, se=0.0, lower=0.0)
    assert lo == 0.0
    assert hi == pytest.approx(ROOT * 1e-4, abs=2e-6)
    assert refit.seen[0] == pytest.approx(3e-4, rel=1e-9)


@pytest.mark.parametrize(
    ("se", "lower"),
    [(math.nan, None), (math.inf, None), (-1.0, None), (0.0, None), (0.0, -1e-6)],
)
def test_unusable_se_raises_before_any_refit(se: float, lower: float | None) -> None:
    """A zero SE is allowed only with θ̂_j on an end of its range."""
    refit = Scripted()
    with pytest.raises(RuntimeError, match=r"finite, positive Wald SE .*se\[2\]"):
        interval(refit, se=se, lower=lower, strict=False)
    assert refit.seen == []
