"""The profile-likelihood interval search, on scripted refits (ADR 0019).

:func:`mltpy._profile.profile_interval` takes a refit ``v ↦ ℓ_p(v)``. Here
each refit is scripted from the likelihood-ratio excess
``f(v) = 2(ℓ̂ − ℓ_p(v)) − χ²₁(0.95)`` it should produce, with ``θ̂_j = 0``,
``ℓ̂ = 0`` and ``se = 1`` unless a test says otherwise, so no model is fitted.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
from scipy.stats import chi2

from mltpy import ConvergenceWarning
from mltpy._profile import InnerFitFailure, profile_interval

CRIT = float(chi2.ppf(0.95, df=1))
ROOT = math.sqrt(CRIT)


class Scripted:
    """A refit giving ``f(v)``; it fails where ``fails(v)``; logs every ``v``."""

    def __init__(
        self,
        f: Callable[[float], float] = lambda v: v * v - CRIT,
        fails: Callable[[float], bool] = lambda v: False,
        *,
        ll_hat: float = 0.0,
    ) -> None:
        self.f, self.fails, self.ll_hat = f, fails, ll_hat
        self.seen: list[float] = []

    def __call__(self, v: float) -> float:
        self.seen.append(v)
        if self.fails(v):
            raise InnerFitFailure(f"pinned refit at theta[2]={v:.6g} bad")
        return self.ll_hat - 0.5 * (self.f(v) + CRIT)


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


# ---------------------------------------------------------------------------
# Better solution found (decision 10 of #184)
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
    refit = Scripted(lambda v: v * v - CRIT - 2.0 * gain)
    if raises:
        with pytest.raises(
            RuntimeError,
            match="better solution found for parameter 2",
        ):
            interval(refit, total_weight=total_weight, strict=strict)
        return
    lo, hi = interval(refit, total_weight=total_weight, strict=strict)
    expected = math.sqrt(CRIT + 2.0 * gain)
    assert (lo, hi) == pytest.approx((-expected, expected), abs=2e-6)


# ---------------------------------------------------------------------------
# The seed (ADR 0010, Decision 11; ADR 0014, Decision 12)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("se", [math.nan, math.inf, -1.0, 0.0])
def test_unusable_se_raises_before_any_refit(se: float) -> None:
    """A zero SE is allowed only with θ̂_j on an end of its range."""
    refit = Scripted()
    with pytest.raises(RuntimeError, match=r"finite, positive Wald SE .*se\[2\]"):
        interval(refit, se=se, strict=False)
    assert refit.seen == []
