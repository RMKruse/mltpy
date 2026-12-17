"""The profile bracket search retreats from a failed point (#286), on fits.

ADR 0019, Decisions 5-9. The first bracket point is θ̂_j ± 3·se_j. Where the SE
is large against the profile, the pinned refit fails there although the
endpoint exists, and the side used to be given up. The search's rules are
tested on scripted refits in ``test_profile.py``; these are the witnesses.
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache

import numpy as np
import pytest

from mltpy import (
    ConditionalTransformationModel,
    ConvergenceWarning,
    OptimizerConfig,
)
from mltpy._profile import InnerFitFailure, profile_interval
from mltpy.basis import BernsteinBasis
from mltpy.variables import CensoredData, CensoringType

CRIT = 3.841458820694124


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
def test_lost_side_of_the_witness_is_recovered(solver: str, j: int) -> None:
    """Every lost side, on every solver, at a root of the likelihood ratio.

    The search runs on the model's refit, logged; its range ends at θ̂_j
    above, so only the lower side is searched.
    """
    model = _interval_fit(solver)
    assert model.theta_ is not None and model.result_ is not None
    assert model._profile_bounds(j) == (None, None)
    ll_hat = model.result_.log_likelihood
    values: dict[float, float] = {}
    failed: list[float] = []

    def logged(v: float) -> float:
        try:
            values[v] = model._profile_loglik_at(j, v)
        except InnerFitFailure:
            failed.append(v)
            raise
        return values[v]

    se = model._profile_seed_se()
    assert se is not None
    anchor = float(model.theta_[j])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # SciPy's, in refits
        warnings.simplefilter("error", ConvergenceWarning)
        end, _ = profile_interval(
            logged,
            j=j,
            theta_hat=anchor,
            ll_hat=ll_hat,
            total_weight=model._total_weight(),
            se=float(se[j]),
            lower=None,
            upper=anchor,
            feasible_range=False,
            level=0.95,
            strict=True,
            warning=ConvergenceWarning,
        )
    assert end == pytest.approx(LOWER_ENDS[j], abs=2e-6)
    assert 2.0 * (ll_hat - logged(end)) - CRIT == pytest.approx(0.0, abs=1e-3)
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
