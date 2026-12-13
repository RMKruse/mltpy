"""Fits whose returned point carries the library's kink certificate (ADR 0018).

Each design is fitted, and its returned point is judged by the test checker's
kink certificate against the independent likelihood oracle. The unit tests of
the certificate itself are in ``test_kink_gate.py``.
"""

from __future__ import annotations

from typing import Any  # heterogeneous fit arguments and gate records

import _likelihood_oracle as O
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from test_convergence_gate import _raw_success
from test_optimizer_kink_polish import (
    SOLVERS,
    _fit,
    _judge,
    _latent,
    gate_calls,  # noqa: F401  (fixture)
)

import mltpy._attempt as attempt
import mltpy.optimizer as opt
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.optimizer import OptimizerConfig, optimize
from mltpy.variables import CensoredData, CensoringType

INF = np.inf


def _design(name: str) -> tuple[dict[str, Any], O.Design | O.InteractionDesign]:
    """Fit arguments and the independent oracle of one design."""
    y, x = _latent(11, 80)
    n = y.size
    support = (0.5 * float(y.min()), 1.05 * float(y.max()))
    if name == "interaction":
        xs = np.clip(x[:, :1], -2.9, 2.9)
        w = np.random.default_rng(3).integers(0, 4, n).astype(np.float64)
        a, ad = O.bernstein(y, 4, support)
        bx, _ = O.bernstein(xs[:, 0], 1, (-3.0, 3.0))
        kwargs = {
            "basis": InteractionBasis(
                BernsteinBasis(4, support), BernsteinBasis(1, (-3.0, 3.0))
            ),
            "y": y,
            "X": xs,
            "scaling": x[:, 1:],
            "weights": w,
            "censoring": CensoringType.NONE,
        }
        return kwargs, O.InteractionDesign("laplace", a, ad, bx, Xs=x[:, 1:], weights=w)
    kwargs = {
        "basis": BernsteinBasis(4, support),
        "y": y,
        "X": x,
        "censoring": CensoringType.NONE,
    }
    exact, lower, upper = y.copy(), y.copy(), y.copy()
    extra: dict[str, Any] = {}
    if name in ("scaled", "scaled_weighted_censored"):
        kwargs["scaling"] = extra["Xs"] = x[:, :1]
    if name in ("weighted_offset", "scaled_weighted_censored"):
        w = np.random.default_rng(3).integers(0, 4, n).astype(np.float64)
        kwargs["weights"] = extra["weights"] = w
    if name == "weighted_offset":
        kwargs["offset"] = extra["offset"] = 0.3 * x[:, 1]
    if name in ("censored", "scaled_weighted_censored"):
        censored = np.arange(n) % 3 == 0
        exact = np.where(censored, np.nan, y)
        lower = np.where(censored, 0.9 * y, y)
        upper = np.where(censored, INF, y)
        kwargs["y"] = CensoredData(exact=exact, lower=lower, upper=upper)
        kwargs["censoring"] = CensoringType.RIGHT
    if name == "truncated":
        tl = 0.6 * y
        kwargs["y"] = CensoredData.left_truncated(y, tl)
        extra["tl"] = tl
    return kwargs, O.Design("laplace", 4, support, exact, lower, upper, X=x, **extra)


DESIGNS = [
    "shift",
    "weighted_offset",
    "censored",
    "truncated",
    "scaled",
    "scaled_weighted_censored",
    "interaction",
]


def _assert_kink_verified(result: Any, judged: dict[str, Any]) -> None:
    v = result.verification
    assert result.converged and result.n_restarts == 0
    assert (v["verdict"], v["certificate"]) == ("verified", "kink"), v["reason"]
    assert v["constraint_qualification"] in ("LICQ", "MFCQ")
    assert judged["kink"]["verdict"] == "certified", judged["kink"]["reasons"]
    per = judged["kink"]["per_threshold"]
    for tau, row in v["per_threshold"].items():
        assert row["kink_rows"].size >= 1
        assert np.all(np.abs(row["kink_weights"]) <= 1)
        assert row["stationarity"] <= 1e-6
        # The same kink rows; their weights agree where they are unique.
        assert row["kink_rows"].size == per[tau]["n_kink"]
        if per[tau]["s_dim"] == 0:
            assert_allclose(row["kink_weights"], per[tau]["s"], atol=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", DESIGNS)
def test_kink_fit_is_verified_and_certified_by_the_checker(
    solver: str,
    name: str,
    gate_calls: list[tuple[Any, ...]],  # noqa: F811
) -> None:
    kwargs, design = _design(name)
    result = _fit(solver, **kwargs)
    _assert_kink_verified(result, _judge(design, result.theta, gate_calls))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("name", DESIGNS)
def test_certificate_does_not_depend_on_the_polish_setting(
    solver: str, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same point gets the same evidence under ``polish=False``."""
    kwargs, _ = _design(name)
    reference = _fit("auglag", **kwargs)
    _raw_success(monkeypatch, reference.theta)
    result = optimize(
        config=OptimizerConfig(  # type: ignore[arg-type]
            solver=solver, random_state=0, polish=False, search_budget=1
        ),
        base_distribution="laplace",
        **kwargs,
    )
    assert_equal(result.theta, reference.theta)
    assert result.verification["certificate"] == "kink"
    assert_equal(result.verification, reference.verification)


@pytest.mark.parametrize("solver", SOLVERS)
def test_pinned_kink_fit_is_verified(
    solver: str,
    gate_calls: list[tuple[Any, ...]],  # noqa: F811
) -> None:
    """Both basis ends and one β pinned: the pins are equality rows."""
    kwargs, design = _design("shift")
    free = _fit("auglag", **kwargs).theta
    pins = {0: float(free[0]) - 0.1, 4: float(free[4]) + 0.2, 5: 0.0}
    result = optimize(
        config=OptimizerConfig(  # type: ignore[arg-type]
            solver=solver, random_state=0, fixed_params=pins
        ),
        base_distribution="laplace",
        **kwargs,
    )
    assert_allclose(result.theta[list(pins)], list(pins.values()), atol=1e-12)
    _assert_kink_verified(result, _judge(design, result.theta, gate_calls))


# ---------------------------------------------------------------------------
# #267's flaw: a smooth verified point returned above a lower kink point
# ---------------------------------------------------------------------------


def _delayed_entry(seed: int, n: int) -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(seed)
    y, x, t = [], [], []
    while len(y) < n:
        xi = rng.normal(size=2)
        yi = np.exp(0.3 * xi[0] - 0.2 * xi[1] + 0.5 * rng.laplace())
        ti = np.exp(-0.6 + 0.5 * rng.laplace())
        if yi >= ti:
            y.append(yi)
            x.append(xi)
            t.append(ti)
    return np.array(y), np.array(x), np.array(t)


@pytest.mark.parametrize(
    "n,seed,solver,gap",
    [(30, 3, "trust-constr", 0.2), (60, 25, "slsqp", 0.1)],
)
def test_truncated_fit_returns_the_lower_kink_point(
    n: int,
    seed: int,
    solver: str,
    gap: float,
    gate_calls: list[tuple[Any, ...]],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search holds a smooth verified point and a lower kink point.

    Before ADR 0018 only the smooth one was ``verified``, so the ranking
    returned it, 0.218 and 0.128 per unit weight above the kink point.
    """
    y, x, t = _delayed_entry(seed, n)
    support = (0.95 * float(min(y.min(), t.min())), 1.05 * float(y.max()))
    ranked = []
    real = opt._candidate_rank

    def rank(nll: float, evidence: Any) -> tuple[int, float]:
        ranked.append((nll, evidence))
        return real(nll, evidence)

    monkeypatch.setattr(opt, "_candidate_rank", rank)
    monkeypatch.setattr(attempt, "_candidate_rank", rank)
    result = _fit(
        solver,
        basis=BernsteinBasis(4, support),
        y=CensoredData.left_truncated(y, t),
        X=x,
        censoring=CensoringType.NONE,
    )
    smooth = [
        nll
        for nll, v in ranked
        if v["verdict"] == "verified" and "certificate" not in v
    ]
    usable = [nll for nll, v in ranked if v.get("primal_violation", INF) <= 1e-8]
    nll = -result.log_likelihood
    assert smooth and min(smooth) - nll > gap * n  # what the fit returned before
    assert nll == min(usable)
    design = O.Design("laplace", 4, support, y.copy(), y.copy(), y.copy(), X=x, tl=t)
    _assert_kink_verified(result, _judge(design, result.theta, gate_calls))
