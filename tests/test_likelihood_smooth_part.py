"""Tests for the Laplace smooth part on exact rows in mltpy.likelihood.

ADR 0017, Decision 5, and ADR 0008's amendment of 2026-12-08:
``_LAPLACE_SMOOTH_OPS`` drops every positive-weight exact row's ``|h|`` from
the Laplace log density, so the likelihood is ``F_s = F − Σ_exact w_i |h_i|``,
and its gradient and Hessian are those of ``F_s``. Censored, interval and
truncation terms keep the full Laplace forms.
"""

from __future__ import annotations

from typing import Any  # heterogeneous design records

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

from mltpy._kink import laplace_kink_rows
from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import (
    _LAPLACE_OPS,
    _LAPLACE_SMOOTH_OPS,
    DistOps,
    _hessian_from_dist,
    _hessian_interaction,
    _interaction_nll_and_grad,
    _InteractionDesign,
    _negative_log_likelihood_from_dist,
)
from mltpy.variables import CensoredData, CensoringType

KINDS = [
    "exact",
    "right",
    "interval",
    "truncated",
    "scaled",
    "interaction",
    "interaction_scaled",
]


def _case(kind: str) -> dict[str, Any]:
    rng = np.random.default_rng(11)
    n = 40
    y = np.sort(rng.uniform(0.05, 0.95, n))
    X = rng.normal(size=(n, 2))
    w = rng.integers(0, 3, n).astype(np.float64)
    w[0] = 0.0
    case: dict[str, Any] = {
        "basis": BernsteinBasis(4, (0.0, 1.0)),
        "y": y,
        "X": X,
        "censoring": CensoringType.NONE,
        "weights": w,
        "offset": rng.normal(scale=0.1, size=n),
        "scaling": None,
        "theta": np.array([-1.3, -0.6, 0.1, 0.7, 1.6, 0.4, -0.3]),
    }
    if kind == "right":
        exact = np.where(np.arange(n) % 3 == 0, np.nan, y)
        case["y"] = CensoredData(
            exact=exact, lower=y.copy(), upper=np.where(np.isnan(exact), np.inf, y)
        )
        case["censoring"] = CensoringType.RIGHT
    elif kind == "interval":
        exact = np.where(np.arange(n) % 3 == 0, np.nan, y)
        case["y"] = CensoredData(
            exact=exact,
            lower=np.where(np.isnan(exact), y - 0.04, y),
            upper=np.where(np.isnan(exact), y + 0.04, y),
        )
        case["censoring"] = CensoringType.INTERVAL
    elif kind == "truncated":
        case["y"] = CensoredData(
            exact=y.copy(), lower=y.copy(), upper=y.copy(), trunc_lower=0.5 * y
        )
    elif kind == "scaled":
        case["scaling"] = X[:, :1]
        case["theta"] = np.r_[case["theta"], 0.35]
    elif kind.startswith("interaction"):
        case["basis"] = InteractionBasis(
            BernsteinBasis(3, (0.0, 1.0)), BernsteinBasis(1, (-4.0, 4.0))
        )
        case["X"] = X[:, :1]
        theta = np.r_[np.linspace(-1.2, 1.4, 4), np.linspace(-0.9, 1.9, 4)]
        case["theta"] = theta.reshape(2, 4).T.ravel()
        if kind == "interaction_scaled":
            case["scaling"] = X[:, 1:]
            case["theta"] = np.r_[case["theta"], -0.25]
    return case


def _evaluate(
    case: dict[str, Any], dist: DistOps
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    basis, y, X, w = case["basis"], case["y"], case["X"], case["weights"]
    off, S, theta = case["offset"], case["scaling"], case["theta"]
    if isinstance(basis, InteractionBasis):
        kron = _InteractionDesign.build(basis, y, X, w)
        f, g = _interaction_nll_and_grad(
            kron, theta, dist, weights=w, offset=off, scaling=S
        )
        H = _hessian_interaction(kron, theta, dist, weights=w, offset=off, scaling=S)
        return f, g, H
    out = _negative_log_likelihood_from_dist(
        theta,
        basis,
        y,
        X,
        case["censoring"],
        True,
        dist,
        weights=w,
        offset=off,
        scaling=S,
    )
    assert isinstance(out, tuple)
    H = _hessian_from_dist(
        theta,
        basis,
        y,
        X,
        case["censoring"],
        dist,
        weights=w,
        offset=off,
        scaling=S,
    )
    return out[0], out[1], H


@pytest.mark.parametrize("kind", KINDS)
def test_smooth_part_drops_exactly_the_exact_row_abs_terms(kind: str) -> None:
    case = _case(kind)
    f, g, H = _evaluate(case, _LAPLACE_OPS)
    f_s, g_s, H_s = _evaluate(case, _LAPLACE_SMOOTH_OPS)
    kink = laplace_kink_rows(
        case["basis"],
        case["y"],
        case["X"],
        case["weights"],
        case["offset"],
        case["scaling"],
        {},
    )
    assert kink is not None
    theta = case["theta"]
    h, J = kink(theta)
    assert np.min(np.abs(h)) > 1e-6  # every sign is resolved
    c = kink.weights * np.sign(h)
    # F_s can be far smaller than F: compare on F's scale.
    assert_allclose(f_s, f - kink.weights @ np.abs(h), rtol=0, atol=1e-13 * abs(f))
    assert_allclose(g_s, g - J.T @ c, rtol=1e-12, atol=1e-12)
    assert_allclose(H_s, H - kink.hessian(theta, c), rtol=1e-12, atol=1e-12)


def test_smooth_part_gradient_is_continuous_across_a_kink() -> None:
    y = np.array([0.2, 0.4, 0.6, 0.8])
    basis = BernsteinBasis(1, (0.0, 1.0))
    # h(0.4) = 0.6 θ0 + 0.4 θ1 = 0 at θ1 = −1.5 θ0; step across it.
    grads = []
    for eps in (-1e-9, 1e-9):
        out = _negative_log_likelihood_from_dist(
            np.array([-1.0, 1.5 + eps]),
            basis,
            y,
            None,
            CensoringType.NONE,
            True,
            _LAPLACE_SMOOTH_OPS,
        )
        assert isinstance(out, tuple)
        grads.append(out[1])
    assert_allclose(grads[0], grads[1], atol=1e-8)


def test_full_laplace_gradient_jumps_across_the_same_kink() -> None:
    """The contrast: with the |h| term the row's weight flips sign."""
    y = np.array([0.2, 0.4, 0.6, 0.8])
    basis = BernsteinBasis(1, (0.0, 1.0))
    grads = []
    for eps in (-1e-9, 1e-9):
        out = _negative_log_likelihood_from_dist(
            np.array([-1.0, 1.5 + eps]),
            basis,
            y,
            None,
            CensoringType.NONE,
            True,
            _LAPLACE_OPS,
        )
        assert isinstance(out, tuple)
        grads.append(out[1])
    # Row 0.4's ∇h = (0.6, 0.4), weight 1: the jump is 2∇h.
    assert_allclose(grads[1] - grads[0], [1.2, 0.8], atol=1e-8)


def test_the_flag_is_off_by_default() -> None:
    assert not _LAPLACE_OPS.smooth_part
    assert _LAPLACE_SMOOTH_OPS.smooth_part
    assert _LAPLACE_SMOOTH_OPS.kind == _LAPLACE_OPS.kind == "laplace"
