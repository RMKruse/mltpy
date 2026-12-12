"""Scaled exact-data gradients against the independent likelihood oracle (#221).

On a scaled fit ``h = h₀(y)·f + x_d·β + offset`` with ``f = exp(0.5·X_s·γ)``,
the basis-coefficient block of ∂(−ℓ)/∂θ over exact rows is

    Aᵀ(f ∘ w ∘ ns) − Dᵀ(w / h₀')

(``A`` the design, ``D`` its y-derivative, ``ns`` the negative score
``−∂log f_Z/∂h``), which equals ``(A·diag f)ᵀ(w ∘ ns) − …`` exactly; only
rounding differs.  Both kernels (shift ``_ll_and_grad_none`` and interaction
``_ll_and_grad_interaction_none``) are checked through
:func:`negative_log_likelihood` against complex-step gradients of the
oracle in ``tests/_likelihood_oracle.py``, which imports nothing from mltpy.
"""

from __future__ import annotations

import tracemalloc
import warnings
from typing import Literal

import _likelihood_oracle as O
import numpy as np
import pytest
from numpy.testing import assert_allclose

from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.likelihood import (
    _get_dist,
    _InteractionDesign,
    _ll_and_grad_interaction_none,
    negative_log_likelihood,
)

type Weighting = Literal["none", "positive", "some_zero"]

# Analytic links only: the oracle's complex step is exact for them.
LINKS = ("normal", "logistic", "min_extreme_value")
N = 9
ORDER = 3
SUPPORT = (0.0, 1.0)


def _rows(
    weighting: Weighting, offset: bool, q_s: int, tails: bool
) -> tuple[O.Arr, O.Arr, O.Arr | None, O.Arr | None, O.Arr]:
    """Responses, one covariate, weights, offset and scaling columns."""
    rng = np.random.default_rng(221 + q_s)
    y = np.linspace(0.05, 0.95, N)
    x = rng.uniform(0.0, 1.0, (N, 1))
    weights: O.Arr | None = None
    if weighting != "none":
        weights = rng.uniform(0.3, 2.5, N)
        if weighting == "some_zero":
            weights[[1, 4, 7]] = 0.0
    off: O.Arr | None = None
    if offset or tails:
        off = rng.normal(0.0, 0.4, N) if offset else np.zeros(N)
        if tails:
            # h far into both tails of every link (log f still finite).
            off[::3] += 25.0
            off[1::3] -= 25.0
    Xs = rng.normal(0.0, 0.6, (N, q_s))
    return y, x, weights, off, Xs


def _cases() -> list[tuple[Weighting, bool, int, bool]]:
    weightings: tuple[Weighting, ...] = ("none", "positive", "some_zero")
    return [
        (weighting, offset, q_s, tails)
        for weighting in weightings
        for offset in (False, True)
        for q_s in (1, 2)
        for tails in (False, True)
    ]


CASES = pytest.mark.parametrize(("weighting", "offset", "q_s", "tails"), _cases())


@pytest.mark.parametrize("link", LINKS)
@CASES
def test_scaled_shift_gradient_matches_oracle(
    link: str, weighting: Weighting, offset: bool, q_s: int, tails: bool
) -> None:
    y, x, weights, off, Xs = _rows(weighting, offset, q_s, tails)
    X = np.column_stack([x[:, 0], np.cos(3.0 * y)])
    theta = np.r_[[-1.2, -0.3, 0.4, 1.5], [0.7, -0.4], np.linspace(0.3, -0.2, q_s)]
    d = O.Design(link, ORDER, SUPPORT, y, y, y, X=X, Xs=Xs, offset=off, weights=weights)

    def objective(t: O.CArr) -> O.Scalar:
        return O.mean_nll(d, t) * d.W

    value, grad = negative_log_likelihood(
        theta,
        BernsteinBasis(ORDER, SUPPORT),
        y,
        X=X,
        weights=weights,
        offset=off,
        scaling=Xs,
        base_distribution=link,
        gradient=True,
    )
    assert_allclose(value, objective(theta), rtol=1e-6, atol=1e-10)
    assert_allclose(grad, O.grad_complex_step(objective, theta), rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("link", LINKS)
@CASES
@pytest.mark.filterwarnings("ignore:scaling= with InteractionBasis:UserWarning")
def test_scaled_interaction_gradient_matches_oracle(
    link: str, weighting: Weighting, offset: bool, q_s: int, tails: bool
) -> None:
    y, x, weights, off, Xs = _rows(weighting, offset, q_s, tails)
    a, ad = O.bernstein(y, ORDER, SUPPORT)
    bx, _ = O.bernstein(x[:, 0], 2, SUPPORT)
    # Every column of Θ ascending, so h' > 0 on the partition-of-unity x-basis.
    Theta = np.column_stack(
        [[-1.2, -0.3, 0.4, 1.5], [-0.8, 0.1, 0.5, 2.0], [-1.5, -1.0, 0.2, 0.9]]
    )
    theta = np.r_[Theta.ravel(), np.linspace(0.3, -0.2, q_s)]
    d = O.InteractionDesign(link, a, ad, bx, Xs=Xs, offset=off, weights=weights)

    def objective(t: O.CArr) -> O.Scalar:
        return d.F(t) * d.W

    value, grad = negative_log_likelihood(
        theta,
        InteractionBasis(BernsteinBasis(ORDER, SUPPORT), BernsteinBasis(2, SUPPORT)),
        y,
        X=x,
        weights=weights,
        offset=off,
        scaling=Xs,
        base_distribution=link,
        gradient=True,
    )
    assert_allclose(value, objective(theta), rtol=1e-6, atol=1e-10)
    assert_allclose(grad, O.grad_complex_step(objective, theta), rtol=1e-6, atol=1e-10)


@pytest.mark.filterwarnings("ignore:scaling= with InteractionBasis:UserWarning")
def test_scaled_interaction_gradient_allocates_no_scaled_design() -> None:
    """The ``vec(Θ)`` block reduces ``f ∘ w ∘ ns`` against the design itself.

    A scaled ``n × p·q`` copy of the design would be 8·n·p·q bytes; the kernel's
    traced peak stays below half of that.
    """
    n, p, q = 20_000, 7, 4
    rng = np.random.default_rng(0)
    y = rng.uniform(0.02, 0.98, n)
    x = rng.uniform(0.0, 1.0, (n, 1))
    xs = rng.normal(0.0, 0.5, (n, 1))
    basis = InteractionBasis(
        BernsteinBasis(p - 1, SUPPORT), BernsteinBasis(q - 1, SUPPORT)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        kron = _InteractionDesign.build(basis, y, x)
    theta = np.r_[np.repeat(np.cumsum(np.r_[-2.0, np.full(p - 1, 0.6)]), q), 0.3]
    dist = _get_dist("normal")
    _ll_and_grad_interaction_none(kron, theta, dist, scaling=xs)
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        _ll_and_grad_interaction_none(kron, theta, dist, scaling=xs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak - before < 0.5 * 8 * n * p * q
