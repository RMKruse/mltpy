"""THROWAWAY prototype: censored, truncated, shifted and scaled interactions.

Not library code. It answers one question: can the *shift path's* kernels in
``mltpy.likelihood`` (``_likelihood_kernels`` and everything under it) evaluate
an interaction model ``h = (a(y)⊗b(x))ᵀvec(Θ)·f + x_d·β + offset`` unchanged,
if the only thing swapped is what ``basis.evaluate`` returns?

The kernels reach the response basis only through ``basis.order``,
``basis.evaluate(values)`` and ``basis.evaluate_with_derivative(values)``.
``RowBasis`` therefore takes ``values`` as an ``(m, 2)`` array ``[y, x]`` and
returns ``a(y)⊗b(x)``; ``θ = [vec_C(Θ) | β | γ]`` and ``p`` becomes ``p·q``.

Truncation is written as ``ℓ = ℓ_uncond − ℓ_interval(t_lower, t_upper)``, so it
uses the interval kernels too, scaling included.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from mltpy.basis import InteractionBasis
from mltpy.likelihood import (
    _Bounds,
    _check_finite_ll,
    _Groups,
    _IntervalRows,
    _likelihood_kernels,
    _Point,
    _Rows,
)
from mltpy.variables import CensoredData, CensoringType


@dataclass(frozen=True)
class RowBasis:
    """A response 'basis' whose values carry their row's covariate."""

    ib: InteractionBasis

    @property
    def order(self) -> int:
        return self.ib.n_params - 1

    def evaluate(self, v: np.ndarray) -> np.ndarray:
        return self.ib.evaluate(v[:, 0], v[:, 1])

    def evaluate_with_derivative(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.ib.evaluate_with_derivative(v[:, 0], v[:, 1])


def _attach(group: Any, x: np.ndarray) -> Any:
    """Put each row's covariate next to its response value."""
    if group is None:
        return None
    if isinstance(group, _Groups):
        return _Groups(*(_attach(g, x) for g in (group.exact, group.censored, group.interval)))
    if isinstance(group, _IntervalRows):
        return _IntervalRows(*(_attach(g, x) for g in (group.both, group.only_hi, group.only_lo)))
    xr = x if group.rows.index is None else x[group.rows.index]
    if isinstance(group, _Bounds):
        return _Bounds(
            np.column_stack([group.lower, xr]), np.column_stack([group.upper, xr]), group.rows
        )
    assert isinstance(group, _Point)
    return _Point(np.column_stack([group.y, xr]), group.rows)


@dataclass(frozen=True)
class RowDesign:
    """`_LikelihoodDesign` for an interaction fit on any response."""

    basis: InteractionBasis
    y: Any
    X: np.ndarray  # interacting covariate
    weights: np.ndarray | None
    offset: np.ndarray | None
    scaling: np.ndarray | None
    X_shift: np.ndarray | None
    censoring: CensoringType
    kernels: Any
    trunc: Any

    @classmethod
    def build(cls, basis, y, X, *, X_shift=None, weights=None, offset=None,
              scaling=None, censoring=CensoringType.NONE) -> RowDesign:
        x = basis._coerce_x(X)
        k = _likelihood_kernels(y, censoring, X_shift, weights, offset, scaling)
        k = replace(k, rows=_attach(k.rows, x))
        trunc = None
        if isinstance(y, CensoredData) and (y.trunc_lower is not None or y.trunc_upper is not None):
            inf = np.full(y.n, np.inf)
            tl = -inf if y.trunc_lower is None else y.trunc_lower
            tu = inf if y.trunc_upper is None else y.trunc_upper
            window = CensoredData(exact=np.full(y.n, np.nan), lower=tl, upper=tu)
            t = _likelihood_kernels(
                window, CensoringType.INTERVAL, X_shift, weights, offset, scaling
            )
            trunc = replace(t, rows=_attach(t.rows, x))
        return cls(basis, y, X, weights, offset, scaling, X_shift, censoring, k, trunc)

    def reweighted(self, weights):
        return RowDesign.build(self.basis, self.y, self.X, X_shift=self.X_shift,
                               weights=weights, offset=self.offset,
                               scaling=self.scaling, censoring=self.censoring)

    @property
    def n(self) -> int:
        return self.y.n if isinstance(self.y, CensoredData) else len(self.y)

    @property
    def _q(self) -> tuple[int, int]:
        return (0 if self.X_shift is None else self.X_shift.shape[1],
                0 if self.scaling is None else self.scaling.shape[1])

    def log_likelihood(self, theta, dist) -> float:
        rb, q = RowBasis(self.basis), self._q
        ll = self.kernels.ll(theta, rb, dist, *q)
        if self.trunc is not None:
            ll = ll - self.trunc.ll(theta, rb, dist, *q)
        _check_finite_ll(ll)
        return float(ll)

    def nll(self, theta, dist) -> float:
        return -self.log_likelihood(theta, dist)

    def nll_and_grad(self, theta, dist):
        rb, q = RowBasis(self.basis), self._q
        ll, g = self.kernels.ll_and_grad(theta, rb, dist, *q)
        if self.trunc is not None:
            lt, gt = self.trunc.ll_and_grad(theta, rb, dist, *q)
            ll, g = ll - lt, g - gt
        _check_finite_ll(ll)
        return float(-ll), g

    def hessian(self, theta, dist):
        rb, q = RowBasis(self.basis), self._q
        H = self.kernels.hess(theta, rb, dist, *q)
        if self.trunc is not None:
            H = H - self.trunc.hess(theta, rb, dist, *q)
        return H

    def score_rows(self, theta, dist):
        rb, q = RowBasis(self.basis), self._q
        out = np.zeros((self.n, len(theta)))
        self.kernels.scores(theta, rb, dist, *q, out)
        if self.trunc is not None:
            t = np.zeros_like(out)
            self.trunc.scores(theta, rb, dist, *q, t)
            out = out - t
        return out


def r_to_layout(theta_r: np.ndarray, p: int, q: int) -> np.ndarray:
    """R's column-major ``[Θ | β | γ]`` to mltpy's ``[vec_C(Θ) | β | γ]``."""
    perm = r_perm(len(theta_r), p, q)
    return np.asarray(theta_r, float)[perm]


def r_perm(m: int, p: int, q: int) -> np.ndarray:
    idx = np.arange(p * q).reshape((p, q), order="F").ravel()
    return np.concatenate([idx, np.arange(p * q, m)])
