"""Laplace kink candidates for the polish and the library gate (ADRs 0008, 0018).

On a *Laplace kink fit* (``GLOSSARY.md``) every positive-weight exact row
``i`` contributes ``w_i |h_i(θ)|`` to the negative log-likelihood, which is
not differentiable at ``h_i = 0``. The rows whose ``h_i`` depends on a free
coefficient are the *kink candidates*: the rows the polish may hold at
``h_i = 0`` as *kink rows* (ADR 0008, amendment of 2026-12-08, Decisions 1–3;
ADR 0017, Decision 3). A row that pins make constant is not a candidate. Its
``|h|`` term is a constant of the fit. The library gate's kink certificate
(ADR 0018) reads its kink rows from the same candidates.

Transformation
--------------
With ``θ = [θ_b | β | γ]`` on the shift path (``p = order + 1``, ``q`` shift
columns) and ``θ = [vec_C(Θ) | γ]`` on the interaction path (``p = p_y·p_x``,
``q = 0``, the tensor design in place of ``B``),

.. math::

    h_i(θ) = (B_i θ_b)\\, f_i + x_iᵀβ + \\text{offset}_i,
    \\qquad f_i = \\exp(0.5\\, s_iᵀγ),

so ``∂h_i/∂θ = [B_i f_i | x_i | 0.5 (B_i θ_b) f_i s_i]`` and, on scaled
designs only,

.. math::

    Σ_i v_i ∇²h_i = \\begin{pmatrix} 0 & 0 & 0.5 Σ v_i f_i B_i s_iᵀ \\\\
    0 & 0 & 0 \\\\ · & 0 & 0.25 Σ v_i (B_i θ_b) f_i s_i s_iᵀ \\end{pmatrix}

(symmetric). Without scaling ``h`` is linear in θ.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.variables import CensoredData

type Vec = NDArray[np.float64]
type Mat = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class LaplaceKinkRows:
    """The kink candidates of one fit, evaluated at θ.

    Parameters
    ----------
    B:
        Basis rows of the candidates, shape ``(m, p)``.
    X:
        Shift covariates of the candidates, shape ``(m, q)`` (``q = 0`` on
        the interaction path).
    S:
        Scaling covariates, shape ``(m, q_s)``, or ``None``.
    offset:
        Offsets of the candidates, shape ``(m,)``.
    weights:
        ``w_i / W``: the candidates' weights on ``F``'s mean-weight scale.
    rows:
        The candidates' indices into the fit's observations.
    free:
        Mask over θ of the coefficients the fit's pins leave free.
    """

    B: Mat
    X: Mat
    S: Mat | None
    offset: Vec
    weights: Vec
    rows: NDArray[np.intp]
    free: NDArray[np.bool_]

    @property
    def n_params(self) -> int:
        """Length of θ."""
        return int(self.free.size)

    @property
    def curved(self) -> bool:
        """Whether ``h`` is nonlinear in θ (a scaled design)."""
        return self.S is not None

    def _parts(self, theta: Vec) -> tuple[Vec, Vec]:
        p, q = self.B.shape[1], self.X.shape[1]
        h0 = self.B @ theta[:p]
        if self.S is None:
            return h0, np.ones_like(h0)
        return h0, np.exp(0.5 * (self.S @ theta[p + q :]))

    def __call__(self, theta: Vec) -> tuple[Vec, Mat]:
        """``h(θ)`` and ``∂h/∂θ`` at the candidates."""
        p, q = self.B.shape[1], self.X.shape[1]
        h0, f = self._parts(theta)
        h = h0 * f + self.X @ theta[p : p + q] + self.offset
        blocks = [self.B * f[:, None], self.X]
        if self.S is not None:
            blocks.append(0.5 * (h0 * f)[:, None] * self.S)
        return h, np.hstack(blocks)

    def roundoff(self, theta: Vec) -> Vec:
        """Bound on the rounding error of each candidate's ``h(θ)``.

        ``γ_m = mε / (1 − mε)`` bounds the relative error of a length-m sum
        of products, applied to the sum of absolute terms
        ``|B_i|·|θ_b| f_i + |x_i|·|β| + |offset_i|``. ``m = 2·len(θ) + 10``
        covers the scaling factor's extra operations. Where ``|h_i|`` is
        within it, the sign of ``h_i`` is unresolved.
        """
        p, q = self.B.shape[1], self.X.shape[1]
        _, f = self._parts(theta)
        size = np.abs(theta)
        terms = (
            (np.abs(self.B) @ size[:p]) * f
            + np.abs(self.X) @ size[p : p + q]
            + np.abs(self.offset)
        )
        m_eps = (2 * theta.size + 10) * np.finfo(np.float64).eps
        return np.asarray(m_eps / (1 - m_eps) * terms, dtype=np.float64)

    def hessian(self, theta: Vec, v: Vec) -> Mat:
        """``Σ_i v_i ∇²h_i(θ)``; zero without scaling."""
        H = np.zeros((self.n_params, self.n_params), dtype=np.float64)
        if self.S is None:
            return H
        p, q = self.B.shape[1], self.X.shape[1]
        h0, f = self._parts(theta)
        vf = v * f
        cross = 0.5 * (self.B * vf[:, None]).T @ self.S
        g = p + q
        H[:p, g:] = cross
        H[g:, :p] = cross.T
        H[g:, g:] = 0.25 * (self.S * (vf * h0)[:, None]).T @ self.S
        return H


def positive_exact_rows(
    y: NDArray[np.float64] | CensoredData, weights: NDArray[np.float64] | None
) -> NDArray[np.bool_]:
    """Mask of the exact rows of positive weight.

    A Laplace fit with at least one such row is a *Laplace kink fit*
    (``GLOSSARY.md``): its likelihood has ``|h|`` terms.

    Parameters
    ----------
    y:
        Responses; the exact rows of a :class:`~mltpy.variables.CensoredData`
        are those with a finite ``exact`` value.
    weights:
        Observation weights on any scale, or ``None`` for unit weights.

    Returns
    -------
    NDArray[np.bool_]
        One entry per row of ``y``.
    """
    exact = y.exact if isinstance(y, CensoredData) else y
    keep = np.isfinite(exact)
    return keep if weights is None else keep & (weights > 0)


def laplace_kink_rows(
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    solver_weights: NDArray[np.float64],
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
    pins: dict[int, float],
) -> LaplaceKinkRows | None:
    """The kink candidates of a Laplace fit, or ``None`` if it has no exact row.

    Parameters
    ----------
    basis:
        The fit's response basis; an :class:`~mltpy.basis.InteractionBasis`
        takes the covariates ``X`` into its tensor design.
    y:
        Responses; the exact rows of a :class:`~mltpy.variables.CensoredData`
        are those with a finite ``exact`` value.
    X, offset, scaling:
        The fit's shift covariates, offset and scaling design (``None`` when
        absent).
    solver_weights:
        The solver's unit-sum weights ``w_i / W`` (``optimizer._solver_weights``),
        so that each candidate's box is the weight of its ``|h|`` term in
        ``F``. Rows of zero weight have no ``|h|`` term.
    pins:
        Fixed coefficients by index (``lower``, ``upper``, ``fixed_params``).
        A row whose ``h`` depends on none of the free coefficients is not a
        candidate.

    Returns
    -------
    LaplaceKinkRows or None
        ``None`` when the fit has no positive-weight exact row: a
        censored-only Laplace fit is not a kink fit. Otherwise the movable
        candidates, possibly none.
    """
    exact = y.exact if isinstance(y, CensoredData) else np.asarray(y, np.float64)
    w = np.asarray(solver_weights, dtype=np.float64)
    if w.shape != exact.shape:
        raise ValueError(
            f"Expected solver_weights of shape {exact.shape}; got {w.shape}."
        )
    keep = positive_exact_rows(y, w)
    if not np.any(keep):
        return None
    idx = np.flatnonzero(keep)
    x = None if X is None else np.asarray(X, dtype=np.float64)[idx]
    if isinstance(basis, InteractionBasis):
        if x is None:
            raise ValueError(
                "Expected covariates X for an InteractionBasis Laplace fit; got X=None."
            )
        B = basis.evaluate(exact[idx], x)
        Xs = np.zeros((idx.size, 0))
    else:
        B = basis.evaluate(exact[idx])
        Xs = np.zeros((idx.size, 0)) if x is None else x
    S = None if scaling is None else np.asarray(scaling, dtype=np.float64)[idx]
    p, q = B.shape[1], Xs.shape[1]
    n_params = p + q + (0 if S is None else S.shape[1])
    free = np.ones(n_params, dtype=np.bool_)
    free[[j for j in pins if 0 <= j < n_params]] = False
    movable = np.any(B[:, free[:p]] != 0, axis=1) | np.any(
        Xs[:, free[p : p + q]] != 0, axis=1
    )
    if S is not None:
        movable |= np.any(S[:, free[p + q :]] != 0, axis=1)
    off = np.zeros(idx.size) if offset is None else np.asarray(offset, np.float64)[idx]
    return LaplaceKinkRows(
        B=np.asarray(B[movable], dtype=np.float64),
        X=np.asarray(Xs[movable], dtype=np.float64),
        S=None if S is None else S[movable],
        offset=off[movable],
        weights=w[idx][movable],
        rows=idx[movable],
        free=free,
    )
