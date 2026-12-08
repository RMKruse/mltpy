"""Active-set Newton polish for augmented-Lagrangian fits (issue #177, ADR 0008).

auglag stops at a KKT residual near its stall floor. Along weakly identified
directions its θ can then lie about 1e-5 (relative) from the constrained
minimiser, and where it lies depends on the start. This module refines such
a point on the constraints that are active there.

Problem
-------
Starting from a point ``θ₀`` that the augmented Lagrangian returned, refine

.. math::

    \\min_θ F(θ) \\quad \\text{s.t.} \\quad Aθ ≥ b,\\; g(θ) ≥ 0,\\; Cθ = d,

where ``F`` is the solver objective (the mean-weight negative log-likelihood,
ADR 0006) and ``g`` is an optional smooth nonlinear block (the scaled
exponential support rows, ADR 0005).

Method (Nocedal & Wright, *Numerical Optimization*, 2nd ed., §15.3, §16.5, §18.1)
--------------------------------------------------------------------------------
1. **Working set.** ``W`` holds every equality row and every inequality row
   whose distance to its boundary, ``s_i(θ₀) / ‖∇s_i(θ₀)‖₂``, is at most
   ``1e-6``. Violated rows are included.
2. **Restoration.** Minimum-norm Gauss-Newton corrections
   ``θ ← θ − M_W⁺ r_W(θ)`` put θ on the working rows. ``M_W`` is the working
   Jacobian and ``r_W`` the row residuals. For linear rows one correction is
   exact; nonlinear rows converge quadratically. If the residual cannot be
   removed, the working rows contradict each other, and ``θ₀`` is returned
   unconverged.
3. **Null-space Newton step.** ``Z`` is an orthonormal basis of
   ``null(M_W)``, from an SVD with a rank cut. Linearly dependent working
   rows (LICQ failure) are therefore harmless. The step is
   ``p = −Z H_r⁻¹ Zᵀ∇F``. ``H_r`` is ``Zᵀ ∇²L Z`` with
   ``∇²L = ∇²F − Σ_{i∈W} λ_i ∇²g_i``, and its eigenvalues are replaced by
   ``max(|w|, 1e-12·max|w|)`` (§3.4).
4. **Ratio test and line search.** The step is cut where it would cross an
   inactive inequality row, to first order. That row joins ``W`` when the
   cut step is taken. Backtracking requires the Armijo decrease. Once the
   predicted decrease ``−α∇Fᵀp`` falls below the round-off of ``F``, the
   step is taken instead if it reduces ``‖Zᵀ∇F‖∞``. A trial point outside the
   likelihood's domain
   (:class:`~mltpy.likelihood.InfeasibleParameterError`) halves the step.
5. **Stopping and release.** The loop settles when the full Newton step at θ
   would move it by at most ``1e-10·(1 + ‖θ‖∞)``. This measures distance to
   the minimiser through the curvature, so it does not depend on the
   gradient's scale or on ``F``'s value. A start near the optimum is
   therefore still stepped, and a gently sloping valley (small gradient,
   smaller curvature) is not mistaken for a minimiser. The loop also settles
   when the full step's predicted decrease is below ``F``'s round-off and no
   backtrack reduces ``‖Zᵀ∇F‖∞``: the gradient's noise floor. A line search
   that fails above ``F``'s resolution, and the iteration cap, end the loop
   unconverged. Settled, the multipliers ``λ`` are fitted by bounded least
   squares,
   ``∇F ≈ M_Wᵀλ`` with ``λ ≥ 0`` on inequality rows. If the residual
   ``r = ∇F − M_Wᵀλ`` exceeds ``1e-8·‖∇F‖∞``, the KKT signs fail. By the
   Moreau decomposition, ``−r`` is then a feasible descent direction: it
   keeps every equality row and enters every inequality row of ``W``. The
   row that ``−r`` enters fastest leaves ``W``. This choice stays valid when
   the multipliers are not unique, and each row is released at most once.

The **feasibility price** ``Σ_{i ∈ W₀ ∩ W} |λ_i| |c_i(θ₀)|`` (equality rows
included) is the first-order change in ``F`` from moving ``θ₀``'s working
rows exactly onto their boundaries. The caller uses it when comparing the
polished point with ``θ₀`` (ADR 0008).

Kink rows (ADR 0008, amendment of 2026-12-08)
---------------------------------------------
On a Laplace kink fit the objective is ``F = F_s + Σ_{i∈E} w_i |h_i(θ)|``
over the *kink candidates* ``E``, the movable positive-weight exact rows.
``F_s`` is the smooth part (ADR 0017, Decision 5) and ``w_i`` is row
``i``'s weight on ``F``'s mean-weight scale. The problem's ``fun`` and
``hess`` are then ``F_s`` and ``∇²F_s``. The ``kink`` block supplies ``h``,
``∂h/∂θ``, the ``w_i`` and ``Σ v_i ∇²h_i``.

- **Working set.** ``W`` may hold *kink rows*, held at ``h_i = 0`` like an
  equality row. Each candidate outside ``W`` keeps a side ``σ_i = ±1``: the
  sign of ``h_i`` at the start, or the side a release moved it to. Where
  every kink row of ``W`` is at 0 and every other candidate keeps its side,
  ``F`` equals the smooth model
  ``F_W(θ) = F_s(θ) + Σ_{i∈E∖W} w_i σ_i h_i(θ)``. This is ADR 0017's
  ``F_smooth`` with the kink set ``W ∩ E``, written with a fixed side so
  that it stays defined where ``h_i`` rounds to 0. Restoration, the Newton
  step, the line search and the stop test all use ``F_W``. ``∇²L`` adds
  ``Σ_{E∖W} w_i σ_i ∇²h_i − Σ_{W∩E} λ_i ∇²h_i``, which is non-zero only
  where ``h`` is nonlinear (scaled designs).
- **Entry.** The starting ``W`` holds the candidates with
  ``|h_i| / ‖∇h_i‖₂ ≤ 1e-6``. In the ratio test a candidate outside ``W`` is
  the inequality row ``σ_i h_i ≥ 0``. A step that would cross ``h_i = 0`` is
  therefore cut there, and the row joins ``W``.
- **Multipliers.** A kink row's multiplier is boxed, ``|λ_i| ≤ w_i``, in
  place of ``λ ≥ 0``. A settled point whose bounded least-squares residual
  is negligible therefore meets the kink certificate's condition
  ``∇F_s = Σ_{E∖W} −σ_i w_i ∇h_i + Σ_{W∩E} s_i w_i ∇h_i + Mᵀμ`` with
  ``|s_i| ≤ 1`` (ADR 0017).
- **Release.** The residual ``r`` of the projection of ``∇F_W`` onto
  ``{M_Wᵀλ}`` over the box and sign constraints again gives a descent
  direction ``−r`` of ``F`` itself. Along ``−r`` the ``|h|`` terms of the
  kink rows it moves add exactly what ``λᵀM_W(−r)`` removes, so the
  first-order change is ``−‖r‖²``. A kink row can leave on either side, so
  it is ranked by ``|rate|``. Once released, it keeps the side that ``−r``
  moves it to.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.linalg import LinAlgError
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from mltpy.likelihood import InfeasibleParameterError

type Vec = NDArray[np.float64]
type Mat = NDArray[np.float64]

# Distance s_i/‖∇s_i‖₂ at or below which a row joins the starting working set
# (#177 decision 2: 10 × auglag's historical raw feas_tol).
_ACTIVE_TOL = 1e-6
_MAX_ITER = 30
# A Newton step no longer than this, relative to 1 + ‖θ‖∞, settles the loop.
_STEP_TOL = 1e-10
# ‖Zᵀ∇F‖∞ at or below this fraction of ‖∇F‖∞ is round-off: no step is taken.
_GRAD_FLOOR = 1e-14
# Sign-constrained KKT residual, relative to ‖∇F‖∞, that triggers a release.
_RELEASE_TOL = 1e-8
# Relative floor on |eigenvalues| of the reduced Hessian, and rank cut of M_W.
_EIG_FLOOR = 1e-12
_RANK_TOL = 1e-12
_EPS = float(np.finfo(np.float64).eps)
# Row residual, relative to the row's magnitude, that ends restoration: a few
# ulps, so working rows (pins especially) hold to rounding, and auglag's
# reported λ − ρh is not inflated by ρ·h when ρ is large. And the distance a
# working row may keep afterwards before the set is inconsistent.
_RESTORE_TOL = 4.0 * _EPS
_CONSISTENT_TOL = 1e-10
_MAX_RESTORE = 8
_ARMIJO = 1e-4
_MAX_BACKTRACK = 40
# Round-off resolution of F, relative to max(1, |F|).
_RESOLUTION = 64.0 * _EPS


class NonlinearRows(Protocol):
    """Smooth inequality block ``θ ↦ (g(θ), ∂g/∂θ)`` with ``Σ v_i ∇²g_i``.

    :class:`~mltpy.constraints.ScaledSupportConstraint` satisfies it.
    """

    def __call__(self, theta: Vec) -> tuple[Vec, Mat]: ...  # noqa: D102

    def hessian(self, theta: Vec, v: Vec) -> Mat: ...  # noqa: D102


class KinkRows(Protocol):
    """Laplace kink candidates ``θ ↦ (h(θ), ∂h/∂θ)`` with ``Σ v_i ∇²h_i``.

    ``weights`` holds each candidate's weight on ``F``'s mean-weight scale
    (``w_i / W``), all positive. ``curved`` says whether ``h`` is nonlinear
    in θ (scaled designs), that is, whether :meth:`hessian` can be non-zero.
    :class:`mltpy._kink.LaplaceKinkRows` satisfies it.
    """

    @property
    def weights(self) -> Vec: ...  # noqa: D102

    @property
    def curved(self) -> bool: ...  # noqa: D102

    def __call__(self, theta: Vec) -> tuple[Vec, Mat]: ...  # noqa: D102

    def hessian(self, theta: Vec, v: Vec) -> Mat: ...  # noqa: D102


@dataclass(frozen=True, eq=False)
class PolishProblem:
    """The constrained problem around one fit.

    Parameters
    ----------
    fun:
        ``θ ↦ (F(θ), ∇F(θ))``. It raises
        :class:`~mltpy.likelihood.InfeasibleParameterError` outside the
        likelihood's domain and must not return a penalty value.
    hess:
        ``θ ↦ ∇²F(θ)``.
    A, b:
        Linear inequality rows ``Aθ ≥ b``.
    C, d:
        Equality rows ``Cθ = d``.
    nonlinear:
        Optional smooth rows ``g(θ) ≥ 0``, stacked after ``A``.
    kink:
        Optional Laplace kink candidates (module Notes, "Kink rows"). When
        given, ``fun`` and ``hess`` are the smooth part ``F_s`` and its
        Hessian, without any candidate's ``w_i |h_i|`` term.
    """

    fun: Callable[[Vec], tuple[float, Vec]]
    hess: Callable[[Vec], Mat]
    A: Mat
    b: Vec
    C: Mat
    d: Vec
    nonlinear: NonlinearRows | None = None
    kink: KinkRows | None = None


@dataclass(frozen=True, eq=False)
class PolishResult:
    """Outcome of :func:`active_set_polish`.

    Parameters
    ----------
    theta:
        The polished point, or ``θ₀`` when the working set is inconsistent.
    converged:
        Whether the KKT conditions hold on a consistent working set, with
        the sign-constrained residual at most ``1e-8·‖∇F‖∞``.
    reason:
        Why the loop stopped.
    n_iter:
        Loop iterations (each evaluates ``F`` and usually ``∇²F``).
    working:
        Inequality rows in the final working set: linear rows first, then
        nonlinear rows offset by ``A.shape[0]``.
    multipliers_ineq:
        Multipliers ``λ ≥ 0`` of ``working`` at ``theta`` on ``F``'s scale.
    multipliers_eq:
        Multipliers of the equality rows at ``theta``.
    n_added:
        Rows added by the ratio test.
    n_released:
        Rows released by the sign test.
    price:
        ``Σ |λ_i| |c_i(θ₀)|`` over the starting working rows still in the
        final working set and the equality rows: the first-order change in
        ``F`` from moving ``θ₀`` onto them.
    kink_working:
        Kink rows in the final working set, as indices into the problem's
        kink candidates (empty without a kink block).
    multipliers_kink:
        Their multipliers, ``|λ_i| ≤ w_i``.
    """

    theta: Vec
    converged: bool
    reason: str
    n_iter: int
    working: NDArray[np.intp]
    multipliers_ineq: Vec
    multipliers_eq: Vec
    n_added: int
    n_released: int
    price: float
    kink_working: NDArray[np.intp] = field(
        default_factory=lambda: np.zeros(0, dtype=np.intp)
    )
    multipliers_kink: Vec = field(default_factory=lambda: np.zeros(0))


class _Rows:
    """Inequality rows (linear, then nonlinear), kink rows and equalities at θ.

    Row indices run over ``[linear | nonlinear | kink]``; ``m_ineq`` is the
    first kink index (it equals the number of inequality rows only when the
    problem has a kink block).
    """

    def __init__(self, problem: PolishProblem, theta0: Vec) -> None:
        self.problem = problem
        self.m_lin = int(problem.A.shape[0])
        self.m_ineq = self.m_lin
        if problem.kink is not None and problem.nonlinear is not None:
            self.m_ineq += int(np.size(problem.nonlinear(theta0)[0]))

    def ineq(self, theta: Vec) -> tuple[Vec, Mat]:
        values = self.problem.A @ theta - self.problem.b
        jac = self.problem.A
        if self.problem.nonlinear is not None:
            g, jg = self.problem.nonlinear(theta)
            values = np.concatenate([values, np.asarray(g, dtype=np.float64)])
            jac = np.vstack([jac, np.atleast_2d(np.asarray(jg, dtype=np.float64))])
        return np.asarray(values, dtype=np.float64), np.asarray(jac, dtype=np.float64)

    def kink_rows(self, theta: Vec) -> tuple[Vec, Mat]:
        """The kink candidates' ``h`` and Jacobian."""
        kink = self.problem.kink
        n = self.problem.A.shape[1]
        if kink is None:
            return np.zeros(0), np.zeros((0, n))
        h, J = kink(theta)
        h = np.asarray(h, dtype=np.float64).reshape(-1)
        return h, np.asarray(J, dtype=np.float64).reshape(h.size, n)

    def signed(self, theta: Vec, side: Vec | None) -> tuple[Vec, Mat]:
        """Inequality rows, then each kink candidate as the row ``σ_i h_i ≥ 0``."""
        values, jac = self.ineq(theta)
        if side is None:
            return values, jac
        h, J = self.kink_rows(theta)
        return np.concatenate([values, side * h]), np.vstack([jac, side[:, None] * J])

    def working(self, theta: Vec, rows: list[int]) -> tuple[Vec, Mat, Vec]:
        """Residuals, Jacobian and magnitudes of ``[ineq rows | equalities]``.

        A kink row's residual is ``h_i`` and its Jacobian row ``∇h_i``.
        """
        values, jac = self.ineq(theta)
        if self.problem.kink is not None and any(r >= self.m_ineq for r in rows):
            h, J = self.kink_rows(theta)
            values = np.concatenate([values, h])
            jac = np.vstack([jac, J])
        idx = np.asarray(rows, dtype=np.intp)
        r = np.concatenate([values[idx], self.problem.C @ theta - self.problem.d])
        M = np.vstack([jac[idx], self.problem.C])
        magnitude = 1.0 + np.abs(M) @ np.abs(theta) + np.abs(r)
        r = np.asarray(r, dtype=np.float64)
        return r, np.asarray(M, dtype=np.float64), magnitude


class _KinkState:
    """The kink candidates' weights and sides during one polish."""

    def __init__(self, m_ineq: int, weights: Vec, side: Vec) -> None:
        self.m_ineq = m_ineq
        self.weights = weights
        self.side = side

    def in_working(self, working: list[int]) -> NDArray[np.bool_]:
        mask = np.zeros(self.weights.size, dtype=np.bool_)
        for row in working:
            if row >= self.m_ineq:
                mask[row - self.m_ineq] = True
        return mask

    def box(self, working: list[int]) -> Vec | None:
        """``|λ|`` bounds per working row: ``w_i`` on kink rows, else ``inf``."""
        if not any(row >= self.m_ineq for row in working):
            return None
        return np.array(
            [
                self.weights[row - self.m_ineq] if row >= self.m_ineq else np.inf
                for row in working
            ],
            dtype=np.float64,
        )


def _objective(
    problem: PolishProblem,
    rows: _Rows,
    theta: Vec,
    working: list[int],
    kink: _KinkState | None,
) -> tuple[float, Vec]:
    """``F``, or with kink rows the piece model ``F_W`` and its gradient."""
    if kink is None:
        return problem.fun(theta)
    f, grad = problem.fun(theta)
    off = ~kink.in_working(working)
    if not np.any(off):
        return float(f), np.asarray(grad, dtype=np.float64)
    h, J = rows.kink_rows(theta)
    c = kink.weights[off] * kink.side[off]
    return float(f) + float(c @ h[off]), np.asarray(grad + J[off].T @ c)


def _distance(values: Vec, jac: Mat) -> Vec:
    norms = np.linalg.norm(jac, axis=1)
    return np.asarray(values / np.where(norms > 0.0, norms, 1.0), dtype=np.float64)


def _svd(M: Mat, n: int) -> tuple[Mat, Vec, Mat, Mat]:
    """Rank-truncated SVD ``(U_r, s_r, V_r)`` of ``M`` and a basis ``Z`` of null(M)."""
    if M.shape[0] == 0:
        return np.zeros((0, 0)), np.zeros(0), np.zeros((n, 0)), np.eye(n)
    if not np.isfinite(M).all():
        raise LinAlgError("nonfinite working-row Jacobian")
    U, s, Vt = np.linalg.svd(M, full_matrices=M.shape[0] < n)
    top = float(s[0]) if s.size else 0.0
    cut = max(_RANK_TOL, max(M.shape) * float(np.finfo(np.float64).eps)) * top
    rank = int(np.sum(s > cut)) if top > 0.0 else 0
    return U[:, :rank], s[:rank], Vt[:rank].T, Vt[rank:].T


def _restore(rows: _Rows, theta: Vec, working: list[int]) -> tuple[Vec, bool]:
    """Gauss-Newton onto the working rows; ``False`` if they are inconsistent."""
    for _ in range(_MAX_RESTORE):
        r, M, magnitude = rows.working(theta, working)
        if np.all(np.abs(r) <= _RESTORE_TOL * magnitude):
            return theta, True
        U_r, s_r, V_r, _ = _svd(M, theta.size)
        delta = V_r @ ((U_r.T @ r) / s_r)
        if np.max(np.abs(delta), initial=0.0) <= _EPS * (1.0 + np.max(np.abs(theta))):
            break  # the least-squares point of contradictory rows
        theta = theta - delta
    r, M, _ = rows.working(theta, working)
    return theta, bool(np.all(np.abs(_distance(r, M)) <= _CONSISTENT_TOL))


def _multipliers(M: Mat, n_ineq: int, grad: Vec, box: Vec | None = None) -> Vec:
    """Least-squares ``λ`` for ``∇F ≈ Mᵀλ`` with ``λ ≥ 0`` on inequality rows.

    ``box`` (one entry per working row before the equalities) instead bounds
    ``|λ_i| ≤ box_i`` wherever it is finite: the kink rows.
    """
    m = M.shape[0]
    if m == 0:
        return np.zeros(0)
    lower = np.concatenate([np.zeros(n_ineq), np.full(m - n_ineq, -np.inf)])
    upper: Vec | float = np.inf
    if box is not None:
        boxed = np.flatnonzero(np.isfinite(box))
        lower[boxed] = -box[boxed]
        upper = np.concatenate([box, np.full(m - n_ineq, np.inf)])
    sol = lsq_linear(M.T, grad, bounds=(lower, upper), method="bvls", tol=1e-14)
    if not sol.success or not np.isfinite(sol.x).all():
        raise LinAlgError(f"multiplier fit failed: {sol.message}")
    return np.asarray(sol.x, dtype=np.float64)


def _lagrangian_hessian(
    problem: PolishProblem,
    theta: Vec,
    working: list[int],
    lam: Vec,
    m_lin: int,
    kink: _KinkState | None = None,
) -> Mat:
    """``∇²F − Σ_{i ∈ W} λ_i ∇²g_i`` (only nonlinear rows have curvature).

    With ``kink``, ``F`` is the piece model ``F_W``, and curved candidates add
    ``Σ_{E∖W} w_i σ_i ∇²h_i − Σ_{W∩E} λ_i ∇²h_i``.
    """
    H = np.asarray(problem.hess(theta), dtype=np.float64)
    if problem.nonlinear is not None:
        n_nl = problem.nonlinear(theta)[0].size
        v = np.zeros(n_nl)
        for k, row in enumerate(working):
            if row >= m_lin and (kink is None or row < kink.m_ineq):
                v[row - m_lin] = lam[k]
        if np.any(v):
            H = H - np.asarray(problem.nonlinear.hessian(theta, v), dtype=np.float64)
    if kink is not None and problem.kink is not None and problem.kink.curved:
        # H − Σ v_i ∇²h_i with v = λ on the kink rows of W and −w σ off W.
        v_k = -kink.weights * kink.side
        for k, row in enumerate(working):
            if row >= kink.m_ineq:
                v_k[row - kink.m_ineq] = lam[k]
        if np.any(v_k):
            H = H - np.asarray(problem.kink.hessian(theta, v_k), dtype=np.float64)
    return H


def _newton_step(H: Mat, Z: Mat, rg: Vec) -> Vec:
    """``−Z H_r⁻¹ rg`` with eigenvalue-modified ``H_r = Zᵀ H Z``."""
    Hr = Z.T @ H @ Z
    Hr = 0.5 * (Hr + Hr.T)
    if not np.isfinite(Hr).all():
        raise LinAlgError("nonfinite reduced Hessian")
    w, V = np.linalg.eigh(Hr)
    top = float(np.max(np.abs(w), initial=0.0))
    if top == 0.0:
        w = np.ones_like(w)
    else:
        w = np.maximum(np.abs(w), _EIG_FLOOR * top)
    return np.asarray(-(Z @ (V @ ((V.T @ rg) / w))), dtype=np.float64)


def _validate(problem: PolishProblem, theta0: Vec) -> None:
    n = theta0.shape[0] if theta0.ndim == 1 else -1
    if theta0.ndim != 1 or n != problem.A.shape[1]:
        raise ValueError(
            f"Expected theta0 of shape ({problem.A.shape[1]},) matching the "
            f"columns of A; got shape {theta0.shape}."
        )
    if not np.isfinite(theta0).all():
        raise ValueError("Expected a finite theta0; got non-finite entries.")
    for name, mat, vec in (("A", problem.A, problem.b), ("C", problem.C, problem.d)):
        if mat.ndim != 2 or mat.shape[1] != n or vec.shape != (mat.shape[0],):
            raise ValueError(
                f"Expected {name} of shape (m, {n}) with a right-hand side of "
                f"shape (m,); got {mat.shape} and {vec.shape}."
            )
    if problem.kink is not None:
        w = np.asarray(problem.kink.weights)
        if w.ndim != 1 or not (np.isfinite(w).all() and np.all(w > 0.0)):
            raise ValueError(
                "Expected kink.weights to be a 1-D array of finite positive "
                f"weights; got shape {w.shape} with min {np.min(w, initial=np.nan)}."
            )


def _curved(rows: _Rows, working: list[int], kink: _KinkState | None) -> bool:
    """Whether the Newton step needs multipliers for working-row curvature."""
    if kink is None:
        return any(row >= rows.m_lin for row in working)
    problem_kink = rows.problem.kink
    kink_curved = problem_kink is not None and problem_kink.curved
    return any(
        rows.m_lin <= row < kink.m_ineq or (kink_curved and row >= kink.m_ineq)
        for row in working
    )


def active_set_polish(
    problem: PolishProblem, theta0: Vec, *, max_iter: int = _MAX_ITER
) -> PolishResult:
    """Refine ``theta0`` on its active constraints (see the module Notes).

    Parameters
    ----------
    problem:
        Objective, Hessian and constraint rows, with optional kink rows.
    theta0:
        Starting point, typically auglag's returned θ.
    max_iter:
        Iteration cap.

    Returns
    -------
    PolishResult
        The polished point and its diagnostics. The caller decides whether
        it replaces ``theta0``.

    Raises
    ------
    ValueError
        If ``theta0`` or the constraint blocks are misshaped, ``theta0`` is
        not finite, or the kink weights are not finite and positive.
    numpy.linalg.LinAlgError
        If a Jacobian, Hessian or multiplier fit is not finite or fails.
    mltpy.likelihood.InfeasibleParameterError
        If ``F`` cannot be evaluated at a restored iterate (the line search
        absorbs it only at trial points).
    """
    theta0 = np.asarray(theta0, dtype=np.float64)
    _validate(problem, theta0)
    rows = _Rows(problem, theta0)
    n = theta0.size
    values0, jac0 = rows.ineq(theta0)
    start = [int(i) for i in np.flatnonzero(_distance(values0, jac0) <= _ACTIVE_TOL)]
    kink: _KinkState | None = None
    if problem.kink is not None:
        h0, J0 = rows.kink_rows(theta0)
        near = np.abs(_distance(h0, J0)) <= _ACTIVE_TOL
        start += [rows.m_ineq + int(j) for j in np.flatnonzero(near)]
        kink = _KinkState(
            rows.m_ineq,
            np.asarray(problem.kink.weights, dtype=np.float64),
            np.where(h0 < 0.0, -1.0, 1.0),
        )
    side = None if kink is None else kink.side
    working = list(start)
    released: set[int] = set()
    n_added = 0
    theta, consistent = _restore(rows, theta0.copy(), working)
    if not consistent:
        return _result(
            rows,
            theta0,
            False,
            "inconsistent working set: its rows cannot all be tight",
            0,
            start,
            np.zeros(len(start) + problem.C.shape[0]),
            0,
            0,
            0.0,
        )

    converged = False
    reason = f"iteration limit ({max_iter})"
    it = 0
    for it in range(1, max_iter + 1):
        f, grad = _objective(problem, rows, theta, working, kink)
        _, M, _ = rows.working(theta, working)
        k = len(working)
        box = None if kink is None else kink.box(working)
        _, _, _, Z = _svd(M, n)
        rg = Z.T @ grad
        rg_norm = float(np.max(np.abs(rg), initial=0.0))
        grad_norm = float(np.max(np.abs(grad), initial=0.0))
        step = np.zeros(n)
        if rg_norm > _GRAD_FLOOR * grad_norm:
            curved = _curved(rows, working, kink)
            lam = _multipliers(M, k, grad, box) if curved else np.zeros(M.shape[0])
            H = _lagrangian_hessian(problem, theta, working, lam, rows.m_lin, kink)
            step = _newton_step(H, Z, rg)
        settled = float(np.max(np.abs(step), initial=0.0)) <= _STEP_TOL * (
            1.0 + float(np.max(np.abs(theta)))
        )
        if not settled:
            # Ratio test against the inactive inequality rows, to first order;
            # a kink candidate outside W is the row σ_i h_i ≥ 0.
            values, jac = rows.signed(theta, side)
            rate = jac @ step
            inactive = np.ones(values.size, dtype=bool)
            inactive[working] = False
            crossing = np.flatnonzero(inactive & (rate < 0.0))
            alpha_max, blocking = 1.0, -1
            if crossing.size:
                ratios = np.maximum(values[crossing], 0.0) / -rate[crossing]
                pos = int(np.argmin(ratios))
                if ratios[pos] < 1.0:
                    alpha_max, blocking = float(ratios[pos]), int(crossing[pos])
            if blocking >= 0 and alpha_max == 0.0:
                working.append(blocking)
                n_added += 1
                continue

            slope = float(grad @ step)
            resolution = _RESOLUTION * max(1.0, abs(f))
            alpha = alpha_max
            accepted: Vec | None = None
            for _ in range(_MAX_BACKTRACK):
                trial, ok = _restore(rows, theta + alpha * step, working)
                if ok:
                    try:
                        f_trial, g_trial = _objective(
                            problem, rows, trial, working, kink
                        )
                    except InfeasibleParameterError:
                        f_trial, g_trial = np.inf, grad
                    if np.isfinite(f_trial) and np.isfinite(g_trial).all():
                        if -alpha * slope <= resolution:
                            if float(np.max(np.abs(Z.T @ g_trial))) < rg_norm:
                                accepted = trial
                                break
                        elif f_trial <= f + _ARMIJO * alpha * slope:
                            accepted = trial
                            break
                alpha *= 0.5
            if accepted is not None:
                theta = accepted
                if blocking >= 0 and alpha == alpha_max:
                    working.append(blocking)
                    n_added += 1
                    theta, consistent = _restore(rows, theta, working)
                    if not consistent:
                        reason = "inconsistent working set after adding a row"
                        break
                continue
            if -slope > resolution:
                # A step F can resolve that no backtrack takes: stuck.
                reason = "line search made no progress"
                break
            # The whole predicted decrease is below F's round-off and no
            # backtrack reduces ‖Zᵀ∇F‖∞: the gradient's noise floor.
            settled = True

        # Settled: θ minimises F on the working rows to within the step
        # tolerance or round-off, which certifies the null-space part of the
        # residual. Its row-space part is what the multiplier signs cannot
        # explain; release one row if it is not negligible.
        residual = grad - M.T @ _multipliers(M, k, grad, box)
        residual = residual - Z @ (Z.T @ residual)
        if np.max(np.abs(residual), initial=0.0) <= _RELEASE_TOL * grad_norm:
            converged, reason = True, "KKT conditions hold on the working set"
            break
        # −residual enters every working inequality row (Moreau) and moves
        # a kink row off h = 0 on either side.
        moves = M[:k] @ -residual
        rates = _distance(moves, M[:k])
        if kink is not None:
            for j, row in enumerate(working):
                if row >= kink.m_ineq:
                    rates[j] = abs(rates[j])
        choices = [j for j in range(k) if working[j] not in released]
        if not choices or max(rates[j] for j in choices) <= 0.0:
            reason = "KKT signs fail and no working row can be released"
            break
        j = max(choices, key=lambda c: float(rates[c]))
        row = working.pop(j)
        released.add(row)
        if kink is not None and row >= kink.m_ineq:
            kink.side[row - kink.m_ineq] = 1.0 if moves[j] > 0.0 else -1.0

    _, grad = _objective(problem, rows, theta, working, kink)
    _, M, _ = rows.working(theta, working)
    k = len(working)
    lam = _multipliers(M, k, grad, None if kink is None else kink.box(working))
    residual0, _, _ = rows.working(theta0, working)
    started = set(start)
    keep = np.array(
        [row in started for row in working] + [True] * problem.C.shape[0], dtype=bool
    )
    price = float(np.sum(np.abs(lam[keep]) * np.abs(residual0[keep])))
    return _result(
        rows,
        theta,
        converged,
        reason,
        it,
        working,
        lam,
        n_added,
        len(released),
        price,
    )


def _result(
    rows: _Rows,
    theta: Vec,
    converged: bool,
    reason: str,
    n_iter: int,
    working: list[int],
    lam: Vec,
    n_added: int,
    n_released: int,
    price: float,
) -> PolishResult:
    """Split the working rows and multipliers into inequality and kink rows."""
    k = len(working)
    rows_w = np.asarray(working, dtype=np.intp)
    if rows.problem.kink is None:
        return PolishResult(
            theta=theta,
            converged=converged,
            reason=reason,
            n_iter=n_iter,
            working=rows_w,
            multipliers_ineq=lam[:k],
            multipliers_eq=lam[k:],
            n_added=n_added,
            n_released=n_released,
            price=price,
        )
    is_kink = rows_w >= rows.m_ineq
    return PolishResult(
        theta=theta,
        converged=converged,
        reason=reason,
        n_iter=n_iter,
        working=rows_w[~is_kink],
        multipliers_ineq=lam[:k][~is_kink],
        multipliers_eq=lam[k:],
        n_added=n_added,
        n_released=n_released,
        price=price,
        kink_working=rows_w[is_kink] - rows.m_ineq,
        multipliers_kink=lam[:k][is_kink],
    )
