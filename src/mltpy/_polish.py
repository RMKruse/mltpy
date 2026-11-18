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
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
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
    """

    fun: Callable[[Vec], tuple[float, Vec]]
    hess: Callable[[Vec], Mat]
    A: Mat
    b: Vec
    C: Mat
    d: Vec
    nonlinear: NonlinearRows | None = None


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


class _Rows:
    """Inequality rows (linear, then nonlinear) and equality rows at θ."""

    def __init__(self, problem: PolishProblem) -> None:
        self.problem = problem
        self.m_lin = int(problem.A.shape[0])

    def ineq(self, theta: Vec) -> tuple[Vec, Mat]:
        values = self.problem.A @ theta - self.problem.b
        jac = self.problem.A
        if self.problem.nonlinear is not None:
            g, jg = self.problem.nonlinear(theta)
            values = np.concatenate([values, np.asarray(g, dtype=np.float64)])
            jac = np.vstack([jac, np.atleast_2d(np.asarray(jg, dtype=np.float64))])
        return np.asarray(values, dtype=np.float64), np.asarray(jac, dtype=np.float64)

    def working(self, theta: Vec, rows: list[int]) -> tuple[Vec, Mat, Vec]:
        """Residuals, Jacobian and magnitudes of ``[ineq rows | equalities]``."""
        values, jac = self.ineq(theta)
        idx = np.asarray(rows, dtype=np.intp)
        r = np.concatenate([values[idx], self.problem.C @ theta - self.problem.d])
        M = np.vstack([jac[idx], self.problem.C])
        magnitude = 1.0 + np.abs(M) @ np.abs(theta) + np.abs(r)
        r = np.asarray(r, dtype=np.float64)
        return r, np.asarray(M, dtype=np.float64), magnitude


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


def _multipliers(M: Mat, n_ineq: int, grad: Vec) -> Vec:
    """Least-squares ``λ`` for ``∇F ≈ Mᵀλ`` with ``λ ≥ 0`` on inequality rows."""
    m = M.shape[0]
    if m == 0:
        return np.zeros(0)
    lower = np.concatenate([np.zeros(n_ineq), np.full(m - n_ineq, -np.inf)])
    sol = lsq_linear(M.T, grad, bounds=(lower, np.inf), method="bvls", tol=1e-14)
    if not sol.success or not np.isfinite(sol.x).all():
        raise LinAlgError(f"multiplier fit failed: {sol.message}")
    return np.asarray(sol.x, dtype=np.float64)


def _lagrangian_hessian(
    problem: PolishProblem, theta: Vec, working: list[int], lam: Vec, m_lin: int
) -> Mat:
    """``∇²F − Σ_{i ∈ W} λ_i ∇²g_i`` (only nonlinear rows have curvature)."""
    H = np.asarray(problem.hess(theta), dtype=np.float64)
    if problem.nonlinear is None:
        return H
    n_nl = problem.nonlinear(theta)[0].size
    v = np.zeros(n_nl)
    for k, row in enumerate(working):
        if row >= m_lin:
            v[row - m_lin] = lam[k]
    if np.any(v):
        H = H - np.asarray(problem.nonlinear.hessian(theta, v), dtype=np.float64)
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


def active_set_polish(
    problem: PolishProblem, theta0: Vec, *, max_iter: int = _MAX_ITER
) -> PolishResult:
    """Refine ``theta0`` on its active constraints (see the module Notes).

    Parameters
    ----------
    problem:
        Objective, Hessian and constraint rows.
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
        If ``theta0`` or the constraint blocks are misshaped, or ``theta0`` is
        not finite.
    numpy.linalg.LinAlgError
        If a Jacobian, Hessian or multiplier fit is not finite or fails.
    mltpy.likelihood.InfeasibleParameterError
        If ``F`` cannot be evaluated at a restored iterate (the line search
        absorbs it only at trial points).
    """
    theta0 = np.asarray(theta0, dtype=np.float64)
    _validate(problem, theta0)
    rows = _Rows(problem)
    n = theta0.size
    values0, jac0 = rows.ineq(theta0)
    start = [int(i) for i in np.flatnonzero(_distance(values0, jac0) <= _ACTIVE_TOL)]
    working = list(start)
    released: set[int] = set()
    n_added = 0
    theta, consistent = _restore(rows, theta0.copy(), working)
    if not consistent:
        return PolishResult(
            theta=theta0,
            converged=False,
            reason="inconsistent working set: its rows cannot all be tight",
            n_iter=0,
            working=np.asarray(start, dtype=np.intp),
            multipliers_ineq=np.zeros(len(start)),
            multipliers_eq=np.zeros(problem.C.shape[0]),
            n_added=0,
            n_released=0,
            price=0.0,
        )

    converged = False
    reason = f"iteration limit ({max_iter})"
    it = 0
    for it in range(1, max_iter + 1):
        f, grad = problem.fun(theta)
        _, M, _ = rows.working(theta, working)
        k = len(working)
        _, _, _, Z = _svd(M, n)
        rg = Z.T @ grad
        rg_norm = float(np.max(np.abs(rg), initial=0.0))
        grad_norm = float(np.max(np.abs(grad), initial=0.0))
        step = np.zeros(n)
        if rg_norm > _GRAD_FLOOR * grad_norm:
            curved = any(row >= rows.m_lin for row in working)
            lam = _multipliers(M, k, grad) if curved else np.zeros(M.shape[0])
            H = _lagrangian_hessian(problem, theta, working, lam, rows.m_lin)
            step = _newton_step(H, Z, rg)
        settled = float(np.max(np.abs(step), initial=0.0)) <= _STEP_TOL * (
            1.0 + float(np.max(np.abs(theta)))
        )
        if not settled:
            # Ratio test against the inactive inequality rows, to first order.
            values, jac = rows.ineq(theta)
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
                        f_trial, g_trial = problem.fun(trial)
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
        residual = grad - M.T @ _multipliers(M, k, grad)
        residual = residual - Z @ (Z.T @ residual)
        if np.max(np.abs(residual), initial=0.0) <= _RELEASE_TOL * grad_norm:
            converged, reason = True, "KKT conditions hold on the working set"
            break
        # −residual enters every working inequality row (Moreau).
        rates = _distance(M[:k] @ -residual, M[:k])
        choices = [j for j in range(k) if working[j] not in released]
        if not choices or max(rates[j] for j in choices) <= 0.0:
            reason = "KKT signs fail and no working row can be released"
            break
        j = max(choices, key=lambda c: float(rates[c]))
        released.add(working.pop(j))

    _, grad = problem.fun(theta)
    _, M, _ = rows.working(theta, working)
    k = len(working)
    lam = _multipliers(M, k, grad)
    residual0, _, _ = rows.working(theta0, working)
    started = set(start)
    keep = np.array(
        [row in started for row in working] + [True] * problem.C.shape[0], dtype=bool
    )
    price = float(np.sum(np.abs(lam[keep]) * np.abs(residual0[keep])))
    return PolishResult(
        theta=theta,
        converged=converged,
        reason=reason,
        n_iter=it,
        working=np.asarray(working, dtype=np.intp),
        multipliers_ineq=lam[:k],
        multipliers_eq=lam[k:],
        n_added=n_added,
        n_released=len(released),
        price=price,
    )
