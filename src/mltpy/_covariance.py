"""Covariance of a fitted θ from its Hessian, rows and fixed coefficients.

The rules of ADR 0014 (singular Hessians: R's ``solve()`` test, the bordered
active-set form in factored evaluation, R ``mlt::vcov.mlt``'s ridge and its
refusal) and ADR 0010 (fixed coefficients: ``V = P (Pᵀ H P)⁻¹ Pᵀ``) in one
function, :func:`covariance`, on plain matrices.  The inputs are the same on
the shift and interaction layouts.

The covariance consumers' arithmetic lives here too (#323), also on plain
matrices: the HC0 sandwich ``B M B`` (:func:`sandwich`), the Wald
chi-square of ``Rθ = r`` (:func:`restrictions`, :func:`wald`), the standard
errors ``sqrt(diag(V))`` (:func:`standard_errors`) and the
delta-method variance ``diag(J V Jᵀ)`` of a band (:func:`delta_method_variance`).

The module never warns, and it reports R's ridge and R's refusal in its
result rather than raising: their messages and warnings belong to the
model's ``_vcov``, the single path every covariance consumer takes and the
only caller of :func:`covariance`.  It raises only where the text does not
depend on the fit: ``RuntimeError`` for a singular Hessian under
``regularize=None``, for R's ridge refused at both steps and for a singular
``R V Rᵀ``, and ``ValueError`` for invalid input.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import lapack, qr, solve_triangular
from scipy.stats import chi2

__all__ = [
    "ACTIVE_MULTIPLIER_TOL",
    "MACHINE_EPS",
    "Covariance",
    "binding_rows",
    "bordered_covariance",
    "covariance",
    "delta_method_variance",
    "restrictions",
    "sandwich",
    "solve_rcond",
    "standard_errors",
    "wald",
]

# R's solve() refuses a matrix whose reciprocal condition number is below
# ``tol = .Machine$double.eps``.
MACHINE_EPS: float = float(np.finfo(np.float64).eps)
# A row binds when its KKT multiplier per unit weight exceeds this.
ACTIVE_MULTIPLIER_TOL: float = 1e-8
# R mlt::vcov.mlt inverts H + (step − 1)·lam·I for step = 1, 2, 3.
_RIDGE_LAMBDA: float = 1e-6
_RIDGE_STEPS: int = 3

CovarianceForm = Literal["inverse", "active_set", "ridge", "fixed"]


@dataclass(frozen=True)
class Covariance:
    """The covariance of θ̂ and how it was obtained.

    Attributes
    ----------
    matrix:
        ``(n, n)``, the Hessian's shape, with exactly zero rows and columns
        for fixed coefficients (ADR 0010).
    form:
        ``"inverse"`` (``H⁻¹`` of the free block), ``"active_set"`` (the
        bordered form on the binding rows), ``"ridge"`` (R's
        ``inv(H + λ·I)``), or ``"fixed"`` when every coefficient is fixed
        and the matrix is zero.  With some coefficients fixed it is the form
        of the free block.
    ridge_message:
        R's warning "Hessian is not invertible, an approximation is used",
        with the reciprocal condition number and ``λ``, where
        ``form == "ridge"``; else ``None``.
    refused:
        Whether any diagonal entry of ``matrix`` is strictly negative, where
        R ``mlt::vcov.mlt`` stops with "Hessian is not invertible" (ADR 0014,
        Decision 8).  No tolerance; the zero rows of fixed coefficients pass.
    """

    matrix: NDArray[np.float64]
    form: CovarianceForm
    ridge_message: str | None
    refused: bool


def solve_rcond(A: NDArray[np.float64]) -> float:
    """Reciprocal condition number that R's ``solve()`` tests.

    R's ``La_solve`` factors ``A`` with LAPACK ``dgesv`` and estimates the
    1-norm reciprocal condition number with ``dgecon`` from the LU factors
    and ``‖A‖₁``; it refuses ``A`` ("computationally singular") when that
    is below ``.Machine$double.eps``.  This applies the same LAPACK
    routines (``dgetrf``, ``dgecon``).

    Parameters
    ----------
    A:
        Square matrix.

    Returns
    -------
    float
        The estimate in ``[0, 1]``; ``0.0`` for an exactly singular or
        nonfinite matrix, and ``1.0`` for an empty one.
    """
    A = np.asarray(A, dtype=np.float64)
    if A.size == 0:
        return 1.0
    if not np.all(np.isfinite(A)):
        return 0.0
    lu, _piv, info = lapack.dgetrf(A)
    if info > 0:  # an exactly zero pivot: R's "exactly singular"
        return 0.0
    rcond, _info = lapack.dgecon(lu, float(np.linalg.norm(A, 1)), norm="1")
    return float(rcond)


def binding_rows(
    A_ineq: NDArray[np.float64],
    mu_ineq: NDArray[np.float64],
    total_weight: float,
) -> NDArray[np.float64]:
    """The binding rows of ``A_ineq``: the rule the active-set form uses.

    A row binds when its multiplier per unit weight exceeds
    :data:`ACTIVE_MULTIPLIER_TOL`, ``mu_ineq / W > 1e-8``.  A binding row
    with no non-zero entry (one that touches only fixed coefficients, once
    ``A_ineq`` is restricted to the free columns) constrains nothing and is
    dropped (ADR 0010).

    Parameters
    ----------
    A_ineq:
        ``(m, n)`` inequality rows, or their free columns.
    mu_ineq:
        ``(m,)`` KKT multipliers of the rows, on the unnormalised objective.
    total_weight:
        Total training weight ``W`` (the number of rows without weights).

    Returns
    -------
    NDArray[np.float64]
        ``(k, n)``, the binding rows in their order; ``k`` may be 0.

    Raises
    ------
    ValueError
        If ``A_ineq`` is not two-dimensional, ``mu_ineq`` has not one entry
        per row, or ``total_weight`` is not positive.
    """
    A = _validated_rows(A_ineq)
    mu = _validated_multipliers(mu_ineq, A.shape[0])
    W = _validated_total_weight(total_weight)
    binding = A[mu / W > ACTIVE_MULTIPLIER_TOL]
    return binding[np.any(binding != 0.0, axis=1)]


def bordered_covariance(
    H: NDArray[np.float64], A_active: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Top-left ``n × n`` block of the inverse of the bordered KKT matrix.

    With ``K = [[H, A_aᵀ], [A_a, 0]]`` (``H`` of size ``n``, ``m`` active rows
    ``A_a``), returns the block ``V`` of ``K⁻¹``, or ``None`` when R's
    ``solve()`` test refuses ``K`` (ADR 0014, Decision 1).  The block is
    evaluated in factored form (ADR 0014, Decisions 9 and 10).

    Parameters
    ----------
    H:
        Symmetric ``(n, n)`` Hessian, or its free block (ADR 0010).
    A_active:
        ``(m, n)`` active constraint rows, each with a non-zero entry.

    Returns
    -------
    NDArray[np.float64] or None
        ``V`` of shape ``(n, n)``, or ``None`` when ``K`` is singular.

    Notes
    -----
    The test runs on the congruent ``D·K·D = [[H/s, A_aᵀ], [A_a, 0]]`` with
    ``D = diag(s^(-1/2)·I_n, s^(1/2)·I_m)`` and ``s = ‖H‖₁``: it is singular
    exactly when ``K`` is, and the weight scale of ``H`` cancels (#201).

    Where ``K`` passes, ``A_a`` has full row rank and ``ZᵀHZ`` is
    non-singular, ``Z`` an orthonormal basis of the null space of ``A_a``.
    With ``U`` the off-diagonal block of ``K⁻¹``, ``A_a V = 0`` gives
    ``V = Z S Zᵀ`` for a symmetric ``S``, and ``Zᵀ(H V + A_aᵀ Uᵀ)Z = ZᵀZ``
    gives ``ZᵀHZ · S = I``, so

    .. math::
        V = Z\\,(Z^\\top H Z)^{-1} Z^\\top .

    ``Z`` is the last ``n − m`` columns of the full QR factorization of
    ``A_aᵀ``; no rank tolerance is needed because ``K`` has passed.  If
    ``ZᵀHZ = C Cᵀ`` is positive definite (its Cholesky factorization
    succeeds), ``V = F Fᵀ`` with ``F = Z C⁻ᵀ`` from a triangular solve.  Every
    diagonal entry is then a sum of squares, so a variance that is exactly
    zero (a coordinate the active rows determine, such as θ₀ under the
    exponential support row) cannot round negative.  If ``ZᵀHZ`` is not
    positive definite, ``V`` is ``inv(K)[:n, :n]``: a negative diagonal entry
    there is negative curvature along the active set, not rounding.
    """
    n = H.shape[0]
    m = A_active.shape[0]
    K = np.zeros((n + m, n + m), dtype=np.float64)
    K[:n, :n] = H
    K[:n, n:] = A_active.T
    K[n:, :n] = A_active
    s = float(np.linalg.norm(H, 1))
    K_test = K.copy()
    if s > 0.0:
        K_test[:n, :n] = H / s
    if solve_rcond(K_test) < MACHINE_EPS:
        return None
    Q, _R = qr(A_active.T, mode="full")
    Z = Q[:, m:]
    try:
        C = np.linalg.cholesky(Z.T @ H @ Z)
    except np.linalg.LinAlgError:
        # ADR 0014, Decision 10: an indefinite reduced Hessian keeps inv(K).
        V: NDArray[np.float64] = np.linalg.inv(K)[:n, :n]
        return V
    F = solve_triangular(C, Z.T, lower=True).T
    return cast(NDArray[np.float64], F @ F.T)


def covariance(
    H: NDArray[np.float64],
    *,
    A_ineq: NDArray[np.float64] | None,
    mu_ineq: NDArray[np.float64] | None,
    fixed: NDArray[np.intp] | Sequence[int] | None,
    total_weight: float,
    regularize: str | None,
) -> Covariance:
    """Covariance of θ̂ under ADR 0014's rules and ADR 0010's fixed coefficients.

    Parameters
    ----------
    H:
        ``(n, n)`` Hessian of the negative log-likelihood at θ̂.
    A_ineq:
        ``(m, n)`` inequality rows of the fit, or ``None``.
    mu_ineq:
        ``(m,)`` KKT multipliers of ``A_ineq``, or ``None``.  Either of
        ``A_ineq`` and ``mu_ineq`` missing (SciPy fits) means that no row
        binds.
    fixed:
        Indices of the fixed coefficients, unique and in ``[0, n)``; ``None``
        or empty for none.
    total_weight:
        Total training weight ``W``, the scale of the binding-row threshold
        (:func:`binding_rows`); it must be positive where ``mu_ineq`` is
        given.
    regularize:
        ``"active"``, ``"auglag"`` or ``None``, as in
        :meth:`~mltpy.ConditionalTransformationModel.vcov`.

    Returns
    -------
    Covariance
        The matrix, its form, R's ridge warning text where it applies, and
        whether R's rule refuses the matrix.

    Raises
    ------
    ValueError
        If ``regularize`` is not one of the three modes, ``H`` is not square,
        ``A_ineq`` has not ``n`` columns, ``mu_ineq`` has not one entry per
        row of ``A_ineq``, ``fixed`` is not unique integers in ``[0, n)``, or
        ``total_weight`` is not positive while ``mu_ineq`` is given.
    RuntimeError
        If the free block of ``H`` is singular under ``regularize=None``, or
        R's ridge is singular at both steps ("Hessian is not invertible").

    Notes
    -----
    A matrix is *singular* when R's ``solve()`` refuses it
    (:func:`solve_rcond` below :data:`MACHINE_EPS`).  Per mode, on the free
    block ``H_ff`` and the binding rows restricted to the free columns:

    * ``"active"``: ``H_ff⁻¹``; if singular, the active-set form
      (:func:`bordered_covariance`); if no row binds or that is singular
      too, R's ridge ``(H_ff + λI)⁻¹``, ``λ = 1e-6``, else ``2e-6``.
    * ``"auglag"``: the active-set form where a row binds and it is not
      singular; else ``H_ff⁻¹``, else R's ridge.
    * ``None``: ``H_ff⁻¹``; a singular ``H_ff`` raises.

    The result is embedded as ``V = P V_ff Pᵀ``, ``P`` the identity's columns
    at the free coordinates: substituting the pins ``e_jᵀθ = c_j`` into the
    bordered system leaves the same system on the free block (ADR 0010).
    """
    if regularize not in ("active", "auglag", None):
        raise ValueError(
            f"regularize must be 'active', 'auglag', or None, got {regularize!r}"
        )
    H = np.asarray(H, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(
            f"H must be a square two-dimensional matrix, got shape {H.shape}."
        )
    n = H.shape[0]
    A = None if A_ineq is None else _validated_rows(A_ineq)
    if A is not None and A.shape[1] != n:
        raise ValueError(
            f"A_ineq must have {n} columns, one per coefficient of H, got "
            f"shape {A.shape}."
        )
    mu = None
    if mu_ineq is not None:
        if A is not None:
            mu = _validated_multipliers(mu_ineq, A.shape[0])
        _validated_total_weight(total_weight)
    fixed_idx = _validated_fixed(fixed, n)

    if fixed_idx.size == 0:
        V, form, ridge_message = _free_covariance(H, A, mu, total_weight, regularize)
    else:
        free = np.setdiff1d(np.arange(n), fixed_idx)
        V = np.zeros((n, n), dtype=np.float64)
        form, ridge_message = "fixed", None
        if free.size:
            A_free = None if A is None else A[:, free]
            V[np.ix_(free, free)], form, ridge_message = _free_covariance(
                H[np.ix_(free, free)], A_free, mu, total_weight, regularize
            )
    return Covariance(
        matrix=V,
        form=form,
        ridge_message=ridge_message,
        refused=bool(np.any(np.diag(V) < 0.0)),
    )


def sandwich(
    bread: NDArray[np.float64], scores: NDArray[np.float64]
) -> NDArray[np.float64]:
    """HC0 sandwich covariance ``B M B`` with ``M = Sᵀ S``.

    Parameters
    ----------
    bread:
        ``(n, n)`` bread ``B``, the covariance :func:`covariance` returns.
    scores:
        ``(n_obs, n)`` per-observation scores ``S``, row ``i`` the gradient
        of observation ``i``'s log-likelihood at θ̂ (``estfun``).

    Returns
    -------
    NDArray[np.float64]
        ``(n, n)``, ``B (Σᵢ sᵢ sᵢᵀ) B``; zero without observations.

    Raises
    ------
    ValueError
        If ``bread`` is not square or ``scores`` has not ``n`` columns.

    Notes
    -----
    R ``sandwich::sandwich`` on an ``mlt`` fit is
    ``bread · meat · bread / n`` with ``bread = n·vcov()`` and
    ``meat = SᵀS / n``, which is this with ``B = vcov()``.  A bread that R's
    rule refuses never gets here: the model refuses it first (ADR 0014,
    Decision 8).
    """
    B = _square(bread, "bread")
    S = np.asarray(scores, dtype=np.float64)
    if S.ndim != 2 or S.shape[1] != B.shape[0]:
        raise ValueError(
            f"scores must have shape (n_obs, {B.shape[0]}), one column per "
            f"coefficient of bread, got shape {S.shape}."
        )
    meat = S.T @ S
    return B @ meat @ B


def standard_errors(V: NDArray[np.float64]) -> NDArray[np.float64]:
    """Standard errors ``sqrt(diag(V))`` of a covariance R's rule has passed.

    Parameters
    ----------
    V:
        ``(n, n)`` covariance of θ̂.  Where the model calls this, ``V`` has
        passed R's rule (ADR 0014, Decision 8), so its diagonal is not
        negative and the root is real; a negative entry gives ``nan``.

    Returns
    -------
    NDArray[np.float64]
        ``(n,)``; ``0.0`` on the zero rows of fixed coefficients (ADR 0010).

    Raises
    ------
    ValueError
        If ``V`` is not square.
    """
    return cast(NDArray[np.float64], np.sqrt(np.diag(_square(V, "V"))))


def delta_method_variance(
    J: NDArray[np.float64], V: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Delta-method variances ``Var(ηᵢ) = Jᵢ V Jᵢᵀ`` of ``m`` functions of θ̂.

    Parameters
    ----------
    J:
        ``(m, n)`` Jacobian, row ``i`` the gradient ``∂ηᵢ/∂θ`` at θ̂.
    V:
        ``(n, n)`` covariance of θ̂.

    Returns
    -------
    NDArray[np.float64]
        ``(m,)``, the diagonal of ``J V Jᵀ``, not clipped: ``V`` has passed
        R's rule (ADR 0014, Decision 8) where the model calls this.

    Raises
    ------
    ValueError
        If ``V`` is not square or ``J`` has not ``n`` columns.
    """
    V_ = _square(V, "V")
    J_ = np.asarray(J, dtype=np.float64)
    if J_.ndim != 2 or J_.shape[1] != V_.shape[0]:
        raise ValueError(
            f"J must have shape (m, {V_.shape[0]}), one column per coefficient "
            f"of V, got shape {J_.shape}."
        )
    return cast(NDArray[np.float64], np.einsum("ij,jk,ik->i", J_, V_, J_))


def restrictions(
    R: NDArray[np.float64] | Sequence[float],
    r: NDArray[np.float64] | Sequence[float] | None,
    n: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The linear restrictions ``Rθ = r`` of a Wald test, validated.

    Parameters
    ----------
    R:
        ``(k, n)`` contrast matrix, or one restriction as a vector.
    r:
        ``(k,)`` null values (any shape with ``k`` entries), or ``None`` for
        zero.
    n:
        The number of coefficients.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        ``R`` as a two-dimensional float array and ``r`` as a vector.

    Raises
    ------
    ValueError
        If ``R`` has not ``n`` columns or ``r`` has not ``k`` entries.
    """
    R_ = np.atleast_2d(np.asarray(R, dtype=np.float64))
    k, p = R_.shape
    if p != n:
        raise ValueError(f"R has {p} columns but model has {n} parameters.")
    if r is None:
        return R_, np.zeros(k, dtype=np.float64)
    r_ = np.asarray(r, dtype=np.float64).ravel()
    if r_.size != k:
        raise ValueError(f"r has {r_.size} elements but R has {k} rows.")
    return R_, r_


def wald(
    theta: NDArray[np.float64],
    V: NDArray[np.float64],
    R: NDArray[np.float64] | Sequence[float],
    r: NDArray[np.float64] | Sequence[float] | None,
) -> tuple[float, float]:
    """Wald chi-square statistic of ``Rθ = r`` and its p-value.

    Parameters
    ----------
    theta:
        ``(n,)`` estimate θ̂.
    V:
        ``(n, n)`` covariance of θ̂: :func:`covariance`'s matrix or the
        :func:`sandwich`.
    R, r:
        The restrictions, as :func:`restrictions` takes them.

    Returns
    -------
    tuple[float, float]
        The statistic ``W`` and ``P(χ²_k > W)``, ``k`` the number of rows of
        ``R``.

    Raises
    ------
    ValueError
        If ``V`` is not ``(n, n)``, or as :func:`restrictions`.
    RuntimeError
        If ``R V Rᵀ`` is singular (``np.linalg.inv`` refuses it).

    Notes
    -----
    .. math::
        W = (R\\hat\\theta - r)^\\top \\bigl[R V R^\\top\\bigr]^{-1}
            (R\\hat\\theta - r) \\sim \\chi^2_k,

    as ``summary(multcomp::glht(fit, linfct = R, rhs = r), test =
    Chisqtest())`` computes it from ``vcov()``.
    """
    theta_ = np.asarray(theta, dtype=np.float64).ravel()
    n = theta_.size
    V_ = np.asarray(V, dtype=np.float64)
    if V_.shape != (n, n):
        raise ValueError(
            f"V must have shape ({n}, {n}), one row and column per coefficient "
            f"of theta, got shape {V_.shape}."
        )
    R_, r_ = restrictions(R, r, n)
    k = R_.shape[0]
    diff = R_ @ theta_ - r_
    RVR = R_ @ V_ @ R_.T
    try:
        RVR_inv = np.linalg.inv(RVR)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            "wald_test(): R V R^T is singular — the restrictions may be "
            "collinear or the model is not identified."
        ) from exc
    statistic = float(diff @ RVR_inv @ diff)
    return statistic, float(chi2.sf(statistic, df=k))


def _square(A: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    out = np.asarray(A, dtype=np.float64)
    if out.ndim != 2 or out.shape[0] != out.shape[1]:
        raise ValueError(
            f"{name} must be a square two-dimensional matrix, got shape {out.shape}."
        )
    return out


def _free_covariance(
    H: NDArray[np.float64],
    A_ineq: NDArray[np.float64] | None,
    mu_ineq: NDArray[np.float64] | None,
    total_weight: float,
    regularize: str | None,
) -> tuple[NDArray[np.float64], CovarianceForm, str | None]:
    """One mode on ``H`` (or its free block) and its rows (or free columns)."""
    A_binding = (
        None
        if A_ineq is None or mu_ineq is None
        else binding_rows(A_ineq, mu_ineq, total_weight)
    )
    # 'auglag': border unconditionally where a row binds.  The other two
    # modes go through the bare inverse first.
    if regularize == "auglag":
        V_active = _active_set(H, A_binding)
        if V_active is not None:
            return V_active, "active_set", None
        # No binding row, no multipliers, or a singular bordered matrix:
        # R mlt::vcov.mlt (ADR 0014).
        if solve_rcond(H) >= MACHINE_EPS:
            return cast(NDArray[np.float64], np.linalg.inv(H)), "inverse", None
        return _ridge(H)

    # ADR 0014: "singular" is R's solve() test, not an exactly zero pivot;
    # np.linalg.inv returns a meaningless inverse for, e.g., the Laplace
    # exact-data Hessian (reciprocal condition number ~1e-17).
    rcond = solve_rcond(H)
    if rcond >= MACHINE_EPS:
        return cast(NDArray[np.float64], np.linalg.inv(H)), "inverse", None
    if regularize is None:
        raise RuntimeError(
            "vcov() could not be computed: the Hessian matrix is singular "
            f"(reciprocal condition number {rcond:.3g} below machine "
            f"epsilon {MACHINE_EPS:.3g}, the test of R's solve()).  "
            "Possible causes: active monotonicity constraint at the MLE, "
            "basis order too high relative to sample size, collinear "
            "covariates, or a base distribution without curvature on exact "
            "data (Laplace).  Pass regularize='active' (active-set, then "
            "R's ridge fallback) or 'auglag' (unconditional augmentation) "
            "to recover a finite vcov."
        )
    # regularize='active': the active-set form, else R's ridge.
    V_active = _active_set(H, A_binding)
    if V_active is not None:
        return V_active, "active_set", None
    return _ridge(H)


def _active_set(
    H: NDArray[np.float64], A_binding: NDArray[np.float64] | None
) -> NDArray[np.float64] | None:
    """The active-set form, or ``None`` where no row binds or R's ``solve()``
    test refuses the bordered matrix (a singular direction of ``H`` that the
    binding rows do not remove, as on Laplace exact data)."""
    if A_binding is None or A_binding.shape[0] == 0:
        return None
    return bordered_covariance(H, A_binding)


def _ridge(
    H: NDArray[np.float64],
) -> tuple[NDArray[np.float64], CovarianceForm, str]:
    """Steps 2 and 3 of R ``mlt::vcov.mlt`` for a Hessian ``solve()`` refuses.

    R inverts ``H + (step − 1)·1e-6·I`` for ``step = 2, 3`` and warns
    "Hessian is not invertible, an approximation is used"; when both are
    refused it stops with "Hessian is not invertible".  Returns the inverse
    of the first ridged matrix ``solve()`` accepts and R's warning for it.
    """
    n = H.shape[0]
    rcond = solve_rcond(H)
    for step in range(2, _RIDGE_STEPS + 1):
        lam = (step - 1) * _RIDGE_LAMBDA
        H_ridge = H + lam * np.eye(n)
        if solve_rcond(H_ridge) >= MACHINE_EPS:
            message = (
                "Hessian is not invertible, an approximation is used: its "
                f"reciprocal condition number {rcond:.3g} is below machine "
                f"epsilon {MACHINE_EPS:.3g}, so vcov() returns "
                f"inv(H + {lam:g}·I) as R mlt::vcov.mlt does. Variances "
                "along the singular direction are set by this ridge, not by "
                "the data."
            )
            V = cast(NDArray[np.float64], np.linalg.inv(H_ridge))
            return V, "ridge", message
    raise RuntimeError(
        "Hessian is not invertible: R's solve() test refuses H (reciprocal "
        f"condition number {rcond:.3g}) and H + λ·I for "
        f"λ = {_RIDGE_LAMBDA:g} and {2 * _RIDGE_LAMBDA:g}, the "
        "fallback of R mlt::vcov.mlt. Expected a Hessian that is invertible "
        "after a small ridge."
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validated_rows(A_ineq: NDArray[np.float64]) -> NDArray[np.float64]:
    A = np.asarray(A_ineq, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(
            f"A_ineq must be a two-dimensional matrix, got shape {A.shape}."
        )
    return A


def _validated_multipliers(mu_ineq: NDArray[np.float64], m: int) -> NDArray[np.float64]:
    mu = np.asarray(mu_ineq, dtype=np.float64)
    if mu.shape != (m,):
        raise ValueError(
            f"mu_ineq must have one entry per row of A_ineq, shape ({m},), got "
            f"shape {mu.shape}."
        )
    return mu


def _validated_total_weight(total_weight: float) -> float:
    W = float(total_weight)
    if not W > 0.0:
        raise ValueError(
            "total_weight must be positive where mu_ineq is given (the total "
            f"training weight W), got {total_weight!r}."
        )
    return W


def _validated_fixed(
    fixed: NDArray[np.intp] | Sequence[int] | None, n: int
) -> NDArray[np.intp]:
    if fixed is None:
        return np.zeros(0, dtype=np.intp)
    idx = np.asarray(fixed)
    if idx.ndim != 1:
        raise ValueError(
            f"fixed must be a one-dimensional sequence of indices, got shape "
            f"{idx.shape}."
        )
    if idx.size == 0:
        return np.zeros(0, dtype=np.intp)
    if idx.dtype.kind not in "iu":
        raise ValueError(f"fixed must hold integer indices, got dtype {idx.dtype}.")
    if np.unique(idx).size != idx.size:
        raise ValueError(f"fixed must hold unique indices, got {idx.tolist()}.")
    if np.any(idx < 0) or np.any(idx >= n):
        raise ValueError(
            f"fixed must hold indices in [0, {n}), one per coefficient of H, "
            f"got {idx.tolist()}."
        )
    return idx.astype(np.intp)
