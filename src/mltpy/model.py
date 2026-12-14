"""Public API for conditional transformation models.

Users import exclusively from this module::

    import mltpy
    model = mltpy.MLT(order=6, support=(0, 100))
    model.fit(y)
    cdf = model.predict(y_new, what="distribution")

Classes
-------
ConditionalTransformationModel
    Base class for all transformation models.
MLT
    Most Likely Transformation — convenience subclass with sensible defaults.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import lapack, qr, solve_triangular
from scipy.optimize import brentq
from scipy.special import log_ndtr
from scipy.stats import chi2, norm

from mltpy._kink import positive_exact_rows
from mltpy._rows import _feasible_ranges, _range_rows, _RangeRows
from mltpy._spline import approx_sorted, hyman_spline, regularize_values
from mltpy._transformation import (
    ArgNames,
    FittedTransformation,
    ShiftTransformation,
    fitted_transformation,
)
from mltpy.basis import (
    BernsteinBasis,
    InteractionBasis,
    LogBernsteinBasis,
    _bernstein_design_holder,
)
from mltpy.constraints import ConstantRowError
from mltpy.likelihood import (
    _EXPON_SUPPORT_TOL,
    BaseDistribution,
    DistOps,
    InfeasibleParameterError,
    _get_dist,
    _log_tail_weight,
    _neg_score,
    _tail_curvature,
    _tail_weight,
    _validate_nonempty,
    _validate_offset,
    _validate_weights_offset,
    log_likelihood,
)
from mltpy.likelihood import (
    hessian as _hessian,
)
from mltpy.likelihood import (
    intercept_score as _intercept_score,
)
from mltpy.likelihood import (
    score_matrix as _score_matrix,
)
from mltpy.optimizer import (
    _DISTINCT_OBJECTIVE_TOL,
    OptimizationResult,
    OptimizerConfig,
    _optimize,
    optimize,
)
from mltpy.variables import CensoredData, CensoringType

# ---------------------------------------------------------------------------
# Singular Hessians (ADR 0014): R's solve() test and vcov.mlt's ridge
# ---------------------------------------------------------------------------

# R's solve() refuses a matrix whose reciprocal condition number is below
# ``tol = .Machine$double.eps``.
_MACHINE_EPS: float = float(np.finfo(np.float64).eps)
# R mlt::vcov.mlt inverts H + (step − 1)·lam·I for step = 1, 2, 3.
_VCOV_RIDGE_LAMBDA: float = 1e-6
_VCOV_RIDGE_STEPS: int = 3


def _solve_rcond(A: NDArray[np.float64]) -> float:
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


def _vcov_mlt_ridge(H: NDArray[np.float64]) -> tuple[NDArray[np.float64], str]:
    """Steps 2 and 3 of R ``mlt::vcov.mlt`` for a Hessian ``solve()`` refuses.

    R inverts ``H + (step − 1)·1e-6·I`` for ``step = 2, 3`` and warns
    "Hessian is not invertible, an approximation is used"; when both are
    refused it stops with "Hessian is not invertible".

    Returns
    -------
    tuple[NDArray[np.float64], str]
        The inverse of the first ridged matrix ``solve()`` accepts, and R's
        warning for it, which :meth:`ConditionalTransformationModel._vcov`
        emits.

    Raises
    ------
    RuntimeError
        If ``solve()`` would refuse both ridged matrices.
    """
    n = H.shape[0]
    rcond = _solve_rcond(H)
    for step in range(2, _VCOV_RIDGE_STEPS + 1):
        lam = (step - 1) * _VCOV_RIDGE_LAMBDA
        H_ridge = H + lam * np.eye(n)
        if _solve_rcond(H_ridge) >= _MACHINE_EPS:
            message = (
                "Hessian is not invertible, an approximation is used: its "
                f"reciprocal condition number {rcond:.3g} is below machine "
                f"epsilon {_MACHINE_EPS:.3g}, so vcov() returns "
                f"inv(H + {lam:g}·I) as R mlt::vcov.mlt does. Variances "
                "along the singular direction are set by this ridge, not by "
                "the data."
            )
            return cast(NDArray[np.float64], np.linalg.inv(H_ridge)), message
    raise RuntimeError(
        "Hessian is not invertible: R's solve() test refuses H (reciprocal "
        f"condition number {rcond:.3g}) and H + λ·I for "
        f"λ = {_VCOV_RIDGE_LAMBDA:g} and {2 * _VCOV_RIDGE_LAMBDA:g}, the "
        "fallback of R mlt::vcov.mlt. Expected a Hessian that is invertible "
        "after a small ridge."
    )


def _bordered_vcov(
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
    if _solve_rcond(K_test) < _MACHINE_EPS:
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


# ---------------------------------------------------------------------------
# Exceptions and warnings
# ---------------------------------------------------------------------------


class NotFittedError(ValueError):
    """Raised when a method that requires a fitted model is called before fit()."""


class ConvergenceWarning(UserWarning):
    """Raised when a result rests on a point without verified convergence.

    A fit is verified when its returned point passes the library's own
    first-order check (``result_.converged``), whatever the backend reported.
    The warning is emitted

    * by :meth:`ConditionalTransformationModel.fit`, when no attempt is
      verified and the best finite, feasible point is returned;
    * by each inference call on such a fit (``confint``, ``vcov``,
      ``standard_errors``, ``sandwich_vcov``, ``sandwich_se``, ``wald_test``,
      ``confband``), whose values are computed as usual;
    * by ``confint(type="profile")`` with ``parm=None``, for each interval side
      without an endpoint (``nan`` or ``±inf``).
    """


class CompetingSolutionsWarning(UserWarning):
    """Raised when a search finds two or more distinct verified objective values.

    :meth:`ConditionalTransformationModel.fit` emits it when
    :attr:`~mltpy.optimizer.SearchDiagnostics.distinct_verified_objectives`
    is at least 2: some verified candidate lies more than ``1e-4`` nats per
    unit weight above the best-known solution. The candidates are competing
    local minima **or** weakly identified directions; the warning does not
    claim which. The fit is still verified and returns the best-known
    solution, the lowest NLL of this finite search, which is not certified
    as a global optimum (ADR 0007).

    Examples
    --------
    >>> import warnings
    >>> from mltpy import CompetingSolutionsWarning
    >>> warnings.simplefilter("error", CompetingSolutionsWarning)
    """


class _SupportAtomWarning(UserWarning):
    """Internal — the quantile at ``p < F(a|x)`` is the exponential support atom.

    Emitted by ``_warn_quantile_saturation`` under
    ``base_distribution="exponential"`` (ADR 0005, consequence 3).  A
    dedicated subclass lets :meth:`ConditionalTransformationModel.simulate`
    drop exactly this warning, since its uniform draws hit the atom by design,
    while every other warning from ``predict`` passes through.  Users filtering
    on :class:`UserWarning` still match it.
    """


class _ProfileInnerFailure(Exception):
    """Internal — signals that one inner refit inside profile-CI is unverified.

    Raised by :meth:`ConditionalTransformationModel._profile_loglik_at`
    when the pinned refit lacks a finite original likelihood or a
    ``verified`` first-order certificate, with the pin as an equality row of
    the checked problem (a pin the refit could not honour is a primal
    violation there). Missing or inconclusive certificates count as failures.
    So does a refit whose optimiser raises :class:`RuntimeError` because no
    attempt is usable; the failure is then chained from that error.  The root
    search raises it too, for a refit at ``θ̂_j`` that leaves the fitted basin,
    for a root where the profile jumps, and for a retreat from a failed
    bracket point that finds no sign change (ADR 0019).

    Caught in :meth:`_profile_root`.  At a bracket point it makes the search
    retreat toward ``θ̂_j`` (ADR 0019, Decision 5).  Where the side cannot be
    completed it is translated to the user-facing
    behaviour documented on :meth:`confint` (``ConvergenceWarning`` +
    ``NaN`` endpoint under ``parm=None``, or ``RuntimeError`` under explicit
    ``parm=[j]``).  Never reaches end users.
    """

    def __init__(self, *, j: int, diagnostic: str) -> None:
        self.j = j
        self.diagnostic = diagnostic
        super().__init__(diagnostic)


class _VcovRefusedError(RuntimeError):
    """Internal — :meth:`ConditionalTransformationModel.vcov` refuses its matrix.

    Raised by :meth:`ConditionalTransformationModel._vcov` when the returned
    matrix has a strictly negative diagonal entry, R ``vcov.mlt``'s refusal
    (ADR 0014, Decision 8). Users see a :class:`RuntimeError` from every
    covariance consumer. The profile bracket seed catches exactly this class
    and seeds without the covariance instead (Decisions 11–12).
    """


class _VcovRidgedError(RuntimeError):
    """Internal — the covariance would be R's ridge ``inv(H + λ·I)``.

    Raised only by ``_vcov(regularize, refuse_ridge=True)``, in place of R's
    "Hessian is not invertible, an approximation is used" warning, for the
    profile bracket seed, which does not use a ridge-regularised covariance
    (ADR 0014, Decision 12). Never reaches end users.
    """


# ---------------------------------------------------------------------------
# Valid predict targets
# ---------------------------------------------------------------------------

_VALID_WHAT = (
    "trafo",
    "distribution",
    "logdistribution",
    "survivor",
    "logsurvivor",
    "density",
    "logdensity",
    "hazard",
    "loghazard",
    "cumhazard",
    "logcumhazard",
    "odds",
    "logodds",
    "quantile",
)

_VALID_CONFBAND_WHAT = (
    "trafo",
    "distribution",
    "survivor",
    "density",
    "hazard",
)

# Small epsilon used for bracket safety in the quantile bisection
_BRENTQ_EPS = 1e-10

# Grid size used by R's qmlt() default quantile inversion.
_QMLT_GRID_POINTS = 50

# simulate(): clip Uniform(0,1) draws to [_SIMULATE_U_EPS, 1 − _SIMULATE_U_EPS]
# before inverting through F⁻¹ in _predict_quantile.  At u = 0 / u = 1 the
# base CDF inverse returns ∓∞, which would propagate as NaN through the
# Bernstein bisection.  1e-10 keeps the saturation tail to ppf(1e-10) ≈ ±6.4
# (normal) while losing < 0.0000001% of the
# distribution at each end.  Bracket saturation beyond this is reported by
# _predict_quantile's own warning, not silenced here.
_SIMULATE_U_EPS = 1e-10

# `what` values whose formula involves h'(y) and therefore require hp > 0.
_HP_REQUIRING_WHAT = frozenset({"density", "logdensity", "hazard", "loghazard"})

# Exponential link (ADR 0005): predict() flags rows with h(a|x) < −tol, with
# tol = likelihood._EXPON_SUPPORT_TOL (shared with the interval-row weights,
# #164).  The training support rows θ_b[0] + x_i·β ≥ 0 are only met to the
# solver's feasibility tolerance (AugLagOptions.feas_tol = 1e-7), so a strict
# `< 0` test fires on round-off at in-hull x when every row is active.  On the
# unit-rate exponential scale F(a|x) = 1 − e^{−h(a|x)} ≈ h(a|x) near 0, so the
# negative CDF mass left unflagged is below 1e-7.

# Maximum number of row indices listed in the exponential-support warning.
_MAX_WARN_ROWS = 10


def _warn_competing_solutions(result: OptimizationResult, weight_sum: float) -> None:
    """Emit :class:`CompetingSolutionsWarning` for two or more verified basins.

    The trigger is ``distinct_verified_objectives ≥ 2``, which holds exactly
    when some verified NLL exceeds the best by more than ``1e-4·W``. It is not
    the runner-up gap ``v₍₂₎ − v₍₁₎``, which is ``0`` whenever two starts reach
    the best basin (#209). The message reports the gap from the best-known
    solution to the nearest distinct verified objective, per unit weight ``W``.
    """
    search = result.search
    if search is None or search.distinct_verified_objectives < 2:
        return
    verified = sorted(
        value
        for value, status in zip(search.objectives, search.statuses, strict=True)
        if status == "verified"
    )
    best = verified[0]
    gap = min(
        v - best for v in verified if v - best > _DISTINCT_OBJECTIVE_TOL * weight_sum
    )
    warnings.warn(
        f"The search found {search.distinct_verified_objectives} distinct verified "
        f"objective values in {search.verified_candidates} verified candidates; "
        f"the nearest lies {gap / weight_sum:.3g} nats per unit weight above the "
        "best-known solution. They are competing local minima or weakly "
        "identified directions. The fit returns the best-known solution, which "
        "is not certified as the global optimum; see result_.search.",
        CompetingSolutionsWarning,
        stacklevel=3,
    )


def _shift_h_at_lower_end(
    theta_b0: float,
    m: int,
    *,
    f_scale: NDArray[np.float64] | None,
    xbeta: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """``h(a|x)`` at the lower support end ``a`` on the shift basis.

    Parameters
    ----------
    theta_b0:
        First Bernstein coefficient ``θ_b[0]``; ``h_0(a) = θ_b[0]`` because
        ``B_k(a) = e_0`` at the lower support end ``a``.
    m:
        Number of prediction rows.
    f_scale:
        Per-row scaling factor ``exp(0.5·x_s·γ)``, shape ``(m,)``, or ``None``
        for unscaled fits.
    xbeta:
        Per-row shift ``x_d·β``, shape ``(m,)``, or ``None``.
    offset:
        Per-row offset, shape ``(m,)``, or ``None``.

    Returns
    -------
    NDArray of shape ``(m,)``
        ``θ_b[0]·exp(0.5·x_s·γ) + x_d·β + offset``.
    """
    h_a = np.full(m, theta_b0, dtype=np.float64)
    if f_scale is not None:
        h_a = h_a * f_scale
    if xbeta is not None:
        h_a = h_a + xbeta
    if offset is not None:
        h_a = h_a + offset
    return h_a


def _warn_exponential_support(h_a: NDArray[np.float64], *, stacklevel: int = 3) -> None:
    """Warn when ``h(a|x) < 0`` at prediction rows under the exponential link.

    Parameters
    ----------
    h_a:
        ``h(a|x)`` at the lower support end ``a`` of the response basis, one
        entry per prediction row, offset included.  Shift basis:
        :func:`_shift_h_at_lower_end`.  Interaction basis:
        ``(a(a) ⊗ b(x))ᵀ vec(Θ) + offset`` from the design at ``y = a``.

    Notes
    -----
    ADR 0005 consequence 4.  The fit enforces ``h(a|x_i) ≥ 0`` on the training
    rows only.  On the unscaled shift path ``h(a|x)`` is affine in ``x``, so
    that guarantees ``h(a|x) ≥ 0`` on the convex hull of the training ``x_d``
    and the warning signals extrapolation.  Scaled
    (``θ_b[0]·exp(0.5·x_s·γ) + x_d·β``, convex in ``x``) and on the
    interaction path (``Θ[0, :]·b(x)``, non-linear in ``x``) it can also dip
    below 0 inside the hull.  Rows count as off the support below
    ``−_EXPON_SUPPORT_TOL``.  The returned predictions are left unchanged:
    clamping at ``max(h, 0)`` would turn the model into the observed-point
    threshold model at predict time.  Emitted with ``stacklevel=3`` so that,
    when :meth:`ConditionalTransformationModel.predict` calls it directly,
    the warning points at the caller of ``predict``; a helper one frame
    deeper passes ``stacklevel=4``.
    """
    bad = np.flatnonzero(h_a < -_EXPON_SUPPORT_TOL)
    if bad.size == 0:
        return
    shown = ", ".join(str(i) for i in bad[:_MAX_WARN_ROWS])
    if bad.size > _MAX_WARN_ROWS:
        shown += ", …"
    warnings.warn(
        f"predict(): h(a|x) < 0 at {bad.size} row(s) [{shown}] under "
        "base_distribution='exponential' (min h(a|x) = "
        f"{float(np.min(h_a[bad])):.4g}).  The fit only enforces the support "
        "rule h(a|x_i) ≥ 0 on the training rows (ADR 0005); at these x the "
        "model leaves the exponential support and F(y|x) = 1 − exp(−h(y|x)) "
        "is negative near the lower support end a.  Values are returned "
        "unclamped.",
        UserWarning,
        stacklevel=stacklevel,
    )


def _warn_quantile_saturation(
    z_raw: NDArray[np.float64],
    z_min: float | NDArray[np.float64],
    z_max: float | NDArray[np.float64],
    *,
    target: str,
    bracket: str,
    lower_end: float,
    exponential: bool,
) -> None:
    """Warn when the quantile bisection target is clipped to the basis bracket.

    Parameters
    ----------
    z_raw:
        Unclipped bisection target on the baseline-``h`` scale, shape ``(m,)``.
    z_min, z_max:
        Bracket that ``z_raw`` is clipped to: scalars on the shift basis
        (``[θ_b[0]+ε, θ_b[-1]−ε]``), per-row arrays of shape ``(m,)`` on the
        interaction basis (``[h(a, x_i)+ε, h(b, x_i)−ε]``).
    target:
        Human-readable formula of ``z_raw`` for the message.
    bracket:
        Human-readable formula of the bracket for the message.  Scalar bounds
        are appended as ``= [z_min, z_max]``.
    lower_end:
        Lower support end ``a`` of the response basis.
    exponential:
        ``True`` under ``base_distribution="exponential"``.

    Notes
    -----
    Under the exponential link ``z_raw < z_min`` is equivalent to
    ``p < F(a|x) = 1 − exp(−h(a|x))``: the distribution has a support atom of
    mass ``F(a|x)`` at ``y = a`` (ADR 0005, consequence 3), so the returned
    value ``a`` is the exact quantile, not a numerical saturation.  Those
    rows get their own wording and the :class:`_SupportAtomWarning` category
    (which ``simulate()`` drops); every other clip (the upper end, or any clip
    under another link) keeps the basis-endpoint wording.  Emitted with
    ``stacklevel=4`` (this helper → ``_predict_quantile*`` → ``predict``) so
    that, for a direct call to :meth:`ConditionalTransformationModel.predict`,
    the warnings point at its caller.  The right-censored grid inversion in
    ``_predict_quantile`` does not route through this helper.
    """
    low = z_raw < z_min
    clipped = low | (z_raw > z_max)
    if exponential and np.any(low):
        warnings.warn(
            f"predict(what='quantile'): p < F(a|x) = 1 − exp(−h(a|x)) at "
            f"{int(np.count_nonzero(low))} point(s).  Under "
            "base_distribution='exponential' the distribution has a support "
            "atom of mass F(a|x) at the lower support end y = a (ADR 0005), "
            f"so the quantile at these points is a = {lower_end:.4g}; this is "
            "the exact value, not a numerical saturation.",
            _SupportAtomWarning,
            stacklevel=4,
        )
        clipped = z_raw > z_max
    if np.any(clipped):
        if np.ndim(z_min) == 0 and np.ndim(z_max) == 0:
            bracket = f"{bracket} = [{float(z_min):.4g}, {float(z_max):.4g}]"
        warnings.warn(
            f"predict(what='quantile'): {target} exceeds the basis bracket "
            f"{bracket} at one or more points; clipping for numerical "
            "stability. Quantiles at these points are saturated at the basis "
            "endpoints, not the true asymptotic limit. Consider widening the "
            "basis support or restricting probs away from 0/1.",
            UserWarning,
            stacklevel=4,
        )


def _invert_shift_groups(
    probs: NDArray[np.float64],
    shift: NDArray[np.float64],
    curve: Callable[[float], tuple[NDArray[np.float64], NDArray[np.float64]] | None],
    lower: float,
    upper: float,
) -> tuple[NDArray[np.float64], bool]:
    """Invert each distinct shift's curve once, scattering to input order.

    ``curve(s)`` gives R's ``approx`` table ``(F, y)`` (``F`` strictly
    increasing) or ``None``.  Each probability is interpolated as R's
    ``approx(yleft = -Inf, yright = Inf)``; one left (right) of the table,
    or any with no table, is saturated at ``lower`` (``upper``; ``lower``
    without a table).

    Returns
    -------
    The quantiles, in the order of ``probs``, and whether any was saturated.
    """
    out = np.empty(probs.size, dtype=np.float64)
    if probs.size == 0:
        return out, False
    saturated = False
    values, inverse, counts = np.unique(shift, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    for s, idx in zip(values, np.split(order, np.cumsum(counts)[:-1]), strict=True):
        table = curve(float(s))
        if table is None:
            out[idx] = lower
            saturated = True
            continue
        q = approx_sorted(table[0], table[1], probs[idx])
        low = q == -np.inf
        high = q == np.inf
        q[low] = lower
        q[high] = upper
        saturated = saturated or bool(np.any(low | high))
        out[idx] = q
    return out, saturated


def _qmlt_grid_baseline(
    basis: BernsteinBasis | LogBernsteinBasis | InteractionBasis,
    theta_b: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """R's ``qmlt`` grid for a right-censored shift fit, and ``h_0`` on it.

    Parameters
    ----------
    basis:
        The fit's response basis, a ``BernsteinBasis`` or a
        ``LogBernsteinBasis`` with support ``[a, b]``, ``b > 0``.
    theta_b:
        Baseline coefficients of length ``order + 1``.

    Returns
    -------
    q_grid:
        R's ``mkgrid`` for a survival response: ``_QMLT_GRID_POINTS`` equally
        spaced points from its lower bound 0 to ``b``.
    h0_grid:
        ``h_0`` at ``q_grid``: ``−inf`` at ``y = 0`` (R's ``h(0) = −Inf``),
        the basis's value evaluation ``a(y)ᵀ θ_b`` on ``[a, b]``, and on
        ``(0, a)`` R's linear extrapolation from ``a`` in the basis's own
        coordinate, from the value and slope ``evaluate_with_derivative``
        returns at ``a``.

    Raises
    ------
    TypeError
        If ``basis`` is neither a ``BernsteinBasis`` nor a
        ``LogBernsteinBasis``: the extrapolation is defined only for those.

    Notes
    -----
    With ``h_0'`` the derivative ``d h_0/d y`` (issue #301; basefun's
    extrapolation, measured against tram 1.8.4 / mlt 1.8.4)::

        BernsteinBasis:     h_0(y) = h_0(a) + h_0'(a)·(y − a)
        LogBernsteinBasis:  h_0(y) = h_0(a) + a·h_0'(a)·(log y − log a)

    ``a·h_0'(a)`` is the slope in ``log y``.  A support with ``a ≤ 0``
    has no point in ``(0, a)``; the grid then covers only ``[0, b]``.
    """
    if isinstance(basis, LogBernsteinBasis):
        log_scale = True
    elif isinstance(basis, BernsteinBasis):
        log_scale = False
    else:
        raise TypeError(
            "Right-censored quantile inversion needs a BernsteinBasis or "
            "LogBernsteinBasis response basis (its extrapolation below the "
            f"support is defined only for those); got basis of type "
            f"{type(basis).__name__}."
        )
    a, b = basis.support
    q_grid = np.linspace(0.0, b, _QMLT_GRID_POINTS, dtype=np.float64)
    h0_grid = np.empty(_QMLT_GRID_POINTS, dtype=np.float64)
    h0_grid[0] = -np.inf
    positive = q_grid[1:]
    inside = positive >= a
    h_pos = np.empty(positive.size, dtype=np.float64)
    if np.any(inside):
        h_pos[inside] = basis._evaluate_uncached(positive[inside]) @ theta_b
    below = ~inside
    if np.any(below):
        B_a, dB_a = basis.evaluate_with_derivative(np.array([a], dtype=np.float64))
        h_a = float(B_a[0] @ theta_b)
        dh_a = float(dB_a[0] @ theta_b)
        y_below = positive[below]
        h_pos[below] = (
            h_a + a * dh_a * (np.log(y_below) - math.log(a))
            if log_scale
            else h_a + dh_a * (y_below - a)
        )
    h0_grid[1:] = h_pos
    return q_grid, h0_grid


def _qmlt_grid_cdf(h_grid: NDArray[np.float64], dist: DistOps) -> NDArray[np.float64]:
    """``F(h)`` on the ``qmlt`` grid, with ``F = 0`` at its first point ``y = 0``.

    ``h_grid[0]`` is ``h`` at the survival lower bound, ``−inf`` (R's
    ``h(0) = −Inf``); it is not evaluated, as ``dist.cdf(−inf)`` is not 0
    under every base (the exponential gives ``−inf``).
    """
    cdf = np.empty_like(h_grid)
    cdf[0] = 0.0
    cdf[1:] = dist.cdf(h_grid[1:])
    return cdf


_QMLT_DECREASE_TOL = 1e-7
"""Largest drop of the ``qmlt`` CDF grid below its running maximum that
:func:`_qmlt_inverse_curve` treats as roundoff (issue #303)."""


def _qmlt_inverse_curve(
    q_grid: NDArray[np.float64],
    cdf_grid: NDArray[np.float64],
    shift: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """R's ``approx`` table for ``F⁻¹``, built as R's ``mlt:::.invf`` does.

    Parameters
    ----------
    q_grid:
        The ``qmlt`` grid, increasing.
    cdf_grid:
        ``F`` on it.
    shift:
        The rows' shift, for the error message only.

    Returns
    -------
    ``(F, y)`` with ``F`` strictly increasing, or ``None`` when fewer than
    two grid points remain.

    Raises
    ------
    InfeasibleParameterError
        If the remaining grid drops more than ``_QMLT_DECREASE_TOL`` below its
        running maximum.

    Notes
    -----
    As ``.invf``: drop non-finite grid values and all but the innermost
    point of each flat run at the ends (within ``√eps`` of the extreme
    finite CDF values); fit ``spline(q, F, method = "hyman")``
    (:func:`mltpy._spline.hyman_spline`, evaluated at ``3n`` equally spaced
    points); then the table of R's ``approx(x = s$y, y = s$x)``: spline
    values sorted, tied values merged by the mean of their ``q``.

    Departure from R (issue #303, a maintainer decision; this running
    maximum is not a monotonicity constraint of the fit, which CLAUDE.md
    forbids clipping): a fitted transformation is monotone only
    to the solver's feasibility tolerance, so ``F`` can decrease by a hair,
    where R's Hyman method stops.  A remaining grid at most
    ``_QMLT_DECREASE_TOL`` below its running maximum is replaced by that
    running maximum; a larger drop raises.  Where R returns a result the
    grid is already non-decreasing and nothing changes.
    """
    finite = np.isfinite(cdf_grid)
    if not np.any(finite):
        return None

    eps = float(np.sqrt(np.finfo(float).eps))
    cmin = float(np.min(cdf_grid[finite]))
    cmax = float(np.max(cdf_grid[finite]))
    remove = ~finite
    flat_low = np.where(cdf_grid < cmin + eps)[0]
    flat_high = np.where(cdf_grid > cmax - eps)[0]
    if flat_low.size > 1:
        remove[flat_low[:-1]] = True
    if flat_high.size > 1:
        remove[flat_high[1:]] = True

    keep = ~remove
    qk = q_grid[keep]
    ck = cdf_grid[keep]
    if qk.size < 2:
        return None

    running = np.maximum.accumulate(ck)
    drop = running - ck
    worst = int(np.argmax(drop))
    if drop[worst] > _QMLT_DECREASE_TOL:
        raise InfeasibleParameterError(
            "predict(what='quantile') needs a non-decreasing CDF on the "
            f"right-censored inversion grid, but the fitted theta_ gives F "
            f"{float(drop[worst]):.4g} below its running maximum at "
            f"y = {float(qk[worst]):.6g} (shift {shift:.6g}); at most "
            f"{_QMLT_DECREASE_TOL:g} is treated as roundoff.  theta_ does not "
            "define a monotone transformation."
        )
    xs, ys = hyman_spline(qk, running)
    return regularize_values(ys, xs)


def _invert_right_censored(
    probs: NDArray[np.float64],
    shift: NDArray[np.float64],
    basis: BernsteinBasis | LogBernsteinBasis | InteractionBasis,
    theta_b: NDArray[np.float64],
    dist: DistOps,
) -> tuple[NDArray[np.float64], bool]:
    """Quantiles of a right-censored shift fit by R's ``qmlt`` inversion.

    The one inversion for every right-censored shift fit without scaling
    (``Survreg`` included, issue #301): ``F(h_0(y) + s)`` on
    :func:`_qmlt_grid_baseline`'s grid, inverted per distinct shift ``s``
    through :func:`_qmlt_inverse_curve`.

    Returns
    -------
    The quantiles, in the order of ``probs``, and whether any was saturated
    at a grid end (``0`` or ``b``).
    """
    q_grid, h0_grid = _qmlt_grid_baseline(basis, theta_b)

    def curve(s: float) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        return _qmlt_inverse_curve(q_grid, _qmlt_grid_cdf(h0_grid + s, dist), s)

    return _invert_shift_groups(
        probs, shift, curve, float(q_grid[0]), float(q_grid[-1])
    )


def _bisect_quantile(
    h_at: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    z: NDArray[np.float64],
    a: float,
    b: float,
) -> NDArray[np.float64]:
    """Vectorised bisection for ``h(q_i) = z_i`` on the support ``[a, b]``.

    Parameters
    ----------
    h_at:
        Row-wise evaluation of the increasing baseline transformation: maps
        midpoints of shape ``(m,)`` to ``h`` at those points, row ``i`` at
        ``mid[i]``.  Callers evaluate it through the response basis, so a
        basis that transforms ``y`` first (``LogBernsteinBasis``) is
        inverted correctly (#302).
    z:
        Targets of shape ``(m,)``, already clipped into the bracket.
    a, b:
        Support ends; every midpoint lies in ``[a, b]``.

    Returns
    -------
    NDArray of shape ``(m,)``: the final midpoints.

    Notes
    -----
    At most 60 iterations; stops once the widest remaining bracket is below
    ``_BRENTQ_EPS``, the tolerance of the ``h`` bracket ends.  For a width-100
    support this exits after about 40 iterations, for width 1 after about 33.
    """
    m = z.shape[0]
    lo = np.full(m, a, dtype=float)
    hi = np.full(m, b, dtype=float)
    mid = 0.5 * (lo + hi)
    for _ in range(60):
        if np.max(hi - lo) < _BRENTQ_EPS:
            break
        below = h_at(mid) < z
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
        mid = 0.5 * (lo + hi)
    return cast(NDArray[np.float64], mid)


def _shift_baseline_evaluator(
    basis: BernsteinBasis | InteractionBasis,
    theta_b: NDArray[np.float64],
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """``h_0(y) = a(y)ᵀ θ_b`` through the response basis, value-only.

    Uses the basis's uncached value-only evaluation where it has one (one-use
    bisection midpoints neither need derivatives nor belong in the shared
    caches), else ``evaluate``, as the interaction path does for its y-basis.
    ``basis`` is the fit's response basis (annotated ``BernsteinBasis``, but
    any shift-path basis such as ``LogBernsteinBasis``).

    Raises
    ------
    RuntimeError
        If ``basis`` is an ``InteractionBasis``: the shift path never holds
        one, so this is an internal invariant violation.
    """
    if isinstance(basis, InteractionBasis):
        raise RuntimeError(
            "_shift_baseline_evaluator requires a shift-path response basis, "
            "got an InteractionBasis; this is an internal invariant violation."
        )
    evaluate = getattr(basis, "_evaluate_uncached", basis.evaluate)

    def h_at(y: NDArray[np.float64]) -> NDArray[np.float64]:
        return cast(NDArray[np.float64], evaluate(y) @ theta_b)

    return h_at


def _apply_what(
    what: str,
    h: NDArray[np.float64],
    hp: NDArray[np.float64],
    dist: DistOps,
) -> NDArray[np.float64]:
    """Map a transformation ``h`` and its derivative ``h'`` to a predict target.

    Single source of truth for the ``predict()`` dispatch ladder, shared by
    the shift-basis and interaction-basis paths so the two cannot drift apart.
    Every probability-scale target is computed in log-space (``logpdf``,
    ``logsf``, ``logcdf``) per the CLAUDE.md numerical-stability mandate, and
    uses the same unclipped ``h`` as the likelihood.

    Parameters
    ----------
    what:
        One of the non-``quantile`` members of :data:`_VALID_WHAT`.  ``"trafo"``
        returns ``h``; every other value is a distribution-scale
        target.
    h:
        Transformation values ``h(y|x)`` of shape ``(m,)``.
    hp:
        Derivative ``h'(y|x) = ∂h/∂y`` of shape ``(m,)``.  Only consulted for
        the density/hazard family (:data:`_HP_REQUIRING_WHAT`).
    dist:
        Base distribution providing ``cdf``/``sf``/``pdf``/``logpdf``/
        ``logsf``/``logcdf`` and ``kind``.

    Returns
    -------
    NDArray[np.float64]
        The requested target evaluated at every point, shape ``(m,)``.

    Raises
    ------
    InfeasibleParameterError
        If ``what`` requires ``h'(y) > 0`` (density, hazard, and their logs)
        but ``hp`` is non-positive at one or more points.

    """
    _logcdf = log_ndtr if dist.kind == "normal" else dist.logcdf

    if what in _HP_REQUIRING_WHAT and np.any(hp <= 0.0):
        raise InfeasibleParameterError(
            f"predict(what={what!r}) requires h'(y) > 0, but the fitted "
            f"theta_ yields min(h'(y)) = {float(np.min(hp)):.4g} ≤ 0 at "
            "one or more requested points.  This indicates a non-monotone "
            "transformation — fit() should have rejected this parameter; "
            "if you see this, the model state is inconsistent."
        )

    if what == "trafo":
        return h

    if what == "distribution":
        return dist.cdf(h)
    if what == "logdistribution":
        return cast(NDArray[np.float64], _logcdf(h))
    if what == "survivor":
        return cast(NDArray[np.float64], dist.sf(h))
    if what == "logsurvivor":
        return dist.logsf(h)
    if what == "density":
        return dist.pdf(h) * hp
    if what == "logdensity":
        return dist.logpdf(h) + np.log(hp)
    if what == "hazard":
        return _tail_weight(h, dist, survival=True) * hp
    if what == "loghazard":
        return _log_tail_weight(h, dist, survival=True) + np.log(hp)
    if what == "cumhazard":
        return -dist.logsf(h)
    if what == "logcumhazard":
        if dist.kind == "min_extreme_value":
            return h
        log_s = dist.logsf(h)
        out = np.empty_like(h)
        small = log_s > -np.finfo(float).eps
        # -log(1-F) ~ F to float64 precision; retain log F after F underflows.
        out[small] = _logcdf(h[small])
        out[~small] = np.log(-log_s[~small])
        return out
    if what == "odds":
        return cast(NDArray[np.float64], np.exp(_logcdf(h) - dist.logsf(h)))
    # logodds
    return cast(NDArray[np.float64], _logcdf(h) - dist.logsf(h))


def _extract_feature_names(X: object) -> list[str] | None:
    """Extract column names from DataFrame-like ``X``, else ``None``.

    Kept as a free function so no pandas import is required at module load
    time — we only touch DataFrame-like attributes by duck-typing.

    Raises
    ------
    ValueError
        If ``X`` exposes both ``columns`` and a 2-D ``shape``, but the column
        name count does not match ``shape[1]``.
    """
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    feature_names = [str(c) for c in columns]
    shape = getattr(X, "shape", None)
    if (
        isinstance(shape, tuple)
        and len(shape) >= 2
        and isinstance(shape[1], int | np.integer)
        and len(feature_names) != int(shape[1])
    ):
        raise ValueError(
            f"X columns metadata has length {len(feature_names)} but X has "
            f"{int(shape[1])} columns."
        )
    return feature_names


# How many offending indices a non-finite response error lists (#308).
_MAX_REPORTED_INDICES = 5

_NA_OMIT_ADVICE = (
    "mltpy does not drop missing responses as R's na.omit does; remove those "
    "rows (with their X, weights, offset and scaling) before fitting."
)


def _describe_entries(mask: NDArray[np.bool_], kind: str) -> str:
    """Count the ``True`` entries of ``mask`` and list their first indices.

    For example ``"2 NaN entries at indices 1, 3"``; past
    ``_MAX_REPORTED_INDICES`` the list ends in ``", ..."``.
    """
    idx = np.flatnonzero(mask)
    shown = ", ".join(str(int(i)) for i in idx[:_MAX_REPORTED_INDICES])
    if idx.size > _MAX_REPORTED_INDICES:
        shown += ", ..."
    if idx.size == 1:
        return f"1 {kind} entry at index {shown}"
    return f"{idx.size} {kind} entries at indices {shown}"


def _validate_finite_response(y: NDArray[np.float64] | CensoredData) -> None:
    """Reject a missing or infinite response before any optimisation (#308).

    A plain response holds exact observations, so every entry must be
    finite. In :class:`~mltpy.variables.CensoredData` NaN in ``exact``
    marks a censored row and ``±inf`` bounds encode left and right
    censoring, so only NaN bounds and an infinite ``exact`` are rejected.
    R ``mlt`` would drop NA rows through ``na.omit``; raising instead keeps
    ``n`` and the weights what the caller passed.

    Parameters
    ----------
    y:
        Response: a 1-D float array or ``CensoredData``.

    Raises
    ------
    ValueError
        If a plain ``y`` has a NaN or ``±inf`` entry, ``CensoredData.lower``
        or ``.upper`` has a NaN entry, or ``CensoredData.exact`` has an
        infinite entry. The message counts the entries and gives their first
        indices.
    """
    if not isinstance(y, CensoredData):
        nan = np.isnan(y)
        inf = np.isinf(y)
        if nan.any() or inf.any():
            found = " and ".join(
                _describe_entries(mask, kind)
                for mask, kind in ((nan, "NaN"), (inf, "infinite"))
                if mask.any()
            )
            advice = f" {_NA_OMIT_ADVICE}" if nan.any() else ""
            raise ValueError(
                "y must be finite (expected finite exact observations); "
                f"got {found}.{advice}"
            )
        return
    for name, values, legal_inf in (
        ("lower", y.lower, "-inf on a left-censored row"),
        ("upper", y.upper, "+inf on a right-censored row"),
    ):
        nan = np.isnan(values)
        if nan.any():
            raise ValueError(
                f"CensoredData.{name} must not contain NaN (expected finite "
                f"values, or {legal_inf}); got {_describe_entries(nan, 'NaN')}. "
                f"{_NA_OMIT_ADVICE}"
            )
    inf = np.isinf(y.exact)
    if inf.any():
        raise ValueError(
            "CensoredData.exact must not be infinite (expected a finite value "
            "on an exact row, or NaN on a censored row); got "
            f"{_describe_entries(inf, 'infinite')}."
        )


# ---------------------------------------------------------------------------
# ConditionalTransformationModel
# ---------------------------------------------------------------------------


class ConditionalTransformationModel:
    """Base class for conditional transformation models.

    Fits a monotone transformation h(y|x) parametrised as a Bernstein
    polynomial such that h(y|x) follows a standard distribution.

    Parameters
    ----------
    basis:
        :class:`~mltpy.basis.BernsteinBasis` defining the response
        transformation.
    censoring:
        Censoring type of the response data.  Defaults to
        :attr:`~mltpy.variables.CensoringType.NONE`.
    optimizer_config:
        Optimisation settings.  If ``None``, defaults from
        :class:`~mltpy.optimizer.OptimizerConfig` are used.
    """

    def __init__(
        self,
        basis: BernsteinBasis | InteractionBasis,
        censoring: CensoringType | None = CensoringType.NONE,
        optimizer_config: OptimizerConfig | None = None,
        base_distribution: BaseDistribution = "normal",
        scaling: NDArray[np.float64] | None = None,
    ) -> None:
        _get_dist(base_distribution)  # raises ValueError for unsupported values
        scaling_arr: NDArray[np.float64] | None = None
        scaling_feature_names: list[str] | None = None
        if scaling is not None:
            # ADR 0002 — the non-interaction shift + scaled path supports all
            # four censoring types (#71).  ADR 0003 (#103) integrates scaling
            # with ``InteractionBasis`` (exact data only), but rejects
            # ``"exponential"`` there: the per-column support rows become
            # non-linear in γ (ADR 0003 Decision 5).  On the shift basis the
            # combination is accepted here.  The scale-only, zero-offset
            # support row collapses to θ_b[0] ≥ 0 (issue #114) and fits on
            # every solver; a shift block or a non-zero offset makes the rows
            # non-linear in γ (ADR 0005 Decision 2), which every solver fits:
            # auglag (issue #115), SLSQP and trust-constr (issue #116).
            if base_distribution == "exponential" and isinstance(
                basis, InteractionBasis
            ):
                raise ValueError(
                    "scaling= is not supported with base_distribution="
                    "'exponential' on an InteractionBasis (see "
                    "docs/adr/0003-scaling-with-interaction.md, Decision 5)."
                )
            scaling_feature_names = _extract_feature_names(scaling)
            scaling_arr = np.asarray(scaling, dtype=float)
            if scaling_arr.ndim == 1:
                scaling_arr = scaling_arr[:, None]
            if scaling_arr.ndim != 2:
                raise ValueError(
                    "scaling must be a 2-D array of shape (n, q_s); got shape "
                    f"{scaling_arr.shape}."
                )
            if not np.all(np.isfinite(scaling_arr)):
                raise ValueError("scaling must be finite (no NaN or inf).")
        self.basis = basis
        self.censoring = censoring
        self.optimizer_config = optimizer_config
        self.base_distribution = base_distribution
        self.scaling = scaling_arr
        self.scaling_feature_names_in_: list[str] | None = scaling_feature_names

        # State — set by fit()
        self.theta_: NDArray[np.float64] | None = None
        """Fitted parameter vector ``[theta_basis | beta]``.  ``None`` before
        :meth:`fit`."""

        self.result_: OptimizationResult | None = None
        """Full result object from the last :meth:`fit` call.  ``None`` before
        :meth:`fit`."""

        self.is_fitted_: bool = False
        """Whether :meth:`fit` has been called successfully."""

        self.n_obs_: int | None = None
        """Number of observations used in :meth:`fit`.  For
        :class:`~mltpy.variables.CensoredData`, this is ``y.n``; otherwise
        ``len(y)``.  ``None`` before :meth:`fit`."""

        self.n_free_params_: int | None = None
        """Number of free parameters in the fitted model: ``len(theta_)``
        (Bernstein, shift and scaling coefficients) minus the fixed
        coefficients set through ``OptimizerConfig.lower``, ``upper`` or
        ``fixed_params`` (ADR 0010), as R's ``logLik`` df, those squeezed
        between two equal ones (Decision 9, where R counts them) and those
        forced by the pins and exponential support rows (Decisions 10 and
        12): every entry of the result's ``fixed_coefficients``.  The
        monotonicity constraint ``D @ theta_b >= 0`` is an inequality and
        does not reduce the parameter count.  ``None`` before :meth:`fit`."""

        self._fixed_idx_: NDArray[np.intp] | None = None
        """Sorted indices into :attr:`theta_` of the fixed coefficients: the
        keys of the fit result's
        :attr:`~mltpy.optimizer.OptimizationResult.fixed_coefficients`, the
        ones ``optimize()`` pinned through ``lower`` (0), ``upper``
        (``order``) and the ``fixed_params`` keys, the free basis
        coefficients squeezed between two of them of equal value (ADR 0010,
        Decision 9) and those the pins and exponential support rows force
        (Decisions 10 and 12), snapshot at :meth:`fit`.  Empty when nothing
        is pinned, and always empty for an
        :class:`~mltpy.basis.InteractionBasis`, whose path pins nothing.
        ``None`` before :meth:`fit`."""

        self.hessian_: NDArray[np.float64] | None = None
        """Observed information matrix — analytical Hessian of the *negative*
        log-likelihood evaluated at :attr:`theta_`.  Shape ``(p+q, p+q)``.
        Computed eagerly at the end of :meth:`fit`.  ``None`` before
        :meth:`fit`."""

        self.feature_names_in_: list[str] | None = None
        """Names of the covariate columns supplied to :meth:`fit`, if any.
        Populated from a ``pandas.DataFrame`` column index when available,
        otherwise ``["X1", "X2", ...]``.  ``None`` when the model was fit
        without covariates."""

        # Score matrix — computed eagerly at the end of fit().
        self._estfun_cache_: NDArray[np.float64] | None = None

        self._A_ineq_: NDArray[np.float64] | None = None
        """Inequality constraint matrix from the last auglag fit, shape
        ``(m_ineq, total_params)``.  ``None`` before :meth:`fit` or when
        the solver is not auglag."""

        self._C_eq_: NDArray[np.float64] | None = None
        """Equality constraint matrix from the last auglag fit when
        ``lower`` / ``upper`` / ``fixed_params`` are pinned.  ``None`` when no
        equality constraints were imposed, or when the solver is not auglag.
        Kept for diagnostics only: inference conditions on the fixed
        coefficients through :attr:`_fixed_idx_` on every solver."""

        self.weights_: NDArray[np.float64] | None = None
        """Observation weights supplied to the last :meth:`fit` call.
        ``None`` when no weights were used."""

        self.offset_: NDArray[np.float64] | None = None
        """Per-observation offset supplied to the last :meth:`fit` call.
        ``None`` when no offset was used."""

        # Training response/covariates retained for residuals().  Stored as
        # copies so subsequent caller mutations cannot affect diagnostics.
        self._y_train_: NDArray[np.float64] | CensoredData | None = None
        self._X_train_: NDArray[np.float64] | None = None
        self._weights_train_: NDArray[np.float64] | None = None
        self._offset_train_: NDArray[np.float64] | None = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @property
    def Theta_(self) -> NDArray[np.float64] | None:
        """Coefficient matrix ``Θ`` of shape ``(p, q)`` for interaction models.

        ``None`` before :meth:`fit` or for non-interaction models.
        ``theta_[i*q + j] = Θ[i, j]`` (row-major layout).
        """
        if self.theta_ is None or not isinstance(self.basis, InteractionBasis):
            return None
        p = self.basis.n_y_params
        q = self.basis.n_x_params
        # On the scaled-interaction path theta_ = [vec_C(Θ) | γ]; reshape only
        # the leading p·q block (ADR 0003 Decision 1).
        return self.theta_[: p * q].reshape(p, q)

    @property
    def gamma_(self) -> NDArray[np.float64]:
        """Fitted scaling-block coefficients ``γ`` (length ``q_s``).

        Sign-aligned with R ``tram::*(scale=...)``'s scaling block (no flip
        needed for parity comparisons; see ``docs/adr/0002-scaling-terms.md``,
        Decision 5).  Raises rather than returning ``None`` so the contract
        matches the other fitted-coefficient accessors (``coef_``, ``sigma_``,
        ``intercept_``).

        Raises
        ------
        NotFittedError
            If accessed before :meth:`fit`.
        ValueError
            If the model was constructed without ``scaling=``.
        """
        self._check_is_fitted()
        if self.scaling is None:
            raise ValueError("Model was not fitted with scaling=; gamma_ is undefined.")
        if self.theta_ is None:
            raise RuntimeError("Unexpected None theta_ for fitted model")
        if isinstance(self.basis, InteractionBasis):
            # Interaction layout is [vec_C(Θ) | γ]; γ is the trailing q_s block
            # (ADR 0003).  No contiguous shift block, so _split_fitted_theta
            # does not apply here.
            n_theta = self.basis.n_y_params * self.basis.n_x_params
            return self.theta_[n_theta:]
        _, _, gamma, _, _, _ = self._split_fitted_theta()
        if gamma is None:
            raise RuntimeError("Unexpected None γ block for a scaled fit")
        return gamma

    def _transformation(self) -> FittedTransformation:
        """The fitted transformation ``h(y|x)`` at :attr:`theta_`.

        Built on demand by :func:`mltpy._transformation.fitted_transformation`,
        which alone splits the parameter layout (``p`` from the basis,
        ``q_s`` from ``scaling.shape[1]``, ``q_d`` the remainder); never
        cached or stored on the model.

        Raises
        ------
        RuntimeError
            If ``theta_`` is missing (model not fitted).
        ValueError
            If ``theta_`` is too short for the basis and scaling blocks.
        NotImplementedError
            On an :class:`~mltpy.basis.InteractionBasis` model, whose
            ``[vec_C(Θ) | γ]`` layout is not supported yet (#320).
        """
        if self.theta_ is None:
            raise RuntimeError(
                "Model parameters (theta_) are unexpectedly missing; the model "
                "must be fitted before its transformation can be built."
            )
        return fitted_transformation(self.basis, self.theta_, self.scaling)

    def _shift_transformation(self) -> ShiftTransformation:
        """:meth:`_transformation` on a model with the shift layout.

        Raises
        ------
        RuntimeError
            If ``theta_`` is missing (model not fitted).
        NotImplementedError
            If the model's layout is not ``[θ_b | β | γ]``: today the factory
            refuses an :class:`~mltpy.basis.InteractionBasis` itself; once it
            builds the interaction transformation (#320), this check keeps
            the shift-only callers refusing it.
        """
        t = self._transformation()
        if not isinstance(t, ShiftTransformation):
            raise NotImplementedError(
                "Expected the shift layout [theta_b | beta | gamma], got a "
                f"{type(t).__name__}."
            )
        return t

    def _split_fitted_theta(
        self,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        int,
        int,
        int,
    ]:
        """Decompose the fitted ``theta_`` into its ``[theta_b | β | γ]`` blocks.

        A thin wrapper over :class:`~mltpy._transformation.ShiftTransformation`
        for the callers not yet moved to :meth:`_transformation` (#318–#321);
        whichever removes the last of them deletes it.

        Returns
        -------
        tuple
            ``(theta_b, beta, gamma, p, q_d, q_s)``.  ``beta`` is ``None`` when
            there are no shift covariates (``q_d == 0``); ``gamma`` is ``None``
            when the model was fitted without ``scaling=`` (``q_s == 0``).

        Raises
        ------
        RuntimeError
            If ``theta_`` is missing (model not fitted).
        NotImplementedError
            If called on an :class:`~mltpy.basis.InteractionBasis` model, whose
            layout is ``[vec_C(Θ) | γ]`` with no contiguous shift block.
        """
        t = self._shift_transformation()
        return (
            t.theta_b,
            t.beta if t.q_d > 0 else None,
            t.gamma if t.q_s > 0 else None,
            t.p,
            t.q_d,
            t.q_s,
        )

    def _check_is_fitted(self) -> None:
        """Raise :exc:`NotFittedError` if the model has not been fitted yet."""
        if not self.is_fitted_:
            raise NotFittedError("Model has not been fitted yet. Call fit(y) first.")

    def _unverified_detail(self) -> str | None:
        """Verdict and reason of an unverified fit, or ``None`` if verified.

        A fit is unverified when ``result_.converged`` is ``False``: its final
        certificate is ``rejected`` or ``inconclusive`` (or missing), yet
        :meth:`fit` returned it as a usable candidate.
        """
        if self.result_ is None or self.result_.converged:
            return None
        evidence = self.result_.verification
        if evidence is None:
            return "verdict None: missing"
        return f"verdict {evidence.get('verdict')!r}: {evidence.get('reason')}"

    def _warn_if_unverified(self, method: str) -> None:
        """Emit one :class:`ConvergenceWarning` if :attr:`theta_` is unverified.

        Each public inference entry point calls this once, before computing;
        they delegate to private implementations, so a call nested inside
        another entry point stays silent. ``method="profile"`` selects the
        profile-interval text: its reference likelihood can only widen the
        intervals.
        """
        detail = self._unverified_detail()
        if detail is None:
            return
        if method == "profile":
            consequence = (
                "Profile intervals use its log-likelihood as the reference and "
                "may be wider than at a verified maximum."
            )
        else:
            consequence = (
                f"`{method}` treats it as the maximum likelihood estimate, which "
                "is not established."
            )
        warnings.warn(
            f"theta_ is an unverified fit ({detail}). {consequence}",
            ConvergenceWarning,
            stacklevel=3,
        )

    def _is_laplace_kink_fit(self) -> bool:
        """Whether the fit is Laplace with a positive-weight exact row."""
        return (
            self.base_distribution == "laplace"
            and self._y_train_ is not None
            and bool(np.any(positive_exact_rows(self._y_train_, self._weights_train_)))
        )

    def _warn_if_laplace_kink_fit(self, method: str) -> None:
        """Emit one :class:`UserWarning` if the Hessian omits ``|h|`` terms.

        ADR 0014, Decision 13: on an exact row ``-log f(h) = log 2 + |h|`` has
        zero second derivative off ``h = 0``, so the Hessian carries none of
        that term's information, whatever the verdict of the fit. Called
        like :meth:`_warn_if_unverified`, once by each public entry point that
        uses the covariance for inference; profile intervals use it only as a
        bracket seed and do not call this.
        """
        if not self._is_laplace_kink_fit():
            return
        if isinstance(self.basis, InteractionBasis):
            advice = (
                'confint(type="profile") does not use the Hessian, but it does '
                "not support InteractionBasis models."
            )
        else:
            advice = 'Use confint(type="profile"), which does not rely on the Hessian.'
        warnings.warn(
            "theta_ is a Laplace fit with exact rows, whose |h| terms the "
            f"Hessian omits, so the standard errors behind `{method}` are not "
            f"valid. {advice}",
            UserWarning,
            stacklevel=3,
        )

    def _validate_input(
        self,
        y: NDArray[np.float64] | CensoredData,
        X: NDArray[np.float64] | None,
    ) -> tuple[NDArray[np.float64] | CensoredData, NDArray[np.float64] | None]:
        """Coerce and validate ``y`` and ``X`` before fitting.

        Parameters
        ----------
        y:
            Response.  ``pd.Series`` and array-likes are coerced to
            ``np.ndarray``.  ``CensoredData`` is passed through.
        X:
            Optional covariate matrix.

        Returns
        -------
        (y_clean, X_clean)

        Raises
        ------
        ValueError
            If ``y`` has no observations (array or ``CensoredData``), if it
            is not finite where it must be (NaN or ``±inf`` in a plain
            array, NaN in ``CensoredData`` bounds, ``±inf`` in
            ``CensoredData.exact``), if observations fall outside
            ``basis.support``, if ``X`` shape does not match ``y``, or if
            censored bounds are inconsistent.
        """
        a, b = self.basis.support

        if isinstance(y, CensoredData):
            # #250: optimize()'s check, run here before weights, offset and
            # scaling are validated against n.
            _validate_nonempty(y.n)
            _validate_finite_response(y)
            # Check finite lower/upper bounds lie within support
            fin_lo = y.lower[np.isfinite(y.lower)]
            fin_hi = y.upper[np.isfinite(y.upper)]
            for vals, name in [(fin_lo, "lower"), (fin_hi, "upper")]:
                if len(vals) and (vals.min() < a or vals.max() > b):
                    raise ValueError(
                        f"CensoredData.{name} contains values outside support "
                        f"[{a}, {b}]. Adjust BernsteinBasis(support=...) accordingly."
                    )
            n = y.n
            y_clean: NDArray[np.float64] | CensoredData = y
        else:
            # Coerce without importing pandas: np.asarray handles pd.Series
            y_arr = np.asarray(y, dtype=float).ravel()
            _validate_nonempty(y_arr.size)
            _validate_finite_response(y_arr)
            if y_arr.min() < a or y_arr.max() > b:
                raise ValueError(
                    f"y contains values outside support [{a}, {b}]. "
                    f"Adjust BernsteinBasis(support=...) accordingly. "
                    f"(min={y_arr.min():.4g}, max={y_arr.max():.4g})"
                )
            n = len(y_arr)
            y_clean = y_arr

        X_clean: NDArray[np.float64] | None = None
        if X is not None:
            X_clean = np.asarray(X, dtype=float)
            if X_clean.ndim == 1:
                X_clean = X_clean[:, None]
            if X_clean.shape[0] != n:
                raise ValueError(
                    f"X has {X_clean.shape[0]} rows, but y has {n} "
                    "observations. Both must match."
                )

        return y_clean, X_clean

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        y: NDArray[np.float64] | CensoredData,
        X: NDArray[np.float64] | None = None,
        weights: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
    ) -> "ConditionalTransformationModel":
        """Fit the transformation model by maximum likelihood.

        Parameters
        ----------
        y:
            Response observations.  Must lie within ``basis.support``.
            Accepts ``np.ndarray``, ``pd.Series``, or
            :class:`~mltpy.variables.CensoredData`.
        X:
            Optional covariate matrix of shape ``(n, q)``.  If given, the
            last ``q`` entries of ``theta_`` are regression coefficients.
        weights:
            Optional non-negative per-observation weights of shape ``(n,)``.
            The weighted log-likelihood ``Σ w_i · ℓ_i`` is maximised. Solvers
            use its mean per unit weight; reporting and inference use the
            original weights. ``None`` is equivalent to all-ones.
            Zero-weight rows contribute nothing to likelihoods or scores,
            but still undergo validation and participate in fitting setup
            (support, constraints and initialization). Filter rows before
            fitting when row-deletion behavior is required.
        offset:
            Optional per-observation offset of shape ``(n,)``.  Added to
            ``h(y|x)`` before distribution calls on every likelihood
            evaluation: ``h_eff = B·θ_b + X·β + offset``.  ``None`` is
            equivalent to all-zeros.

        Returns
        -------
        self
            Returns itself for method chaining::

                cdf = model.fit(y).predict(y, what="distribution")

        Raises
        ------
        ValueError
            If ``y`` has no observations or is not finite where it must be
            (both checked before ``weights``, ``offset``, ``scaling`` and any
            optimisation), contains values outside ``basis.support``, has
            censored rows that contradict the model's ``censoring``, or if
            ``weights``/``offset`` have the wrong shape or invalid values; or
            if pins in the optimizer config are inconsistent. A plain ``y``
            must be finite; ``CensoredData`` bounds must not be NaN (``±inf``
            encodes censoring) and its ``exact`` must not be ``±inf`` (NaN
            marks a censored row). The message counts the offending entries
            and gives their first indices. Unlike R ``mlt``, whose model
            frame drops NA rows through ``na.omit``, a missing response
            raises: dropping rows silently would change ``n`` and the
            weights without telling the caller. Remove such rows, with their
            ``X``, ``weights``, ``offset`` and ``scaling``, before fitting.
        NotImplementedError
            For combinations without a likelihood: truncation bounds with
            ``scaling=`` or an :class:`~mltpy.basis.InteractionBasis`, and
            censored rows or pins on an ``InteractionBasis``.
        RuntimeError
            If no attempt ends at a finite, feasible point. A fit that has one
            but is not verified is returned with a warning instead.

        Warns
        -----
        ConvergenceWarning
            If the returned point is not verified (``result_.converged`` is
            ``False``). The message gives the backend's message and the
            check's reason.
        CompetingSolutionsWarning
            If the search finds two or more distinct verified objective
            values, as truncated fits can (ADR 0007).
        """
        with _bernstein_design_holder():
            feature_names = _extract_feature_names(X)
            y_clean, X_clean = self._validate_input(y, X)
            n = int(y_clean.n) if isinstance(y_clean, CensoredData) else len(y_clean)
            weights_clean, offset_clean = _validate_weights_offset(weights, offset, n)
            if self.scaling is not None and self.scaling.shape[0] != n:
                raise ValueError(
                    f"scaling has {self.scaling.shape[0]} rows but y has {n} "
                    "observations; both must match."
                )

            if self.scaling is not None and isinstance(self.basis, InteractionBasis):
                # ADR 0003 Decision 7 — mirror R tram's stram "highly experimental"
                # warning for the combined non-proportional, heteroskedastic CTM.
                warnings.warn(
                    "scaling= with InteractionBasis is an experimental path; "
                    "validate against your use case (mirrors R tram's stram "
                    "warning).",
                    UserWarning,
                    stacklevel=2,
                )

            censoring_arg = (
                CensoringType.NONE if self.censoring is None else self.censoring
            )
            result = optimize(
                self.basis,
                y_clean,
                X=X_clean,
                censoring=censoring_arg,
                config=self.optimizer_config,
                base_distribution=self.base_distribution,
                weights=weights_clean,
                offset=offset_clean,
                scaling=self.scaling,
            )

            if not result.converged:
                verification = (
                    f" Final verification: {result.verification['reason']}."
                    if result.verification is not None
                    else ""
                )
                warnings.warn(
                    f"Optimization did not converge after {result.n_restarts} "
                    f"restarts. Solver message: {result.solver_message}.{verification} "
                    "The result is the best found, but may not be the MLE.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            _warn_competing_solutions(
                result, float(n if weights_clean is None else np.sum(weights_clean))
            )

            self.theta_ = result.theta
            self.result_ = result
            self.is_fitted_ = True
            self._A_ineq_ = result.constraint_A_ineq
            self._C_eq_ = result.constraint_C_eq
            self.n_obs_ = (
                int(y_clean.n) if isinstance(y_clean, CensoredData) else len(y_clean)
            )
            # ADR 0010: the coefficients optimize() pinned are fixed, not
            # estimated; the fit's result carries them (#299).
            fixed = sorted(result.fixed_coefficients)
            self._fixed_idx_ = np.array(fixed, dtype=np.intp)
            self.n_free_params_ = int(result.theta.size) - len(fixed)

            # Feature names for the covariate block of theta_.
            if X_clean is not None:
                q = X_clean.shape[1]
                if feature_names is None:
                    feature_names = [f"X{j + 1}" for j in range(q)]
                self.feature_names_in_ = feature_names
            else:
                self.feature_names_in_ = None

            # Observed information and score matrix — computed eagerly so that
            # later mutations of the caller's ``y``/``X`` cannot affect
            # ``vcov()`` or ``estfun()`` results.  Failures here indicate a real
            # modelling problem (degenerate basis, constraint-binding fit);
            # surface them.
            self.weights_ = weights_clean
            self.offset_ = offset_clean

            self.hessian_ = _hessian(
                self.theta_,
                self.basis,
                y_clean,
                X_clean,
                censoring_arg,
                base_distribution=self.base_distribution,
                weights=weights_clean,
                offset=offset_clean,
                scaling=self.scaling,
            )
            self._estfun_cache_ = _score_matrix(
                self.theta_,
                self.basis,
                y_clean,
                X_clean,
                censoring_arg,
                base_distribution=self.base_distribution,
                weights=weights_clean,
                offset=offset_clean,
                scaling=self.scaling,
            )

            # Snapshot the training response and covariates for diagnostics
            # (residuals()).  Defensive copies so caller mutations of the
            # original ``y``/``X`` cannot leak into later diagnostic calls.
            if isinstance(y_clean, CensoredData):
                self._y_train_ = CensoredData(
                    exact=y_clean.exact.copy(),
                    lower=y_clean.lower.copy(),
                    upper=y_clean.upper.copy(),
                    trunc_lower=(
                        y_clean.trunc_lower.copy()
                        if y_clean.trunc_lower is not None
                        else None
                    ),
                    trunc_upper=(
                        y_clean.trunc_upper.copy()
                        if y_clean.trunc_upper is not None
                        else None
                    ),
                )
            else:
                self._y_train_ = y_clean.copy()
            self._X_train_ = X_clean.copy() if X_clean is not None else None
            self._weights_train_ = (
                weights_clean.copy() if weights_clean is not None else None
            )
            self._offset_train_ = (
                offset_clean.copy() if offset_clean is not None else None
            )
            return self

    def predict(
        self,
        y_new: NDArray[np.float64],
        X_new: NDArray[np.float64] | None = None,
        what: Literal[
            "trafo",
            "distribution",
            "logdistribution",
            "survivor",
            "logsurvivor",
            "density",
            "logdensity",
            "hazard",
            "loghazard",
            "cumhazard",
            "logcumhazard",
            "odds",
            "logodds",
            "quantile",
        ] = "distribution",
        offset_new: NDArray[np.float64] | None = None,
        X_scale_new: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute model predictions at new observations.

        Parameters
        ----------
        y_new:
            For ``what="quantile"``: probabilities in ``(0, 1)``.
            For all other ``what``: response values in ``basis.support``.
        X_new:
            Covariate matrix of shape ``(m, q)``: required exactly when the
            model was fitted with covariates, and ``None`` otherwise.  A
            1-D array is one column.  On the shift basis, for every
            ``what`` but ``"quantile"``, a single row of ``X_new``,
            ``offset_new`` or ``X_scale_new`` is broadcast against the ``m``
            values of ``y_new``.
        offset_new:
            Optional finite per-observation offset of shape ``(m,)``.  Added
            to ``h(y|x)`` before distribution calls.
        X_scale_new:
            New-data scaling-design matrix of shape ``(m, q_s)``, required
            when the model was fitted with ``scaling=``.  Enters via
            ``h(y|x_d, x_s) = h_0(y) · exp(0.5 · x_s · γ) + x_d · β`` —
            same parameterisation as :meth:`fit`.  On ``InteractionBasis``
            models (ADR 0003) there is no ``β`` block and the factor scales
            the interacting baseline: ``h = (a(y) ⊗ b(x))ᵀ vec(Θ) ·
            exp(0.5 · x_s · γ)``.  Pass ``None`` for non-scaling fits.
        what:
            Type of prediction.  Let ``h = h(y|x)`` and ``h' = ∂h/∂y``; ``F``,
            ``S``, ``f`` denote the base distribution's CDF, survivor, and PDF.

            * ``"trafo"``           — Transformation ``h(y|x)``
            * ``"distribution"``    — CDF: ``F(h)``
            * ``"logdistribution"`` — ``log F(h)``
            * ``"survivor"``        — Survivor: ``S(h) = 1 − F(h)``
            * ``"logsurvivor"``     — ``log S(h)``
            * ``"density"``         — PDF: ``f(h) · h'``
            * ``"logdensity"``      — ``log f(h) + log h'``
            * ``"hazard"``          — Hazard: ``f(h) · h' / S(h)``
            * ``"loghazard"``       — ``log f(h) + log h' − log S(h)``
            * ``"cumhazard"``       — Cumulative hazard: ``−log S(h)``
            * ``"logcumhazard"``    — ``log(−log S(h))``
            * ``"odds"``            — ``F(h) / S(h)``
            * ``"logodds"``         — ``log F(h) − log S(h)``
            * ``"quantile"``        — Quantile via inversion; right-censored
              models use an R-compatible grid+spline inversion.

        Returns
        -------
        NDArray of shape ``(m,)``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``what`` is not one of the valid options; or, on the shift
            basis and for every ``what`` but ``"quantile"``, if ``X_new`` or
            ``X_scale_new`` is omitted on a fit with that block, given on a
            fit without it, or has the wrong number of columns, or if
            ``X_new``, ``X_scale_new`` or ``offset_new`` has neither 1 nor
            ``m`` rows; the message names the argument.  Elsewhere, if
            ``offset_new`` or ``X_scale_new`` has the wrong shape.

        Warns
        -----
        UserWarning
            Under ``base_distribution="exponential"`` (shift or interaction
            basis), when ``h(a|x) < 0`` at one or more rows of ``X_new``
            (``a`` the lower support end), naming those rows.  Values are
            returned unclamped.
        UserWarning
            For ``what="quantile"``, when the inversion target is clipped to
            the basis bracket, or (exponential link) when ``p < F(a|x)`` so
            the quantile is the support atom ``a``.

        Notes
        -----
        Log-scale variants use ``scipy.special.log_ndtr`` for the normal
        distribution's log-CDF (more accurate in the tails) and
        ``dist.logcdf``/``logsf``/``logpdf`` otherwise.

        **Exponential link (ADR 0005).**  The fit enforces the lower-support-end
        rule ``h(a|x_i) ≥ 0`` on every training row.  Where ``h(a|x) > 0`` the
        fitted distribution has a support atom at ``y = a`` with mass
        ``F(a|x) = 1 − e^{−h(a|x)}`` (a jump in the cumulative hazard at
        ``a``): ``what="distribution"`` returns that mass at ``y = a``, and
        ``what="quantile"`` returns ``a`` for every ``p < F(a|x)`` (except on
        right-censored fits, whose quantiles follow R ``qmlt``'s grid
        inversion on ``[0, b]`` with the CDF forced to 0 at the first grid
        point, so small ``p`` are interpolated rather than returned as ``a``).
        Fitting still scores an exact observation with ``y_i = a`` with the
        density, not the atom mass.  The rule only covers the training rows:
        on the unscaled shift path it holds on the convex hull of the training
        ``X``, but a new ``x``
        outside it can give ``h(a|x) < 0`` and a negative CDF near ``a``.
        ``predict`` then warns and returns the raw values.  It does not
        clamp at ``max(h, 0)``, which would turn the fit into an
        observed-point threshold model.  The check already uses the scaled
        form ``θ_b[0]·e^{0.5·x_s·γ} + x_d·β + offset``; that is convex in
        ``x``, so once ``scaling=`` is supported with this link it can also
        fire inside the hull.  On an :class:`~mltpy.basis.InteractionBasis`
        the check uses ``h(a|x) = (a(a) ⊗ b(x))ᵀ vec(Θ) + offset`` from the
        design at ``y = a``; ``b(x)`` is non-linear in ``x``, so it can fire
        between training points too (#158).  The density-scale targets (``"density"``,
        ``"hazard"``, …) describe the continuous part only and use the smooth
        extension ``log f = −h``, which stays finite for ``h < 0``; they
        neither show the atom nor reveal off-support rows.

        Examples
        --------
        >>> model = MLT(order=4, support=(0, 1)).fit(y)
        >>> cdf = model.predict(y_new, what="distribution")
        >>> q50 = model.predict(np.array([0.5]), what="quantile")
        """
        self._check_is_fitted()
        if self.theta_ is None:
            raise RuntimeError(
                "Model parameters (theta_) are unexpectedly missing after fitting."
            )

        if what not in _VALID_WHAT:
            raise ValueError(f"what={what!r} is invalid. Allowed: {_VALID_WHAT}")

        y_arr = np.asarray(y_new, dtype=float).ravel()
        if what != "quantile" and not isinstance(self.basis, InteractionBasis):
            return self._predict_shift(
                y_arr, what, X_new=X_new, X_scale_new=X_scale_new, offset_new=offset_new
            )

        # ------------------------------------------------------------------
        # Interaction basis and shift quantile paths
        # ------------------------------------------------------------------
        m = y_arr.shape[0]
        offset_arr: NDArray[np.float64] | None = (
            _validate_offset(offset_new, m) if offset_new is not None else None
        )
        X_arr: NDArray[np.float64] | None = None
        if X_new is not None:
            X_arr = np.asarray(X_new, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr[:, None]

        # ------------------------------------------------------------------
        # Scaling-design validation (ADR 0002; required when the model was
        # fit with ``scaling=``).  Validated here so the same check fires
        # on the interaction path and the shift quantile path.
        # ------------------------------------------------------------------
        X_scale_arr: NDArray[np.float64] | None = None
        if self.scaling is not None:
            if X_scale_new is None:
                raise ValueError(
                    "Model was fitted with scaling=; X_scale_new must be "
                    f"provided (shape (m, {self.scaling.shape[1]}))."
                )
            X_scale_arr = np.asarray(X_scale_new, dtype=float)
            if X_scale_arr.ndim == 1:
                X_scale_arr = X_scale_arr[:, None]
            if X_scale_arr.ndim != 2:
                raise ValueError(
                    "X_scale_new must be a 2-D array of shape (m, q_s); "
                    f"got shape {X_scale_arr.shape}."
                )
            if X_scale_arr.shape[0] != m:
                raise ValueError(
                    f"X_scale_new has {X_scale_arr.shape[0]} rows but y_new "
                    f"has {m} elements; both must match."
                )
            if X_scale_arr.shape[1] != self.scaling.shape[1]:
                raise ValueError(
                    f"X_scale_new has {X_scale_arr.shape[1]} columns but the "
                    f"fitted model has q_s={self.scaling.shape[1]} scaling "
                    "coefficients."
                )
        elif X_scale_new is not None:
            raise ValueError(
                "Model was not fitted with scaling=; X_scale_new must be None."
            )

        # ------------------------------------------------------------------
        # Interaction basis path
        # ------------------------------------------------------------------
        if isinstance(self.basis, InteractionBasis):
            if X_arr is None:
                raise ValueError(
                    "InteractionBasis model requires X_new for prediction."
                )
            if X_arr.shape[0] != y_arr.shape[0]:
                raise ValueError(
                    f"X_new has {X_arr.shape[0]} rows but y_new has "
                    f"{y_arr.shape[0]} elements; they must match for "
                    "InteractionBasis prediction."
                )
            x_1d = self.basis._coerce_x(X_arr)
            # θ = [vec_C(Θ) | γ] (ADR 0003): the design only spans vec_C(Θ).
            pq = self.basis.n_params
            theta_vec = self.theta_[:pq]
            # Scaling factor f_i = exp(0.5 · x_s,i · γ) multiplies the
            # interacting baseline and its y-derivative alike; the offset
            # enters after scaling, as in the likelihood.
            ia_scale: NDArray[np.float64] | None = None
            if X_scale_arr is not None:
                ia_scale = np.exp(0.5 * (X_scale_arr @ self.theta_[pq:]))
            if self.base_distribution == "exponential":
                # ADR 0005 on the interaction path (#158): h(a|x) =
                # (a(a) ⊗ b(x))ᵀ vec(Θ) is non-linear in x, so the training
                # support rows do not cover new x even inside the hull.
                y_lower = self.basis.support[0]
                h_a = self.basis.evaluate(np.full(m, y_lower), x_1d) @ theta_vec
                if ia_scale is not None:
                    h_a = h_a * ia_scale
                if offset_arr is not None:
                    h_a = h_a + offset_arr
                _warn_exponential_support(h_a)
            if what == "quantile":
                return self._predict_quantile_interaction(
                    y_arr, X_arr, offset=offset_arr, X_scale=X_scale_arr
                )
            A, dA = self.basis.y_basis.evaluate_with_derivative(y_arr)  # (m, p)
            Theta = theta_vec.reshape(self.basis.n_y_params, self.basis.n_x_params)
            # Contract x first, as in quantile prediction, avoiding (m, p*q).
            theta_rows = self.basis.x_basis.evaluate(x_1d) @ Theta.T  # (m, p)
            h = np.einsum("ij,ij->i", A, theta_rows)
            hp = np.einsum("ij,ij->i", dA, theta_rows)
            if ia_scale is not None:
                h = h * ia_scale
                hp = hp * ia_scale
            if offset_arr is not None:
                h = h + offset_arr

            # `what` is already validated against _VALID_WHAT at the top of
            # predict(), and "quantile" returned above — so every remaining
            # value is a distribution-scale target the shared ladder handles.
            dist = _get_dist(self.base_distribution)
            return _apply_what(what, h, hp, dist)

        # ------------------------------------------------------------------
        # Standard (shift) basis path: quantiles (#318 moves them)
        # ------------------------------------------------------------------
        theta_b, beta_fit, gamma_fit, _, q_d, _ = self._split_fitted_theta()
        check_support = self.base_distribution == "exponential"

        # Scaling factor f_i = exp(0.5 · x_s,i · γ).  Same convention as
        # likelihood._ll_none (and R `mlt:::tmlt`), so γ is sign- and
        # magnitude-aligned with R `tram`'s scaling block.
        scale_factor: NDArray[np.float64] | None = None
        if gamma_fit is not None and X_scale_arr is not None:
            scale_factor = np.exp(0.5 * (X_scale_arr @ gamma_fit))
        xbeta: NDArray[np.float64] | None = None
        if q_d > 0:
            if X_arr is None:
                raise ValueError(
                    "Model was fitted with covariates; X_new must be "
                    "provided for conditional quantile prediction."
                )
            if X_arr.shape[0] != y_arr.shape[0]:
                raise ValueError(
                    f"X_new has {X_arr.shape[0]} rows but y_new has "
                    f"{y_arr.shape[0]} elements; they must match for "
                    "quantile prediction."
                )
            assert beta_fit is not None
            if X_arr.shape[1] != beta_fit.shape[0]:
                raise ValueError(
                    f"X_new has {X_arr.shape[1]} columns but the fitted "
                    f"model has {beta_fit.shape[0]} covariate coefficients."
                )
            xbeta = X_arr @ beta_fit
        if check_support:
            _warn_exponential_support(
                _shift_h_at_lower_end(
                    float(theta_b[0]),
                    m,
                    f_scale=scale_factor,
                    xbeta=xbeta,
                    offset=offset_arr,
                )
            )
        if gamma_fit is not None and X_scale_arr is not None:
            return self._predict_quantile_scaling(
                y_arr,
                theta_b,
                gamma_fit,
                X_scale_arr,
                xbeta=xbeta,
                offset=offset_arr,
            )
        return self._predict_quantile(y_arr, theta_b, xbeta=xbeta, offset=offset_arr)

    def _predict_shift(
        self,
        y_arr: NDArray[np.float64],
        what: str,
        *,
        X_new: NDArray[np.float64] | None,
        X_scale_new: NDArray[np.float64] | None,
        offset_new: NDArray[np.float64] | None,
    ) -> NDArray[np.float64]:
        """:meth:`predict` for every ``what`` but ``"quantile"``, shift layout.

        ``h`` and ``h'`` come from the fitted transformation (#317), which
        validates ``X_new``, ``X_scale_new`` and ``offset_new`` against the
        layout (a single row broadcasts against the ``m`` values of
        ``y_new``) and names them in its errors.  Under the exponential base
        it warns where ``h(a|x) = θ_b[0]·s + m < 0`` (ADR 0005: ``h_0(a) =
        θ_b[0]``, the fit's own support rule), from the row terms.
        """
        trafo = self._shift_transformation()
        names = ArgNames(
            y="y_new", X="X_new", X_scale="X_scale_new", offset="offset_new"
        )
        ev = trafo.evaluate(y_arr, X_new, X_scale_new, offset_new, names=names)
        if self.base_distribution == "exponential":
            s_rows, m_rows = trafo.row_terms(
                X_new, X_scale_new, offset_new, names=names
            )
            h_a = float(trafo.theta_b[0]) * s_rows + m_rows
            _warn_exponential_support(np.broadcast_to(h_a, y_arr.shape), stacklevel=4)

        dist = _get_dist(self.base_distribution)
        return _apply_what(what, ev.h, ev.h_prime, dist)

    def _predict_quantile(
        self,
        probs: NDArray[np.float64],
        theta_b: NDArray[np.float64],
        xbeta: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Numerically invert the fitted distribution for quantile prediction.

        For right-censored models, follow R ``mlt::qmlt`` semantics
        (:func:`_invert_right_censored`, every class including ``Survreg``):
        evaluate the CDF on R's 50-point grid from 0 to ``b`` (``F = 0`` at
        ``y = 0``; ``h_0`` through the response basis, extrapolated linearly
        in its own coordinate below ``a``) and invert that curve by R's
        Hyman spline and ``approx``.  Saturated points warn once, at the caller of
        ``predict()``.

        For other censoring types, solve
        ``h_baseline(q_i) = F⁻¹(p_i) − xbeta[i] − offset[i]`` directly via
        vectorised bisection, where ``h_baseline(y) = a(y)ᵀ theta_b`` is
        evaluated through the response basis ``a`` (so at ``log y`` for a
        ``LogBernsteinBasis``) and ``F⁻¹`` is the base-distribution quantile
        function.

        Parameters
        ----------
        probs:
            Probabilities in (0, 1).
        theta_b:
            Bernstein coefficient vector of length ``order + 1``.
        xbeta:
            Per-row linear predictor ``X @ beta`` of shape ``(len(probs),)``,
            or ``None`` for the baseline (no-covariate) case.
        offset:
            Per-row offset of shape ``(len(probs),)``, or ``None``.

        Returns
        -------
        NDArray of same length as ``probs``.
        """
        a, b = self.basis.support
        theta_b = np.asarray(theta_b, dtype=float)
        probs_arr = np.asarray(probs, dtype=np.float64)

        n_probs = len(probs_arr)
        if n_probs == 0:
            return np.empty(0, dtype=float)

        dist = _get_dist(self.base_distribution)
        shift: NDArray[np.float64] = (
            np.zeros(n_probs, dtype=np.float64)
            if xbeta is None
            else np.asarray(xbeta, dtype=np.float64)
        )
        if offset is not None:
            shift = shift + np.asarray(offset, dtype=np.float64)

        # R's qmlt() for right-censored fits (#301): F(h_0(y) + shift) on
        # R's grid from 0 to b, inverted by Hyman spline and approx.  This
        # avoids support-bracket clipping artifacts in Coxph quantiles with
        # covariate shifts.
        if self.censoring is CensoringType.RIGHT:
            out, saturated = _invert_right_censored(
                probs_arr, shift, self.basis, theta_b, dist
            )
            if saturated:
                # stacklevel 3: this method -> predict() -> predict's caller.
                warnings.warn(
                    "predict(what='quantile'): probability target lies outside "
                    "the finite R-style inversion grid at one or more points; "
                    "returning boundary-saturated quantiles.",
                    stacklevel=3,
                )
            return out

        # Bracket-clip range for h_baseline — independent of xbeta.
        z_min = float(theta_b[0]) + _BRENTQ_EPS
        z_max = float(theta_b[-1]) - _BRENTQ_EPS

        z_raw = dist.ppf(probs_arr) - shift
        _warn_quantile_saturation(
            z_raw,
            z_min,
            z_max,
            target="F⁻¹(p) − xβ",
            bracket="[θ_b[0]+ε, θ_b[-1]−ε]",
            lower_end=a,
            exponential=self.base_distribution == "exponential",
        )
        z = np.clip(z_raw, z_min, z_max)

        # h_0 through the response basis (#302): a LogBernsteinBasis maps
        # y → log y before the Bernstein polynomial.
        return _bisect_quantile(_shift_baseline_evaluator(self.basis, theta_b), z, a, b)

    def _predict_quantile_scaling(
        self,
        probs: NDArray[np.float64],
        theta_b: NDArray[np.float64],
        gamma: NDArray[np.float64],
        X_scale: NDArray[np.float64],
        xbeta: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Row-wise quantile inversion for scaled-baseline models (ADR 0002).

        For each row ``i``, solve

            h_0(q_i) · exp(0.5 · x_s,i · γ) + x_d,i · β + offset_i = F⁻¹(p_i)

        for ``q_i`` via vectorised bisection.  Equivalently,

            h_0(q_i) = (F⁻¹(p_i) − x_d,i·β − offset_i) / exp(0.5 · x_s,i · γ)
                     =: z_i,

        and ``z_i`` is bracketed by ``[θ_b[0]+ε, θ_b[-1]−ε]`` — *the same*
        bracket as the shift-only path, because the scaling factor is folded
        into ``z`` rather than into the bracket itself.  Saturation outside
        that bracket triggers the same warning text used by the shift path.

        Parameters
        ----------
        probs:
            Probabilities in ``(0, 1)``, shape ``(m,)``.
        theta_b:
            Bernstein coefficient vector, length ``order + 1``.
        gamma:
            Scaling coefficients ``γ`` of length ``q_s``.
        X_scale:
            Scaling-design matrix of shape ``(m, q_s)``.
        xbeta:
            Optional per-row linear predictor ``X · β``, shape ``(m,)``.
        offset:
            Optional per-row offset, shape ``(m,)``.

        Returns
        -------
        NDArray of shape ``(m,)`` with values in ``basis.support``.
        """
        a, b = self.basis.support
        probs_arr = np.asarray(probs, dtype=np.float64)
        m = probs_arr.shape[0]
        if m == 0:
            return np.empty(0, dtype=float)

        dist = _get_dist(self.base_distribution)
        shift: NDArray[np.float64] = (
            np.zeros(m, dtype=np.float64)
            if xbeta is None
            else np.asarray(xbeta, dtype=np.float64)
        )
        if offset is not None:
            shift = shift + np.asarray(offset, dtype=np.float64)

        # f_i = exp(0.5 · x_s,i · γ); strictly positive.  Re-scale the
        # F⁻¹(p)−xβ target into the baseline-h scale so the existing bracket
        # [θ_b[0]+ε, θ_b[-1]−ε] applies row-wise without change.
        f_scale = np.exp(0.5 * (X_scale @ gamma))
        z_min = float(theta_b[0]) + _BRENTQ_EPS
        z_max = float(theta_b[-1]) - _BRENTQ_EPS
        z_raw = (dist.ppf(probs_arr) - shift) / f_scale
        # Under the exponential link z_raw < θ_b[0] ⇔ F⁻¹(p) < h(a|x) ⇔
        # p < F(a|x): the support-atom case, same as the shift path.
        _warn_quantile_saturation(
            z_raw,
            z_min,
            z_max,
            target="(F⁻¹(p) − xβ − offset) / exp(0.5·x_s·γ)",
            bracket="[θ_b[0]+ε, θ_b[-1]−ε]",
            lower_end=a,
            exponential=self.base_distribution == "exponential",
        )
        z = np.clip(z_raw, z_min, z_max)

        # The same bisection as ``_predict_quantile``, h_0 through the
        # response basis (#302).
        return _bisect_quantile(
            _shift_baseline_evaluator(self.basis, np.asarray(theta_b, dtype=float)),
            z,
            a,
            b,
        )

    def _predict_quantile_interaction(
        self,
        probs: NDArray[np.float64],
        X: NDArray[np.float64],
        offset: NDArray[np.float64] | None = None,
        X_scale: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Row-wise quantile inversion for ``InteractionBasis`` models.

        For each row ``i``, solve ``h(q_i | x_i) = F⁻¹(probs_i) − offset_i``
        where ``h(y|x) = a(y)ᵀ Θ b(x)`` and ``F⁻¹`` is the base-distribution
        quantile.  Per-row bracket: ``[h(a, x_i) + ε, h(b, x_i) − ε]``.

        For scaled models (ADR 0003) ``h(y|x, x_s) = a(y)ᵀ Θ b(x) · f_i`` with
        ``f_i = exp(0.5 · x_s,i · γ) > 0``; the target is divided by ``f_i``
        so inversion runs against the unscaled baseline and its bracket.

        Parameters
        ----------
        probs:
            Probabilities in ``(0, 1)``, shape ``(m,)``.
        X:
            Covariate matrix, shape ``(m, ?)`` — already validated to match
            the y-length and to be 2-D by the caller.
        offset:
            Optional per-row offset added to ``h`` before inversion,
            shape ``(m,)`` or ``None``.
        X_scale:
            Scaling-design matrix of shape ``(m, q_s)`` for models fitted
            with ``scaling=``; ``None`` otherwise.

        Returns
        -------
        NDArray of shape ``(m,)`` with values in ``basis.support``.
        """
        if not isinstance(self.basis, InteractionBasis):
            raise RuntimeError(
                "_predict_quantile_interaction requires an InteractionBasis; "
                "this is an internal invariant violation."
            )
        if self.theta_ is None:
            raise RuntimeError(
                "Model parameters (theta_) are missing; fit() must run first."
            )
        a, b = self.basis.support
        probs_arr = np.asarray(probs, dtype=np.float64)
        m = probs_arr.shape[0]
        if m == 0:
            return np.empty(0, dtype=float)

        p = self.basis.n_y_params
        q = self.basis.n_x_params
        # θ = [vec_C(Θ) | γ]: only the leading p·q block reshapes to Θ.
        Theta = self.theta_[: p * q].reshape(p, q)  # (p, q)

        x_1d = self.basis._coerce_x(X)
        B_x = self.basis.x_basis.evaluate(x_1d)  # (m, q)
        # Per-row baseline-θ vector along the y-axis: theta_rows[i] = Θ · b(x_i).
        theta_rows = B_x @ Theta.T  # (m, p)

        # Endpoint values h(a, x_i) and h(b, x_i) define the per-row bracket.
        A_a = self.basis.y_basis.evaluate(np.full(1, a, dtype=float))[0]  # (p,)
        A_b = self.basis.y_basis.evaluate(np.full(1, b, dtype=float))[0]  # (p,)
        h_a = theta_rows @ A_a  # (m,)
        h_b = theta_rows @ A_b  # (m,)
        z_min = h_a + _BRENTQ_EPS
        z_max = h_b - _BRENTQ_EPS

        dist = _get_dist(self.base_distribution)
        shift: NDArray[np.float64] = (
            np.zeros(m, dtype=np.float64)
            if offset is None
            else np.asarray(offset, dtype=np.float64)
        )
        z_raw = dist.ppf(probs_arr) - shift
        if X_scale is not None:
            z_raw = z_raw / np.exp(0.5 * (X_scale @ self.theta_[p * q :]))
        # Under the exponential link z_raw < h(a, x_i) ⇔ F⁻¹(p) < h(a|x_i) ⇔
        # p < F(a|x_i): the support-atom case, same as the shift path.
        _warn_quantile_saturation(
            z_raw,
            z_min,
            z_max,
            target="F⁻¹(p) − offset (divided by exp(0.5·x_s·γ) on scaled models)",
            bracket="[h(a, x_i)+ε, h(b, x_i)−ε] (per row)",
            lower_end=a,
            exponential=self.base_distribution == "exponential",
        )
        z = np.clip(z_raw, z_min, z_max)

        # Vectorised bisection: at each midpoint evaluate the y-basis once and
        # take the row-wise inner product with the per-row baseline-θ.
        # Midpoints are used once; avoid derivatives and shared-cache retention.
        evaluate_mid = getattr(
            self.basis.y_basis, "_evaluate_uncached", self.basis.y_basis.evaluate
        )

        def h_at(mid: NDArray[np.float64]) -> NDArray[np.float64]:
            A_mid = evaluate_mid(mid)  # (m, p)
            return cast(NDArray[np.float64], np.einsum("ij,ij->i", A_mid, theta_rows))

        return _bisect_quantile(h_at, z, a, b)

    def score(
        self,
        y: NDArray[np.float64] | CensoredData,
        X: NDArray[np.float64] | None = None,
        weights: NDArray[np.float64] | None = None,
        offset: NDArray[np.float64] | None = None,
        X_scale: NDArray[np.float64] | None = None,
    ) -> float:
        """Log-likelihood at the fitted parameters (sklearn-compatible).

        Higher is better; this is NOT the negative log-likelihood.

        Parameters
        ----------
        y:
            Response observations.
        X:
            Optional covariate matrix.
        weights:
            Optional per-observation weights.
        offset:
            Optional per-observation offset added to ``h``.
        X_scale:
            Scaling-design matrix of shape ``(n, q_s)``. Required when the
            model was fitted with ``scaling=``, including on training data;
            pass the training scaling matrix to reproduce the fitted
            log-likelihood (with the same weights and offset). A 1-D array
            is accepted for a single scaling column. Must be ``None`` for
            models fitted without scaling.

        Returns
        -------
        float  (log-likelihood value)

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``y`` is not finite where it must be, as in :meth:`fit`, or
            if ``X_scale`` is missing for a scaled model, supplied for an
            unscaled model, has the wrong shape, or contains non-finite values.

        Notes
        -----
        Evaluates the sum of observation log-likelihoods, including scaling,
        censoring, weights and offsets as in :meth:`fit`.

        Examples
        --------
        >>> model = MLT(order=4, support=(0, 1), scaling=X_s).fit(y, X)
        >>> ll = model.score(y, X, X_scale=X_s)
        """
        self._check_is_fitted()
        if self.theta_ is None:
            raise RuntimeError(
                "Model parameters (theta_) are unexpectedly missing after fitting."
            )
        y_clean, X_clean = self._validate_input(y, X)
        n = int(y_clean.n) if isinstance(y_clean, CensoredData) else len(y_clean)
        weights_clean, offset_clean = _validate_weights_offset(weights, offset, n)
        X_scale_clean: NDArray[np.float64] | None = None
        if self.scaling is not None:
            if X_scale is None:
                raise ValueError(
                    "Model was fitted with scaling=; X_scale must be provided "
                    f"(shape ({n}, {self.scaling.shape[1]}))."
                )
            X_scale_clean = np.asarray(X_scale, dtype=float)
            if X_scale_clean.ndim == 1:
                X_scale_clean = X_scale_clean[:, None]
            if X_scale_clean.ndim != 2:
                raise ValueError(
                    "X_scale must be a 2-D array of shape (n, q_s); "
                    f"got shape {X_scale_clean.shape}."
                )
            if X_scale_clean.shape[0] != n:
                raise ValueError(
                    f"X_scale has {X_scale_clean.shape[0]} rows but y has {n} "
                    "observations; both must match."
                )
            if X_scale_clean.shape[1] != self.scaling.shape[1]:
                raise ValueError(
                    f"X_scale has {X_scale_clean.shape[1]} columns but the "
                    f"fitted model has q_s={self.scaling.shape[1]} scaling "
                    "coefficients."
                )
            if not np.all(np.isfinite(X_scale_clean)):
                raise ValueError("X_scale must be finite (no NaN or inf).")
        elif X_scale is not None:
            raise ValueError(
                "Model was not fitted with scaling=; X_scale must be None."
            )
        cens = CensoringType.NONE if self.censoring is None else self.censoring
        return log_likelihood(
            self.theta_,
            self.basis,
            y_clean,
            X_clean,
            cens,
            base_distribution=self.base_distribution,
            weights=weights_clean,
            offset=offset_clean,
            scaling=X_scale_clean,
        )

    _ACTIVE_CONSTRAINT_TOL: float = 1e-8

    def vcov(self, regularize: str | None = "active") -> NDArray[np.float64]:
        """Asymptotic variance–covariance matrix of :attr:`theta_`.

        Returns the inverse of the observed information matrix
        :attr:`hessian_` (Hessian of the *negative* log-likelihood at the
        MLE).  Under standard regularity conditions, this is a consistent
        estimator of the asymptotic covariance of the maximum-likelihood
        estimator.

        A *fixed coefficient*, one set through ``OptimizerConfig.lower``,
        ``upper`` or ``fixed_params``, squeezed by monotonicity between two
        equal ones (Decision 9), or forced onto one value by the pins and the
        exponential support rows (Decisions 10 and 12), is not estimated: the
        covariance conditions on it in every ``regularize`` mode, and its row
        and column are exactly zero (ADR 0010).  Each mode below then acts on
        the free block of ``H``; see Notes.

        Parameters
        ----------
        regularize : {'active', 'auglag', None}, default 'active'
            Regularization strategy for near-singular Hessians.

            * ``'active'`` — if ``H`` is singular (see Notes), recover a
              finite covariance via the *active-set-constrained* form: the
              top-left block of the inverse of the bordered KKT matrix
              ``[[H, A_aᵀ], [A_a, 0]]``, where ``A_a`` is the sub-matrix of
              rows of ``_A_ineq_`` whose KKT multiplier exceeds
              :attr:`_ACTIVE_CONSTRAINT_TOL` (see
              :meth:`_constrained_vcov_active`).  When auglag data are not
              available (SLSQP / trust-constr fits), no row binds, or the
              bordered matrix is singular too, R ``mlt::vcov.mlt``'s ridge
              fallback is used (see Notes).  This is the default because the
              Hessian can be singular at constrained MLEs, and on
              well-conditioned fits it reduces to bare ``H⁻¹`` (R
              ``mlt::vcov.mlt`` behaves the same way in the cases where
              mltpy's bare ``inv(H)`` already matches R — see
              ``tests/test_confidence.py``).
            * ``'auglag'`` — *always* return the active-set-constrained
              covariance when active monotonicity rows exist, rather than
              waiting for bare inversion to fail.  This is the ρ→∞ limit of
              the penalty form ``(H + ρ·A_aᵀA_a)⁻¹``.  R ``mlt::vcov.mlt``
              has no such branch: it is ``solve(H)``, then R's ridge (ADR
              0014).  The match with R is empirical: on the tested
              scaled-baseline Coxph fit, bare ``inv(H)`` differs from R's
              ``vcov(as.mlt(fit))`` by ~37× on the binding rows while this
              form matches at ``rtol≈1e-4``.  Unlike the earlier penalty
              implementation it does not depend on the optimiser's final
              penalty ``ρ`` (which the augmented-Lagrangian now freezes once
              feasible).  Falls back to bare ``H``, then R's ridge, when no
              constraint binds, auglag data are unavailable or the bordered
              matrix is singular.
              Opt-in because it inflates standard errors along tied rows and
              consequently widens ``confint`` / ``confband`` outputs in cases
              where mltpy's bare ``inv(H)`` already matches R.
            * ``None`` — raise ``RuntimeError`` on a singular Hessian (useful
              when you need a diagnostic failure).

        Returns
        -------
        NDArray[np.float64]
            Symmetric ``(p+q, p+q)`` matrix aligned with :attr:`theta_`, with
            zero rows and columns for fixed coefficients.

        Raises
        ------
        ValueError
            If *regularize* is not ``'active'``, ``'auglag'``, or ``None``.
        NotFittedError
            If called before :meth:`fit`.
        RuntimeError
            If the (free block of the) Hessian is singular and
            ``regularize=None``; if R's ridge fallback is singular at both
            steps ("Hessian is not invertible"); if ``hessian_`` is
            unexpectedly missing after fitting; or, in every ``regularize``
            mode, if the matrix has a strictly negative diagonal entry, where
            R ``mlt::vcov.mlt`` stops with "Hessian is not invertible" (see
            Notes). On a verified fit the message gives the minimum diagonal
            entry and ``regularize`` and cites R; on an unverified fit it
            names the verdict and reason of its final certificate. Inspect
            :attr:`hessian_` to diagnose the refusal.

        Warns
        -----
        ConvergenceWarning
            Once per call on an unverified fit (``result_.converged`` is
            ``False``), naming the verdict and reason of its final
            certificate, before any refusal. A returned matrix is unchanged.
        UserWarning
            Once per call on a Laplace fit with a positive-weight exact row,
            verified or not: the Hessian omits the ``|h|`` terms of those
            rows, so the standard errors are not valid (ADR 0014, Decision
            13). A returned matrix is unchanged. For intervals, use
            ``confint(type="profile")``.
        UserWarning
            "Hessian is not invertible, an approximation is used" when R's
            ridge fallback is returned.

        Notes
        -----
        A matrix is *singular* when R's ``solve()`` would refuse it: its
        LAPACK reciprocal condition number in the 1-norm (``dgetrf`` +
        ``dgecon``) is below machine epsilon (ADR 0014).  ``np.linalg.inv``
        alone misses such matrices: on Laplace or unconditional exponential
        exact data the log-density has no curvature, so the Hessian is
        singular along the shift of every Bernstein coefficient, yet ``inv``
        returns a meaningless inverse.

        R's ridge fallback is that of ``mlt::vcov.mlt`` 1.8.4:

        .. math::
            V = (H + \\lambda I)^{-1}, \\qquad
            \\lambda = 10^{-6}, \\text{ else } 2\\cdot 10^{-6},

        the first ``λ`` for which ``H + λI`` is not singular.  Variances along
        the singular direction are then set by ``λ``, not by the data (about
        ``1/(p·λ)`` per coefficient for a flat direction ``1/√p``), exactly as
        in R.

        **Bordered active-set form.**  Where the bordered matrix ``K`` passes
        R's ``solve()`` test, its top-left block is

        .. math::
            [K^{-1}]_{1:n,\\,1:n} = Z\\,(Z^\\top H Z)^{-1} Z^\\top,

        ``Z`` an orthonormal basis of the null space of ``A_a``: the bottom
        block row of ``K K⁻¹ = I`` puts the block's columns in that null
        space, so the block is ``Z S Zᵀ``, and the top block row, multiplied
        by ``Zᵀ`` on the left and ``Z`` on the right, gives ``ZᵀHZ · S = I``
        (ADR 0014, #252 amendment).
        When ``ZᵀHZ = C Cᵀ`` is positive definite the block is evaluated as
        ``F Fᵀ`` with ``F = Z C⁻ᵀ``, whose diagonal is a sum of squares: a
        coordinate the active rows determine (θ₀ under the exponential
        support row) gets a variance of zero or a non-negative rounding
        residue, never a negative one.  When ``ZᵀHZ`` is not positive
        definite the block is ``inv(K)[:n, :n]``.  Which form applies is
        decided as above; the factored evaluation changes only the rounding.

        **Fixed coefficients** (ADR 0010).  With ``P`` the columns of the
        identity at the free coordinates,

        .. math::
            V = P\\,(P^\\top H P)^{-1} P^\\top,

        the top-left block of the bordered KKT inverse with the pins
        ``e_jᵀθ = c_j`` as equality rows.  Substituting the pins leaves the
        same system on the free block, so each mode runs there: the
        singularity test, the active rows (restricted to the free columns;
        a row that touches only fixed coefficients constrains nothing and is
        dropped) and R's ridge ``(PᵀHP + λI)⁻¹``.  The free block equals R
        ``mlt``'s ``vcov()`` with ``fixed =``, which covers the free
        coefficients only; the zero rows keep the shape aligned with
        :attr:`theta_`, an intentional difference from R.

        **R's refusal** (ADR 0014, Decision 8).  After the sequence above and
        the embedding of fixed coefficients, ``vcov()`` raises if any diagonal
        entry of the whole matrix is strictly negative, as R
        ``mlt::vcov.mlt`` stops with "Hessian is not invertible".  There is
        no tolerance and no eigenvalue test: like R, an indefinite matrix with
        a non-negative diagonal is returned.  The exactly zero rows of fixed
        coefficients pass.  :meth:`standard_errors`, Wald :meth:`confint`,
        :meth:`sandwich_vcov`, :meth:`sandwich_se`, :meth:`wald_test` and
        :meth:`confband` all build on this matrix and inherit the refusal;
        :attr:`hessian_` stays available, as ``Hessian()`` does in R.
        Profile :meth:`confint` does not inherit it (Decision 11): a
        likelihood-ratio interval needs no covariance.
        """
        self._check_is_fitted()
        self._warn_if_unverified("vcov")
        self._warn_if_laplace_kink_fit("vcov")
        return self._vcov(regularize)

    def _vcov(
        self, regularize: str | None, *, refuse_ridge: bool = False
    ) -> NDArray[np.float64]:
        """:meth:`vcov` without the per-call fit warnings, for internal callers.

        The single path every covariance consumer takes, so each inherits R's
        refusal (ADR 0014, Decision 8): a strictly negative diagonal entry
        anywhere in the returned matrix raises :class:`_VcovRefusedError`, a
        ``RuntimeError``.  Where the matrix is R's ridge ``inv(H + λ·I)``
        (Decision 2) this emits R's warning, or, with ``refuse_ridge=True``,
        raises :class:`_VcovRidgedError` instead of warning; that is for the
        profile bracket seed, which does not use a ridged covariance
        (Decision 12).
        """
        V, ridge_message = self._vcov_matrix(regularize)
        if ridge_message is not None:
            if refuse_ridge:
                raise _VcovRidgedError(ridge_message)
            # _vcov ← vcov ← caller
            warnings.warn(ridge_message, UserWarning, stacklevel=3)
        diag = np.diag(V)
        if np.any(diag < 0.0):
            raise _VcovRefusedError(
                self._non_pd_message(regularize, float(np.min(diag)))
            )
        return V

    def _vcov_matrix(
        self, regularize: str | None
    ) -> tuple[NDArray[np.float64], str | None]:
        """The ADR 0014 sequence and ADR 0010 embedding, before R's refusal.

        Returns the matrix and, where it is R's ridge, R's warning for it
        (``None`` otherwise).  Only :meth:`_vcov` calls this; every consumer
        goes through :meth:`_vcov` so that none can skip the refusal.
        """
        self._check_is_fitted()
        if self.hessian_ is None:
            raise RuntimeError(
                "hessian_ is unexpectedly missing after fitting. "
                "Please call fit(y) again."
            )
        if regularize not in ("active", "auglag", None):
            raise ValueError(
                f"regularize must be 'active', 'auglag', or None, got {regularize!r}"
            )

        H = self.hessian_
        fixed = self._fixed_idx_
        if fixed is None or fixed.size == 0:
            return self._vcov_of(H, self._A_ineq_, regularize)
        # ADR 0010: condition on the fixed coefficients, V = P (Pᵀ H P)⁻¹ Pᵀ
        # with P selecting the free coordinates.  Substituting the pins
        # x_F = 0 into the bordered KKT system with pin rows e_jᵀ leaves the
        # same system on the free block, with each active row restricted to
        # the free columns, so every mode runs on that block and is embedded
        # with exactly zero fixed rows and columns.
        n = H.shape[0]
        free = np.setdiff1d(np.arange(n), fixed)
        V = np.zeros((n, n), dtype=np.float64)
        ridge_message: str | None = None
        if free.size:
            A_free = None if self._A_ineq_ is None else self._A_ineq_[:, free]
            V[np.ix_(free, free)], ridge_message = self._vcov_of(
                H[np.ix_(free, free)], A_free, regularize
            )
        return V, ridge_message

    def _vcov_of(
        self,
        H: NDArray[np.float64],
        A_ineq: NDArray[np.float64] | None,
        regularize: str | None,
    ) -> tuple[NDArray[np.float64], str | None]:
        """Covariance from a Hessian and its inequality rows, per mode.

        ``H`` and ``A_ineq`` are the full problem's, or their free block and
        free columns on a fit with fixed coefficients (ADR 0010).  Returns the
        matrix and R's ridge warning where it is R's ridge, else ``None``.
        """
        # 'auglag': pre-augment unconditionally when active constraints exist.
        # The other two modes go through bare inv first.
        if regularize == "auglag":
            V_constrained = self._constrained_vcov_active(H, A_ineq)
            if V_constrained is not None:
                return V_constrained, None
            # No binding constraint, no auglag artefacts, or a singular
            # bordered matrix: R mlt::vcov.mlt (ADR 0014).
            if _solve_rcond(H) >= _MACHINE_EPS:
                return cast(NDArray[np.float64], np.linalg.inv(H)), None
            return _vcov_mlt_ridge(H)

        # ADR 0014: "singular" is R's solve() test, not an exactly zero pivot;
        # np.linalg.inv returns a meaningless inverse for, e.g., the Laplace
        # exact-data Hessian (reciprocal condition number ~1e-17).
        rcond = _solve_rcond(H)
        if rcond >= _MACHINE_EPS:
            return cast(NDArray[np.float64], np.linalg.inv(H)), None
        if regularize is None:
            raise RuntimeError(
                "vcov() could not be computed: the Hessian matrix is singular "
                f"(reciprocal condition number {rcond:.3g} below machine "
                f"epsilon {_MACHINE_EPS:.3g}, the test of R's solve()).  "
                "Possible causes: active monotonicity constraint at the MLE, "
                "basis order too high relative to sample size, collinear "
                "covariates, or a base distribution without curvature on exact "
                "data (Laplace).  Pass regularize='active' (active-set, then "
                "R's ridge fallback) or 'auglag' (unconditional augmentation) "
                "to recover a finite vcov."
            )

        # regularize='active' fallback: recover a finite covariance via the
        # active-set-constrained (bordered KKT) form, else R's ridge.
        V_constrained = self._constrained_vcov_active(H, A_ineq)
        if V_constrained is not None:
            return V_constrained, None
        return _vcov_mlt_ridge(H)

    def _constrained_vcov_active(
        self, H: NDArray[np.float64], A_ineq: NDArray[np.float64] | None
    ) -> NDArray[np.float64] | None:
        """Constrained covariance under the active monotonicity constraints.

        Returns the covariance of the constrained MLE, shaped like ``H`` —
        the top-left block of the inverse of the bordered KKT matrix

        .. math::
            K = \\begin{bmatrix} H & A_a^\\top \\\\ A_a & 0 \\end{bmatrix},

        where ``A_a`` collects the rows of ``A_ineq`` (``_A_ineq_``, or its
        free columns on a fit with fixed coefficients) whose KKT multiplier
        (``result_.mu_ineq / W``) exceeds :attr:`_ACTIVE_CONSTRAINT_TOL`.  An
        active row with no non-zero left, one that touches only fixed
        coefficients, constrains nothing once the pins hold and is dropped
        (ADR 0010).  For a
        non-singular ``H`` this equals the standard projection
        ``H⁻¹ − H⁻¹A_aᵀ(A_a H⁻¹A_aᵀ)⁻¹A_a H⁻¹``; it is the ρ→∞ limit of the
        penalty form ``(H + ρ·A_aᵀA_a)⁻¹`` and matches R ``mlt::vcov.mlt`` on
        binding rows (where pinned coefficients share identical covariance
        rows).  Crucially it is *independent* of the optimiser's final penalty
        ``ρ`` — the earlier penalty form silently depended on ``rho_final``
        being driven very large, which is no longer the case now that the
        augmented-Lagrangian freezes ρ once feasible.

        Where ``K`` passes R's ``solve()`` test, its block is

        .. math::
            [K^{-1}]_{1:n,\\,1:n} = Z\\,(Z^\\top H Z)^{-1} Z^\\top,

        with ``Z`` an orthonormal basis of the null space of ``A_a`` (proof in
        :func:`_bordered_vcov` and ADR 0014, #252 amendment).  It is evaluated
        in that factored form: ``F Fᵀ`` with ``F = Z C⁻ᵀ`` when
        ``ZᵀHZ = C Cᵀ`` is positive definite, so a variance that is exactly
        zero (θ₀ held by the exponential support row) cannot round negative;
        ``inv(K)[:n, :n]`` when ``ZᵀHZ`` is not positive definite.

        Returns ``None`` when the auglag active-set metadata is unavailable
        (SLSQP / trust-constr fits), no constraint binds, or R's ``solve()``
        test refuses the bordered matrix (a singular direction of ``H`` that
        the active rows do not remove, as on Laplace exact data), so the
        caller can fall back to bare ``H⁻¹`` or R's ridge (ADR 0014).
        """
        if (
            A_ineq is None
            or self.result_ is None
            or self.result_.mu_ineq is None
            or self.n_obs_ is None
        ):
            return None
        W = (
            float(self.n_obs_)
            if self._weights_train_ is None
            else float(np.sum(self._weights_train_))
        )
        active_mask = self.result_.mu_ineq / W > self._ACTIVE_CONSTRAINT_TOL
        if not np.any(active_mask):
            return None
        A_active = A_ineq[active_mask, :]
        # A row restricted away by fixed coefficients (ADR 0010) is zero; on a
        # fit without them every row has a non-zero and none is dropped.
        A_active = A_active[np.any(A_active != 0.0, axis=1)]
        if A_active.shape[0] == 0:
            return None
        # ADR 0014: a K that R's solve() test refuses leaves a singular
        # direction the active rows do not remove; the caller then uses R's
        # ridge.  Where K passes, its block is evaluated in factored form
        # (Decisions 9 and 10).
        return _bordered_vcov(H, A_active)

    def estfun(self) -> NDArray[np.float64]:
        """Per-observation score contributions, ``(n, p+q)``.

        Equivalent to R's ``sandwich::estfun(mlt_fit)``: row ``i`` is
        ``∂ℓ_i/∂θ`` evaluated at :attr:`theta_`.  At the MLE the column sums
        are zero up to optimiser tolerance.

        Returns
        -------
        NDArray[np.float64]
            Matrix of shape ``(n_obs_, p+q)``.  Computed eagerly in
            :meth:`fit` and cached; subsequent mutations of the original
            ``y``/``X`` cannot affect the returned matrix.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        RuntimeError
            If the cached score matrix is unexpectedly missing after
            fitting (e.g. a prior ``fit()`` call failed partway through).
        """
        self._check_is_fitted()
        if self._estfun_cache_ is None:
            raise RuntimeError(
                "_estfun_cache_ is unexpectedly missing after fitting. "
                "Please call fit(y) again."
            )
        return self._estfun_cache_

    # R/sandwich-style alias.  Kept as a method (not a bare attribute) so it
    # dispatches on subclass overrides if any.
    def score_contributions(self) -> NDArray[np.float64]:
        """Alias for :meth:`estfun`.  See that method for details."""
        return self.estfun()

    def residuals(
        self,
        type: Literal["score", "cox-snell", "deviance"] = "score",
    ) -> NDArray[np.float64]:
        """Per-observation residuals for model diagnostics.

        Computed at the training data passed to :meth:`fit`.  Mirrors R
        ``mlt::residuals`` for ``type="score"``; the Cox-Snell and deviance
        forms are derived from the fitted survivor function.  Supported on
        every shift-basis model: a :class:`~mltpy.basis.BernsteinBasis`, or
        the log-time :class:`~mltpy.basis.LogBernsteinBasis` of
        :class:`~mltpy.tram.Survreg`.

        Parameters
        ----------
        type:
            Which residual to compute.

            * ``"score"`` (default) — score residual w.r.t. an artificial
              intercept added to ``h(y|x)``: for exact ``-ψ(h_i)``; for
              right-censored ``f(h)/S(h)``; for left-censored
              ``-f(h)/F(h)``; for interval
              ``-(f(h_b) - f(h_a)) / (F(h_b) - F(h_a))``.  Sign matches R
              ``mlt::residuals`` (the negative of the positive-log-likelihood
              score).  At the MLE the sum is zero up to optimiser tolerance.
            * ``"cox-snell"`` — ``r_i = -log S(y_i|x_i)``.  Under a correctly
              specified model these are approximately ``Exp(1)``.  For
              censored observations ``y_i`` is the censoring threshold
              (``lower`` for right-censored, ``upper`` for left-censored,
              the midpoint for interval-censored); the resulting residuals
              for those observations are themselves censored ``Exp(1)``
              variates.
            * ``"deviance"`` — ``sign(r_i - 1) · sqrt(2·|r_i - log(r_i) - 1|)``
              where ``r_i`` is the Cox-Snell residual.  Under a correctly
              specified model these are approximately standard normal.

        Returns
        -------
        NDArray[np.float64]
            Vector of length :attr:`n_obs_`.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``type`` is not one of the supported residual kinds.
        NotImplementedError
            If the model uses an :class:`~mltpy.basis.InteractionBasis`.

        Notes
        -----
        - ``type="score"`` matches R ``mlt::residuals(mlt_fit)`` exactly,
          element-wise to ``rtol=1e-6``.
        - ``type="cox-snell"`` uses the same evaluation point convention as
          R's ``-log(predict(mlt_fit, type = "survivor"))``.
        - ``r_i`` is clipped at ``np.finfo(float).tiny`` before
          ``log(r_i)`` in the deviance formula to avoid ``-inf``.
        """
        self._check_is_fitted()
        if isinstance(self.basis, InteractionBasis):
            raise NotImplementedError(
                "residuals() is not supported for InteractionBasis models."
            )
        if type not in {"score", "cox-snell", "deviance"}:
            raise ValueError(
                f"type={type!r} is invalid. Allowed: 'score', 'cox-snell', 'deviance'."
            )
        if self.theta_ is None or self._y_train_ is None:
            raise RuntimeError(
                "Training data is unexpectedly missing after fitting. "
                "Please call fit(y) again."
            )

        if type == "score":
            # R's ``mlt::residuals`` returns the negative of the
            # positive-log-likelihood intercept score (so the residual is
            # interpretable as ``∂(-ℓ_i)/∂α``).  Negate to match.
            # Under scaling (ADR 0002) the hypothetical intercept α is
            # added to the *final* h (post-scaling, post-shift), so the
            # closed-form score formulas apply unchanged once h is
            # evaluated at the scaled value h_0(y)·exp(0.5·X_s·γ)+Xβ.
            # InteractionBasis was refused above.  Survreg's LogBernsteinBasis
            # (typed as BernsteinBasis there) is not a subclass, but the
            # intercept-score helpers use only ``evaluate`` and ``order``,
            # which it provides (#291).  No isinstance narrowing here.
            cens_r = CensoringType.NONE if self.censoring is None else self.censoring
            return -_intercept_score(
                self.theta_,
                self.basis,
                self._y_train_,
                self._X_train_,
                cens_r,
                base_distribution=self.base_distribution,
                weights=self._weights_train_,
                offset=self._offset_train_,
                scaling=self.scaling,
            )

        # Cox-Snell / deviance: evaluate -log S(y|x) at a single point per
        # observation.  Pick the point per censoring status of each row.
        y_eval = self._cox_snell_eval_points()
        # Parameter layout: theta_ = [theta_b (p) | beta (q_d, shift) |
        # gamma (q_s, scaling)].  Split exactly as predict()/transform() do so
        # the scaling block is honoured rather than mis-read as shift
        # coefficients (ADR 0002).
        theta_b, beta_fit, gamma_fit, _, _, _ = self._split_fitted_theta()
        B = self.basis.evaluate(y_eval)
        h = B @ theta_b
        # Scaling factor f_i = exp(0.5 · x_s,i · γ); same convention as
        # transform() and likelihood._ll_none.  Applies to h_0 before the
        # shift and offset are added.
        if gamma_fit is not None and self.scaling is not None:
            h = h * np.exp(0.5 * (self.scaling @ gamma_fit))
        if beta_fit is not None and self._X_train_ is not None:
            h = h + self._X_train_ @ beta_fit
        if self._offset_train_ is not None:
            h = h + self._offset_train_
        dist = _get_dist(self.base_distribution)
        r = -dist.logsf(h)

        if type == "cox-snell":
            return r

        # deviance
        r_safe = np.clip(r, np.finfo(float).tiny, None)
        sign = np.sign(r - 1.0)
        return cast(
            NDArray[np.float64],
            sign * np.sqrt(2.0 * np.abs(r - np.log(r_safe) - 1.0)),
        )

    def _cox_snell_eval_points(self) -> NDArray[np.float64]:
        """Per-observation evaluation point for ``-log S`` residuals.

        Exact obs: the observed value.  Right-censored: ``lower`` (censoring
        time).  Left-censored: ``upper`` (censoring time).  Interval-censored:
        midpoint of ``[lower, upper]``.
        """
        y = self._y_train_
        if isinstance(y, np.ndarray):
            return y
        if not isinstance(y, CensoredData):
            raise RuntimeError(
                f"Unexpected stored training response type: {type(y).__name__!r}."
            )
        out = np.empty(y.n, dtype=np.float64)
        mask_e = y.is_exact_mask
        out[mask_e] = y.exact[mask_e]
        mask_r = y.is_right_censored_mask
        out[mask_r] = y.lower[mask_r]
        mask_l = y.is_left_censored_mask
        out[mask_l] = y.upper[mask_l]
        mask_i = y.is_interval_censored_mask
        out[mask_i] = 0.5 * (y.lower[mask_i] + y.upper[mask_i])
        return out

    def standard_errors(self, regularize: str | None = "active") -> NDArray[np.float64]:
        """Vector of asymptotic standard errors for :attr:`theta_`.

        Computed as ``sqrt(diag(vcov(regularize=regularize)))``.  Length
        equals ``len(theta_)``.  A fixed coefficient (``OptimizerConfig``
        ``lower``, ``upper`` or ``fixed_params``) is not estimated and gets
        ``0.0`` (ADR 0010); R ``mlt`` omits it.

        Parameters
        ----------
        regularize : {'active', 'auglag', None}, default 'active'
            Passed directly to :meth:`vcov`.  See that method's documentation
            for details.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        RuntimeError
            Propagated from :meth:`vcov` if the Hessian is singular and
            ``regularize=None``, or where :meth:`vcov` refuses a negative
            diagonal entry (R's rule, ADR 0014, Decision 8). On a verified
            fit the latter message gives the minimum diagonal entry and
            ``regularize``, states that :attr:`theta_` is held by its active
            constraints rather than by curvature, and that R
            ``mlt::vcov.mlt`` refuses such a Hessian too ("Hessian is not
            invertible"; ADR 0014). On an unverified fit it names the
            verdict and reason of its final certificate.

        Warns
        -----
        ConvergenceWarning
            Once per call on an unverified fit (``result_.converged`` is
            ``False``), naming the verdict and reason of its final
            certificate. The returned values are unchanged.
        UserWarning
            Once per call on a Laplace fit with a positive-weight exact row,
            verified or not: the Hessian omits the ``|h|`` terms of those
            rows, so the standard errors are not valid (ADR 0014, Decision
            13). The returned values are unchanged.
        """
        self._check_is_fitted()
        self._warn_if_unverified("standard_errors")
        self._warn_if_laplace_kink_fit("standard_errors")
        return self._standard_errors(regularize)

    def _standard_errors(self, regularize: str | None) -> NDArray[np.float64]:
        """:meth:`standard_errors` without the per-call fit warnings.

        :meth:`_vcov` has refused any negative diagonal entry, so the square
        root is real.
        """
        return cast(NDArray[np.float64], np.sqrt(np.diag(self._vcov(regularize))))

    def _is_verified(self) -> bool:
        """Whether :attr:`theta_` passed the library gate (``converged``)."""
        return self.result_ is not None and self.result_.converged

    def _has_active_constraints(self) -> bool:
        """Whether the final certificate finds an active inequality row.

        Reads the gate's active set at each activity threshold (ADR 0015);
        a certificate without one, such as a fully pinned point, has none.
        """
        evidence = None if self.result_ is None else self.result_.verification
        if not evidence:
            return False
        per_threshold = evidence.get("per_threshold") or {}
        return any(
            np.size(gate.get("active", ())) > 0 for gate in per_threshold.values()
        )

    def _non_pd_message(self, regularize: str | None, minimum: float) -> str:
        """R's refusal of a covariance with a negative diagonal entry.

        Verified fits get :meth:`_verified_non_pd_message` (ADR 0014, Decision
        6); any other fit names the verdict and reason of its certificate.
        """
        if self._is_verified():
            return self._verified_non_pd_message(regularize, minimum)
        msg = (
            "vcov() contains negative diagonal entries — the Hessian "
            "matrix is not positive definite.  The model may not be "
            "identified or the optimisation may have stalled at a "
            "saddle point."
        )
        detail = self._unverified_detail()
        if detail is not None:
            msg += (
                f"  theta_ is an unverified fit ({detail}), so it need not "
                "be a maximum."
            )
        return msg

    def _verified_non_pd_message(self, regularize: str | None, minimum: float) -> str:
        """The negative-diagonal refusal on a verified fit (ADR 0014, Decision 6).

        R ``mlt::vcov.mlt`` stops with "Hessian is not invertible" whenever the
        inverse has a negative diagonal entry. With active rows the verified
        point is held by them, not by curvature; without one the first-order
        gates cannot exclude a saddle point, and the message says so.
        """
        msg = (
            f"vcov(regularize={regularize!r}) has negative diagonal entries "
            f"(minimum {minimum:.6g}): the Hessian at theta_ is not positive "
            "definite, so theta_ has no standard errors. Expected a positive "
            "definite Hessian. "
        )
        if self._has_active_constraints():
            msg += (
                "theta_ is a verified constrained optimum, held there by its "
                "active constraints rather than by curvature. "
            )
        else:
            msg += (
                "theta_ passes the first-order gates (verdict 'verified') with "
                "no active constraint, so they cannot rule out a saddle point. "
            )
        return msg + (
            "R mlt::vcov.mlt refuses such a Hessian too: it stops with "
            '"Hessian is not invertible" when the inverse has a negative '
            "diagonal entry."
        )

    def sandwich_vcov(self, regularize: str | None = "active") -> NDArray[np.float64]:
        """Sandwich (robust) variance–covariance matrix of :attr:`theta_`.

        Computes the HC0 sandwich estimator

        .. math::
            V_{\\text{sand}} = B M B,
            \\quad B = \\mathrm{vcov}(\\mathrm{regularize}),
            \\quad M = \\sum_i s_i s_i^\\top,

        where :math:`B` is the *bread* — the inverse observed information
        computed by :meth:`vcov` — and :math:`s_i` is the per-observation
        score (row :math:`i` of :meth:`estfun`).

        The ``regularize`` parameter is forwarded to :meth:`vcov`, so the
        bread inherits the same penalty-augmented Hessian recovery as
        ``vcov(regularize='active')`` (the default).

        Parameters
        ----------
        regularize : {'active', None}, default 'active'
            Passed directly to :meth:`vcov`.  See that method's documentation
            for details.

        Returns
        -------
        NDArray[np.float64]
            Symmetric ``(p+q, p+q)`` matrix.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If *regularize* is not ``'active'`` or ``None``.
        RuntimeError
            If the Hessian is singular and ``regularize=None``, or where
            :meth:`vcov` refuses the bread for a negative diagonal entry
            (R's rule, ADR 0014, Decision 8), with :meth:`vcov`'s message.
            R refuses there too: ``bread.mlt`` is ``vcov()`` times ``n``.

        Warns
        -----
        ConvergenceWarning
            Once per call on an unverified fit (``result_.converged`` is
            ``False``), naming the verdict and reason of its final
            certificate. The returned matrix is unchanged.
        UserWarning
            Once per call on a Laplace fit with a positive-weight exact row,
            verified or not: the Hessian omits the ``|h|`` terms of those
            rows, so the standard errors are not valid (ADR 0014, Decision
            13). The returned matrix is unchanged.
        """
        self._check_is_fitted()
        self._warn_if_unverified("sandwich_vcov")
        self._warn_if_laplace_kink_fit("sandwich_vcov")
        return self._sandwich_vcov(regularize)

    def _sandwich_vcov(self, regularize: str | None) -> NDArray[np.float64]:
        """:meth:`sandwich_vcov` without the per-call fit warnings."""
        self._check_is_fitted()
        bread = self._vcov(regularize)
        ef = self.estfun()
        meat = ef.T @ ef
        return bread @ meat @ bread

    def sandwich_se(self, regularize: str | None = "active") -> NDArray[np.float64]:
        """Sandwich (robust) standard errors for :attr:`theta_`.

        Computed as ``sqrt(diag(sandwich_vcov(regularize=regularize)))``.

        Parameters
        ----------
        regularize : {'active', None}, default 'active'
            Passed directly to :meth:`sandwich_vcov`.  See :meth:`vcov` for
            details.

        Returns
        -------
        NDArray[np.float64]
            Vector of length ``len(theta_)``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        RuntimeError
            Propagated from :meth:`sandwich_vcov` on singular Hessians or
            where :meth:`vcov` refuses the bread for a negative diagonal
            entry (R's rule, ADR 0014, Decision 8), with :meth:`vcov`'s
            message; or if the sandwich variance matrix of a bread that
            passes has negative diagonal entries. That
            matrix is positive semidefinite in exact arithmetic, so on a
            verified fit the message attributes them to rounding in the
            bread; on an unverified fit it names the verdict and reason of
            its final certificate.

        Warns
        -----
        ConvergenceWarning
            Once per call on an unverified fit (``result_.converged`` is
            ``False``), naming the verdict and reason of its final
            certificate. The returned values are unchanged.
        UserWarning
            Once per call on a Laplace fit with a positive-weight exact row,
            verified or not: the Hessian omits the ``|h|`` terms of those
            rows, so the standard errors are not valid (ADR 0014, Decision
            13). The returned values are unchanged.
        """
        self._check_is_fitted()
        self._warn_if_unverified("sandwich_se")
        self._warn_if_laplace_kink_fit("sandwich_se")
        diag = np.diag(self._sandwich_vcov(regularize))
        if np.any(diag < 0):
            msg = (
                f"sandwich_vcov(regularize={regularize!r}) contains negative "
                f"diagonal entries (minimum {float(np.min(diag)):.6g}) — the "
                "sandwich matrix is not positive semidefinite. Expected "
                "nonnegative variances."
            )
            if self._is_verified():
                msg += (
                    "  theta_ is a verified fit. B M B is positive semidefinite "
                    "in exact arithmetic for the symmetric bread B = "
                    f"vcov(regularize={regularize!r}), so these entries are "
                    "rounding error from an ill-conditioned bread."
                )
            else:
                detail = self._unverified_detail()
                if detail is not None:
                    msg += (
                        f"  theta_ is an unverified fit ({detail}), so it need "
                        "not be a maximum."
                    )
            raise RuntimeError(msg)
        return cast(NDArray[np.float64], np.sqrt(diag))

    def wald_test(
        self,
        R: NDArray[np.float64],
        r: NDArray[np.float64] | None = None,
        vcov: Literal["information", "sandwich"] = "information",
        regularize: str | None = "active",
    ) -> "WaldTestResult":
        """Wald test for linear restrictions ``Rθ = r``.

        Computes the chi-squared Wald statistic

        .. math::
            W = (R\\hat\\theta - r)^\\top
                \\bigl[R\\,V\\,R^\\top\\bigr]^{-1}
                (R\\hat\\theta - r)
            \\;\\sim\\; \\chi^2(k),

        where :math:`k` is the number of rows in :math:`R` and :math:`V` is
        either the inverse-information :meth:`vcov` or the sandwich estimator
        :meth:`sandwich_vcov`.

        Both covariances condition on the fixed coefficients (ADR 0010), so
        a row that mixes free and fixed coefficients tests the free part
        against its own variance; a row whose non-zeros all fall on fixed
        coefficients states a hypothesis about constants and is refused.

        Parameters
        ----------
        R : NDArray[np.float64]
            Contrast matrix of shape ``(k, p+q)``.  Each row encodes one
            linear restriction on :attr:`theta_` and must have a non-zero on
            at least one free coefficient.
        r : NDArray[np.float64] | None
            Null-hypothesis value vector of length ``k``.  Defaults to the
            zero vector (i.e. ``Rθ = 0``).
        vcov : ``"information"`` | ``"sandwich"``
            Which variance–covariance matrix to use.  ``"information"`` (the
            default) uses the observed Fisher information :meth:`vcov`;
            ``"sandwich"`` uses the HC0 sandwich estimator
            :meth:`sandwich_vcov`.
        regularize : str | None
            Passed directly to :meth:`vcov` (or :meth:`sandwich_vcov`).  See
            :meth:`vcov` for the accepted values and their effect.  Default
            ``"active"`` applies penalty-augmented Hessian recovery when
            inversion fails.

        Returns
        -------
        WaldTestResult
            Dataclass with fields ``statistic``, ``df``, ``p_value``, and
            ``vcov_type``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``R`` does not have ``len(theta_)`` columns, ``r`` has the
            wrong length, or a row of ``R`` restricts only fixed coefficients
            (``OptimizerConfig`` ``lower``, ``upper`` or ``fixed_params``);
            the message names the row and those coefficients.
        RuntimeError
            If ``R V R^T`` is singular (the restriction is degenerate or
            collinear), or where :meth:`vcov` refuses ``V`` (or the bread of
            the sandwich) for a negative diagonal entry (R's rule, ADR 0014,
            Decision 8), with :meth:`vcov`'s message.

        Warns
        -----
        ConvergenceWarning
            Once per call on an unverified fit (``result_.converged`` is
            ``False``), naming the verdict and reason of its final
            certificate. The returned result is unchanged.
        UserWarning
            Once per call on a Laplace fit with a positive-weight exact row,
            verified or not: the Hessian omits the ``|h|`` terms of those
            rows, so the standard errors are not valid (ADR 0014, Decision
            13). The returned result is unchanged.
        """
        self._check_is_fitted()
        if self.theta_ is None:
            raise RuntimeError(
                "Model parameters (theta_) are unexpectedly missing after fitting."
            )
        R = np.atleast_2d(np.asarray(R, dtype=np.float64))
        k, p = R.shape
        if p != self.theta_.size:
            raise ValueError(
                f"R has {p} columns but model has {self.theta_.size} parameters."
            )
        if r is None:
            r_vec = np.zeros(k, dtype=np.float64)
        else:
            r_vec = np.asarray(r, dtype=np.float64).ravel()
            if r_vec.size != k:
                raise ValueError(f"r has {r_vec.size} elements but R has {k} rows.")
        self._check_restrictions_on_free(R)
        self._warn_if_unverified("wald_test")
        self._warn_if_laplace_kink_fit("wald_test")
        if vcov == "information":
            V = self._vcov(regularize)
        else:
            V = self._sandwich_vcov(regularize)
        diff = R @ self.theta_ - r_vec
        RVR = R @ V @ R.T
        try:
            RVR_inv = np.linalg.inv(RVR)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                "wald_test(): R V R^T is singular — the restrictions may be "
                "collinear or the model is not identified."
            ) from exc
        W = float(diff @ RVR_inv @ diff)
        p_value = float(chi2.sf(W, df=k))
        return WaldTestResult(statistic=W, df=k, p_value=p_value, vcov_type=vcov)

    def _check_restrictions_on_free(self, R: NDArray[np.float64]) -> None:
        """Reject a restriction row whose non-zeros all fall on fixed coefficients.

        A fixed coefficient is a constant (ADR 0010), so such a row states a
        hypothesis about constants, which is not testable.  Rows that mix
        free and fixed coefficients are valid tests; an all-zero row is left
        to the singular ``R V Rᵀ`` check.

        Raises
        ------
        ValueError
            Naming the first such row and its coefficients.
        """
        fixed = self._fixed_idx_
        if fixed is None or fixed.size == 0:
            return
        is_fixed = np.zeros(R.shape[1], dtype=bool)
        is_fixed[fixed] = True
        for i, row in enumerate(R):
            nonzero = np.flatnonzero(row)
            if nonzero.size and np.all(is_fixed[nonzero]):
                names = ", ".join(f"theta[{int(j)}]" for j in nonzero)
                raise ValueError(
                    f"wald_test(): row {i} of R restricts only fixed "
                    f"coefficients ({names}), which are set through "
                    "OptimizerConfig.lower / upper / fixed_params and not "
                    "estimated, so the hypothesis is not testable. Expected "
                    "every row of R to have a non-zero on a free coefficient."
                )

    def confint(
        self,
        level: float = 0.95,
        parm: Sequence[int] | None = None,
        type: Literal["wald", "profile"] = "wald",
    ) -> NDArray[np.float64]:
        """Confidence intervals for :attr:`theta_`.

        Two interval types are supported:

        * ``type="wald"`` (default) — symmetric normal-approximation
          interval

          .. math::
              \\hat\\theta_j \\pm z_{1-\\alpha/2}\\,\\sqrt{V_{jj}},

          where :math:`V = \\mathrm{vcov}()` is the inverse observed
          information matrix and :math:`z_{1-\\alpha/2}` is the standard
          normal quantile for confidence ``level`` :math:`= 1-\\alpha`.
          Matches R ``confint.default(mlt_fit, level=level)``.

        * ``type="profile"`` — profile-likelihood interval obtained by
          inverting the :math:`\\chi^2_1` likelihood-ratio test.  For each
          requested parameter index :math:`j` we solve

          .. math::
              2\\,(\\hat\\ell - \\ell_p(v)) = \\chi^2_{1,1-\\alpha},

          where :math:`\\ell_p(v)` is the maximised log-likelihood with
          :math:`\\theta_j` pinned to :math:`v` and the remaining
          parameters re-optimised under the model constraints.  Each
          parameter costs roughly ten constrained refits, so always pass
          ``parm=`` to restrict the work on larger models.

          Each refit keeps the fit's fixed coefficients (``lower``,
          ``upper`` and ``fixed_params``) and adds the pin
          :math:`\\theta_j = v`.  It starts from :attr:`theta_` with entry
          :math:`j` set to :math:`v` (projected onto the monotone, pinned
          parameter space when the pin breaks a constraint row) and runs no
          multistart, so
          :math:`\\ell_p(v)` and the interval endpoints are *local*: they
          describe the basin of the fitted MLE, not a global profile.  A
          refit is used only if it has a finite log-likelihood and passes
          the same feasibility and first-order gate as a fit
          (``converged=True``), with the pin
          :math:`\\theta_j = v` as an equality constraint, on every solver.
          A missing or inconclusive certificate is a failure.

          Two failure modes can occur per parameter: (i) the adaptive
          bracket fails to span a sign change although every refit
          succeeds, or (ii) an "inner-fit failure": the endpoint rests on a
          pinned refit that is unverified or has no usable candidate,
          including a pin the refit could not honour and a refit whose
          optimiser raises :class:`RuntimeError` because no attempt is
          finite and feasible.  A refit that fails at a *bracket* point,
          often because :math:`3\\,s_j` is far beyond the endpoint, does not
          end the search: it bisects between that point and the last one
          below the critical value (ADR 0019, Decisions 5–9), so an endpoint
          is returned, without a warning, only where every failed refit lies
          beyond it.  The side is an inner-fit failure if the refit at
          :math:`\\hat\\theta_j` fails, if one fails between two bracket
          ends, or if the retreat finds no point above the critical value
          within the bracket budget, as on a flat side of a truncated fit.
          Two more are inner-fit failures on a
          likelihood with several local maxima, such as a truncated fit's
          (ADR 0019): the refit at :math:`\\hat\\theta_j` falls short of
          :math:`\\hat\\ell` by more than :math:`10^{-4}` nats per unit of
          total weight, or the profile jumps over the critical value, since
          refits on the two sides of the jump reach different maxima and it
          is not an endpoint.  A jump of the likelihood ratio by at most 0.1
          at the endpoint, or one before it, is not detected: the endpoint
          is then local, and lies too close to :math:`\\hat\\theta_j` for the
          interval over all maxima, sometimes by much on small, heavily
          truncated samples.  When ``parm is None`` (you asked for every
          parameter) each failure emits a :class:`ConvergenceWarning`
          naming the parameter and writes ``±np.inf`` (bracket) or
          ``np.nan`` (inner fit) to that row, so one un-identified
          parameter does not abort the whole call.  When ``parm`` is an
          explicit sequence the same failures raise :class:`RuntimeError`
          naming the parameter and side, so you can debug the request; a
          refit with no usable candidate is chained from the optimiser's
          error (``__cause__``).  A refit that cannot succeed is expensive,
          because every failure retry runs its full budget: one pin has taken
          up to 350 s with ``solver="auglag"``, and a retreat can meet
          several.  ``OptimizerConfig(max_restarts=...)`` bounds the retries.

          A verified refit whose log-likelihood exceeds :math:`\\hat\\ell`
          by more than :math:`10^{-4}` nats per unit of total weight means
          the fit is not the maximum, so every interval would use the wrong
          reference: this raises :class:`RuntimeError` ("better solution
          found") for any ``parm``.  Smaller excesses are same-basin
          numerical differences and are used as computed.

          The reference :math:`\\hat\\ell` and the refits are treated
          asymmetrically.  On an unverified fit (``result_.converged`` is
          ``False``) the interval still uses :math:`\\hat\\ell`: since
          :attr:`theta_` is feasible, :math:`\\hat\\ell \\le \\ell^*`, the
          maximum of the basin the verified refits reach, so
          :math:`2(\\hat\\ell - \\ell_p(v)) \\le 2(\\ell^* - \\ell_p(v))` for
          every :math:`v` and, for a unimodal profile, the interval contains
          the one at :math:`\\ell^*`: conservative, never narrower.  An
          unverified *refit* would have the opposite effect (:math:`\\ell_p`
          too low, the interval too narrow), so refits must pass the gate.
          A gap :math:`\\ell^* - \\hat\\ell` off coordinate :math:`j` above
          the better-solution tolerance is caught by the refit at
          :math:`v = \\hat\\theta_j` and raises.  Wald intervals are centred
          on :attr:`theta_` and use its Hessian, so they have no such
          property.

        **Fixed coefficients** (ADR 0010).  A coefficient set through
        ``OptimizerConfig.lower``, ``upper`` or ``fixed_params``, squeezed
        by monotonicity between two equal ones (Decision 9), or forced onto
        one value by the pins and the exponential support rows (Decisions
        10 and 12), is not estimated, so its row is ``[nan, nan]`` for both
        types, with an explicit ``parm`` and with ``parm=None``, as R's
        ``confint`` gives ``NA NA``.  No refit runs for it and it emits no
        warning of its own; under ``parm=None`` this silent ``nan`` differs
        from an inner-fit failure, which warns.  Wald rows of free coefficients use the
        covariance conditioned on the fixed ones (:meth:`vcov`).

        A profile interval of a free coefficient is the likelihood-ratio set
        inside the parameter space.  Monotonicity
        (:math:`\\theta_0 \\le \\dots \\le \\theta_{\\mathrm{order}}`) makes
        the nearest fixed basis coefficients :math:`c_l` left and
        :math:`c_r` right of a free basis coefficient bound it,
        :math:`c_l \\le \\theta_j \\le c_r`.  The bracket stops at such a
        :math:`c`, and :math:`c` is the endpoint when
        :math:`2(\\hat\\ell - \\ell_p(c))` is still below the critical value,
        or without a refit when :math:`\\hat\\theta_j = c`, as for a
        coefficient tied to a fixed one.  This emits no warning.

        On an exponential fit the bracket ends are instead the ends of the
        coefficient's *feasible range*, its minimum and maximum over
        monotonicity and the support rows with the fixed coefficients held,
        found by HiGHS LP (Decision 11).  The support floor of
        :math:`\\theta_0` and every basis coefficient above it is such an
        end, under the same rule, so these intervals can end exactly at the
        floor.  Scaled support rows are nonlinear; their linear relaxation
        gives ends that enclose the range (Decision 12), so an end may lie
        beyond the true floor, where the refit fails and the search bisects
        inward.  On the exponential base :math:`\\ell_p` is
        linear in :math:`\\theta_0`, so with :math:`\\hat\\theta_0` on the
        floor its interval is :math:`[\\text{floor},
        \\chi^2_{1,1-\\alpha}/(2W)]`, :math:`W` the total weight.  When
        :math:`\\hat\\theta_j` lies past an end by at most
        :math:`10^{-8}\\max(1, |c|)` the search starts from the end; further
        out the side facing it is an inner-fit failure.  A zero standard
        error, as the active-set covariance gives a coefficient held on its
        bound, seeds the far side with :math:`10^{-4}\\max(1,
        |\\hat\\theta_j|)`.  If the refit at an end fails, as where the pins
        force every coefficient onto a point with no finite likelihood, the
        end is not an endpoint and the search bisects inward for the sign
        change, as from any failed bracket point.  R gives no reference:
        ``tram``'s ``profile.tram`` profiles only ``coef(tram)``.

        Parameters
        ----------
        level:
            Confidence level in ``(0, 1)``.  Defaults to ``0.95``.
        parm:
            Optional sequence of integer indices selecting a subset of
            parameters.  ``None`` returns intervals for all entries of
            :attr:`theta_`.
        type:
            Interval type.  ``"wald"`` (default) preserves the existing
            normal-approximation behaviour; ``"profile"`` returns the
            likelihood-ratio interval.

        Returns
        -------
        NDArray[np.float64]
            Array of shape ``(k, 2)`` with columns ``[lower, upper]``; ``k``
            equals ``len(theta_)`` when ``parm is None`` else ``len(parm)``.
            Row order matches the requested index order.  Rows of fixed
            coefficients are ``[nan, nan]``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``level`` is outside ``(0, 1)``, ``parm`` contains indices
            outside ``[0, len(theta_))``, or ``type`` is not one of
            ``{"wald", "profile"}``.
        RuntimeError
            Propagated from :meth:`vcov` for Wald intervals, on singular
            Hessians or where it refuses a negative diagonal entry (R's rule,
            ADR 0014, Decision 8).  Profile intervals do not inherit that
            refusal (see Notes); any other error of the covariance that
            seeds them propagates before any refit.  Raised
            from the profile-CI bracket search / inner-fit failure when
            an explicit ``parm`` was provided (profile).  Under
            ``parm=None`` the same failures become
            :class:`ConvergenceWarning` instead.  A profile refit that beats
            the fitted log-likelihood beyond tolerance raises for any
            ``parm`` ("better solution found").
        NotImplementedError
            For ``type="profile"`` on an :class:`~mltpy.basis.InteractionBasis`
            model, whose refits cannot pin a coefficient, for any ``parm``.

        Warns
        -----
        ConvergenceWarning
            Once per call on an unverified fit (``result_.converged`` is
            ``False``), naming the verdict and reason of its final
            certificate; for ``type="profile"`` it notes that the intervals
            may be wider than at a verified maximum.  Nothing is refused
            and the returned intervals are unchanged.  Under ``parm=None``,
            profile bracket and inner-fit failures warn separately.
        UserWarning
            For ``type="wald"``, once per call on a Laplace fit with a
            positive-weight exact row, verified or not: the Hessian omits the
            ``|h|`` terms of those rows, so the standard errors are not valid
            (ADR 0014, Decision 13).  The returned intervals are unchanged.
            ``type="profile"`` does not emit it.

        Notes
        -----
        The profile bracket starts at :math:`\\hat\\theta_j \\pm 3\\,s_j`, with
        :math:`s_j` the standard error from ``vcov(regularize="active")``,
        and doubles the multiplier until the likelihood ratio passes its
        critical value or a refit fails; after a failure it bisects toward
        :math:`\\hat\\theta_j`, 24 points in all.  Where :meth:`vcov` refuses its matrix
        for a negative diagonal entry, or returns R's ridge
        :math:`(H + \\lambda I)^{-1}`, the profile interval is still
        computed: it is the likelihood-ratio set and needs no positive
        definite Hessian (ADR 0014, Decision 11).  There
        :math:`s_j = 10^{-4}\\max(1, |\\hat\\theta_j|)` on both sides, the
        zero-SE seed above, since a ridge SE measures the regulariser rather
        than the likelihood (Decision 12); the call emits neither the
        refusal nor R's ridge warning.  Such points are typically a vertex
        held by active constraint rows with an indefinite or singular
        Hessian, where the :math:`\\chi^2_1` calibration of the interval is
        only nominal, as at the ends of a feasible range.  This differs
        from ``tram::profile.tram``, which steps by
        ``sqrt(diag(vcov()))`` and so stops where ``vcov.mlt`` stops.

        Examples
        --------
        >>> model = MLT(order=4, support=(0, 1)).fit(y)
        >>> ci = model.confint(level=0.95)  # shape (p, 2)
        >>> ci_prof = model.confint(level=0.95, parm=[0], type="profile")
        """
        with _bernstein_design_holder():
            self._check_is_fitted()
            if self.theta_ is None:
                raise RuntimeError(
                    "Model parameters (theta_) are unexpectedly missing after fitting."
                )
            if not (0.0 < level < 1.0):
                raise ValueError(
                    f"level={level!r} is invalid. Expected: 0 < level < 1."
                )
            if type not in ("wald", "profile"):
                raise ValueError(
                    f"type={type!r} is invalid. Expected one of {{'wald', 'profile'}}."
                )

            k = self.theta_.size
            if parm is None:
                idx = np.arange(k)
            else:
                idx = np.asarray(parm, dtype=int).ravel()
                if idx.size and (idx.min() < 0 or idx.max() >= k):
                    raise ValueError(
                        f"parm contains indices outside [0, {k}). Received: "
                        f"min={int(idx.min())}, max={int(idx.max())}."
                    )

            # ADR 0010: a fixed coefficient is not estimated, so its row is
            # [nan, nan] for both types, with no refit and no warning of its own.
            fixed = self._fixed_idx_
            free_rows = (
                np.ones(idx.size, dtype=bool) if fixed is None else ~np.isin(idx, fixed)
            )
            out = np.full((idx.size, 2), np.nan, dtype=np.float64)

            if type == "profile":
                self._warn_if_unverified("profile")
                if np.any(free_rows):
                    out[free_rows] = self._confint_profile(
                        level=level, idx=idx[free_rows], strict=parm is not None
                    )
                return out

            self._warn_if_unverified("confint")
            self._warn_if_laplace_kink_fit("confint")
            if np.any(free_rows):
                se = self._standard_errors("active")
                z = float(norm.ppf(0.5 * (1.0 + level)))
                est = self.theta_[idx[free_rows]]
                half = z * se[idx[free_rows]]
                out[free_rows] = np.column_stack((est - half, est + half))
            return out

    # Adaptive-bracket parameters for the profile-CI root search.  See the
    # docstring on :meth:`_confint_profile` for the algorithm; constants are
    # exposed as class attributes so that downstream tests / advanced users
    # can override them on a subclass without monkey-patching the method.
    _PROFILE_BRACKET_INIT: float = 3.0
    _PROFILE_BRACKET_MAX_DOUBLINGS: int = 24
    _PROFILE_BRENTQ_XTOL: float = 1e-6
    # "Better solution found" threshold, in nats per unit of total weight
    # (the mean-weight F scale).  This is the agreed competing-minima gap
    # (decision 7 of #184): same-basin differences at the 1e-6 stationarity
    # gate stay below about 5e-5, while refits pinned near theta_ on the R
    # parity fixtures exceed the MLE by at most ~2e-10 per observation.
    _PROFILE_BETTER_TOL: float = 1e-4
    # ADR 0010 Decision 11: θ̂_j past an end of its range by at most this,
    # relative to max(1, |end|), starts the profile from the end (the gate's
    # feasibility tolerance); a zero SE seeds the far side with this step,
    # relative to max(1, |θ̂_j|).
    _PROFILE_END_TOL: float = 1e-8
    _PROFILE_ZERO_SE_STEP: float = 1e-4
    # ADR 0019: f below minus this just inside a root, on the likelihood-ratio
    # scale (3.84 at level 0.95), marks a jump between local maxima, not a
    # crossing. |f| at the healthy roots of the suite stays below 4e-4.
    _PROFILE_JUMP_TOL: float = 0.1

    def _profile_base_config(self) -> OptimizerConfig:
        """The configuration profile refits copy: the fit's, or the default."""
        if self.optimizer_config is not None:
            return self.optimizer_config
        return OptimizerConfig()

    def _profile_rows(self) -> _RangeRows | None:
        """The fit's feasible-range rows when it has exponential support rows.

        Monotonicity and the exponential support rows on the cached training
        ``X`` / ``offset``, as :func:`~mltpy.optimizer.optimize` builds them
        (:func:`~mltpy._rows._range_rows`): linear rows ``(A, b)``, or
        the scaled rows whose relaxation bounds the ranges (ADR 0010,
        Decision 12); ``None`` before :meth:`fit`, for an
        :class:`~mltpy.basis.InteractionBasis` or a base other than
        exponential.
        """
        if self.theta_ is None or isinstance(self.basis, InteractionBasis):
            return None
        t = self._shift_transformation()
        return _range_rows(
            t.p,
            t.n_params,
            nonneg_lower=self.base_distribution == "exponential",
            X=self._X_train_,
            offset=self._offset_train_,
            q_s=t.q_s,
            X_scale=self.scaling,
        )

    def _profile_bounds(self, j: int) -> tuple[float | None, float | None]:
        """The ends of ``theta_[j]``'s feasible range that bound its profile.

        On a fit with exponential support rows (ADR 0010, Decision 11) this
        is the *feasible range* of θ_j: its minimum and maximum over the
        monotonicity and support rows with the fixed coefficients held, each
        found by HiGHS LP (:func:`~mltpy._rows._feasible_ranges`). That
        includes the support floor of θ0 and every basis coefficient above
        it. On scaled support rows, which are nonlinear, the LP runs over
        their linear relaxation and the ends enclose the range (Decision 12):
        valid, but possibly slack.

        On every other fit only fixed basis coefficients bound it (Decision
        6). Monotonicity orders the basis coefficients,
        :math:`\\theta_0 \\le \\dots \\le \\theta_{p-1}`, so a fixed basis
        coefficient :math:`c_l` left of a free :math:`\\theta_j` (index
        :math:`l < j`) gives :math:`\\theta_j \\ge c_l`, and one right of it
        (:math:`r > j`) gives :math:`\\theta_j \\le c_r`; the nearest one on
        each side is the tightest.  Every :math:`v` in
        :math:`[c_l, c_r]` is feasible for the monotonicity rows (set the
        free coefficients between them to :math:`v`), and none outside it.
        Shift and scaling coefficients, and an
        :class:`~mltpy.basis.InteractionBasis`, have no such bound.

        Parameters
        ----------
        j:
            Index of a free coefficient in :attr:`theta_`.

        Returns
        -------
        tuple[float | None, float | None]
            ``(lower, upper)``, each ``None`` where that side is unbounded.
            The pins are the base fit's fixed coefficients,
            :attr:`~mltpy.optimizer.OptimizationResult.fixed_coefficients`
            of :attr:`result_`, which the refits carry.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        """
        if self.result_ is None:
            raise RuntimeError(
                "_profile_bounds needs a fitted model (expected result_ from "
                "fit(), got None)."
            )
        if isinstance(self.basis, InteractionBasis):
            return None, None
        n_params = self._shift_transformation().p
        pins = dict(self.result_.fixed_coefficients)
        rows = self._profile_rows()
        if rows is not None:
            lo, hi = _feasible_ranges(pins, rows, [int(j)])[int(j)]
            return (
                float(lo) if np.isfinite(lo) else None,
                float(hi) if np.isfinite(hi) else None,
            )
        if j >= n_params:
            return None, None
        left = [i for i in pins if i < j]
        right = [i for i in pins if j < i < n_params]
        lower = float(pins[max(left)]) if left else None
        upper = float(pins[min(right)]) if right else None
        return lower, upper

    def _total_weight(self) -> float:
        """Total training weight ``W``, the number of rows without weights."""
        if self._weights_train_ is None:
            return float(self.n_obs_ or 0)
        return float(np.sum(self._weights_train_))

    def _profile_loglik_at(self, j: int, v: float) -> float:
        """Maximised log-likelihood with ``theta_[j]`` pinned to ``v``.

        Refits the model on the cached training data (``_y_train_`` etc.)
        using a fresh :class:`OptimizerConfig` that copies every field of
        ``self.optimizer_config`` and adds ``{j: v}`` to its
        ``fixed_params``, so the refit keeps every fixed coefficient
        (``lower``, ``upper`` and the user's ``fixed_params``; ADR 0010,
        Decision 6).  Free basis coefficients that these pins squeeze between
        two equal fixed values, as at ``v`` equal to a fixed neighbour's
        value, are pinned to that value too by the refit's :func:`optimize`
        (ADR 0010, Decision 9; an exact presolve).  The refit is
        warm-started from :attr:`theta_` with entry ``j`` set to ``v``.  The
        inner ``ConvergenceWarning`` is suppressed; the refit's own gate
        decides instead.

        Parameters
        ----------
        j:
            Index into :attr:`theta_` to pin.  Must lie in
            ``[0, len(theta_))``; the underlying call validates this.
        v:
            Pinned value for ``theta_[j]``.

        Returns
        -------
        float
            ``ℓ_p(v)`` — the maximised log-likelihood subject to
            ``theta_[j] = v``, the fixed coefficients and the model's
            existing monotonicity / boundary / equality constraints, in
            original weight units.

        Raises
        ------
        _ProfileInnerFailure
            If the refit has no finite log-likelihood or no ``verified``
            certificate (missing and inconclusive certificates included), if
            the optimiser raises :class:`RuntimeError` (no usable candidate,
            #230), or if the pin violates a constraint row it fixes
            (:class:`~mltpy.constraints.ConstantRowError`, such as θ0 below
            the exponential support floor; ADR 0010, Decision 7), chained
            from that error.  Any other ``ValueError``, ``TypeError`` and
            ``NotImplementedError`` propagate unchanged.
        RuntimeError
            "Better solution found": the verified refit exceeds the fitted
            log-likelihood by more than ``_PROFILE_BETTER_TOL`` per unit of
            total weight.
        """
        # ``_y_train_`` is populated by ``fit()``; callers reach this helper
        # only via ``confint(type="profile")``, which has already passed
        # ``_check_is_fitted()``.  The guard is here purely to satisfy
        # type-narrowing on the cached attributes.
        if self._y_train_ is None or self.theta_ is None or self.result_ is None:
            raise RuntimeError(
                "Training data cache is unavailable; profile-CI requires "
                "the model to have been fit on this instance."
            )

        base_config = self._profile_base_config()
        # ADR 0010 Decision 6: the refit keeps the user's pins and adds its
        # own; ``lower`` / ``upper`` carry over through ``replace``.
        fixed_params = dict(base_config.fixed_params or {})
        fixed_params[int(j)] = float(v)
        # At a fixed neighbour's value (the bracket's bound) the pin can
        # squeeze free coefficients between two equal fixed ones; the refit's
        # optimize() pins them (ADR 0010 Decision 9).
        # Refits are local warm starts with no exploration (#184 decision 10).
        pinned_config = replace(
            base_config,
            fixed_params=fixed_params,
            search_budget=1,
        )
        censoring_arg = CensoringType.NONE if self.censoring is None else self.censoring
        start = self.theta_.copy()
        start[int(j)] = float(v)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            try:
                result = _optimize(
                    self.basis,
                    self._y_train_,
                    X=self._X_train_,
                    censoring=censoring_arg,
                    config=pinned_config,
                    base_distribution=self.base_distribution,
                    weights=self._weights_train_,
                    offset=self._offset_train_,
                    scaling=self.scaling,
                    theta_start=start,
                )
            except NotImplementedError:
                # A RuntimeError subclass, but it marks an unsupported
                # configuration (e.g. pins on an InteractionBasis), not a
                # convergence failure.
                raise
            except ConstantRowError as exc:
                # ADR 0010 Decision 7: the pin breaks a row it fixes, such as
                # the exponential support floor on θ0, so the refit has no
                # feasible point.  Before solver setup this is found at once;
                # it stays an inner-fit failure, as when the solvers found no
                # usable candidate there.
                raise _ProfileInnerFailure(
                    j=int(j),
                    diagnostic=(
                        f"pinned refit at theta[{int(j)}]={float(v):.6g} is "
                        f"infeasible: {exc}"
                    ),
                ) from exc
            except RuntimeError as exc:
                # #230: a RuntimeError from the optimiser is a convergence
                # failure, chiefly "no finite, feasible candidate" (#217).
                raise _ProfileInnerFailure(
                    j=int(j),
                    diagnostic=(
                        f"pinned refit at theta[{int(j)}]={float(v):.6g} "
                        f"failed in the optimiser: {exc}"
                    ),
                ) from exc

        # §5 of #179: the refit counts only with a finite original likelihood
        # and a verified certificate on the pinned problem.  ``converged`` and
        # the verdict are both required, so a missing certificate fails.
        ll = float(result.log_likelihood)
        evidence = result.verification
        verdict = None if evidence is None else evidence.get("verdict")
        if not (np.isfinite(ll) and result.converged and verdict == "verified"):
            reason = "missing" if evidence is None else evidence.get("reason")
            raise _ProfileInnerFailure(
                j=int(j),
                diagnostic=(
                    f"pinned refit at theta[{int(j)}]={float(v):.6g} is "
                    f"unverified (log-likelihood {ll:.6g}, verdict {verdict!r}: "
                    f"{reason}); solver message: {result.solver_message!r}"
                ),
            )

        # Decision 10 of #184: a verified refit beating the MLE beyond the
        # competing-minima gap invalidates every interval's reference.
        ll_hat = float(self.result_.log_likelihood)
        total_weight = self._total_weight()
        excess = ll - ll_hat
        if excess > self._PROFILE_BETTER_TOL * total_weight:
            raise RuntimeError(
                f"Profile-CI better solution found for parameter {int(j)}: the "
                f"verified refit with theta[{int(j)}]={float(v):.6g} has "
                f"log-likelihood {ll:.10g}, exceeding the fitted "
                f"{ll_hat:.10g} by {excess:.3g} nats (tolerance "
                f"{self._PROFILE_BETTER_TOL:g} per unit weight = "
                f"{self._PROFILE_BETTER_TOL * total_weight:.3g}). theta_ is "
                "not the maximum likelihood estimate; refit from a different "
                "start before computing profile intervals."
            )
        return ll

    def _confint_profile(
        self,
        level: float,
        idx: NDArray[np.intp],
        strict: bool = True,
    ) -> NDArray[np.float64]:
        """Profile-likelihood confidence intervals for ``self.theta_[idx]``.

        For each requested index ``j``, finds the two roots of

        .. math::
            f(v) = 2\\,(\\hat\\ell - \\ell_p(v)) - \\chi^2_{1, 1-\\alpha}

        by :func:`scipy.optimize.brentq`.  The bracket is grown adaptively:
        starting at ``θ̂_j ± 3·se_j``, the multiplier doubles up to 24
        times until ``f`` changes sign.  Where a bracket refit fails, the
        remaining steps bisect back toward ``θ̂_j`` (ADR 0019, Decisions
        5–9).  ``se_j`` is
        :meth:`_profile_seed_se`'s, or ``1e-4·max(1, |θ̂_j|)`` where
        :meth:`vcov` is refused or ridged (ADR 0014, Decision 12).  Failure
        to bracket within the widest multiplier raises :class:`RuntimeError` naming the
        parameter and the largest ``|f|`` value observed.

        The roots are sought inside the parameter space: an end ``c`` of
        the coefficient's range (:meth:`_profile_bounds`: a fixed basis
        neighbour, or on fits with exponential support rows an end of its
        feasible range) bounds the bracket on its side, and ``c`` is that
        side's endpoint when ``f(c) ≤ 0`` or ``θ̂_j`` already lies on it
        (ADR 0010, Decisions 6, 11 and 12).  When ``θ̂_j`` lies past an end by at
        most ``1e-8·max(1, |c|)`` the search starts from the end; on a
        feasible range, further out the side facing it is an inner-fit
        failure.  A zero SE is allowed only with ``θ̂_j`` on an end (within
        that tolerance): the far side is then seeded with
        ``1e-4·max(1, |θ̂_j|)``.

        Parameters
        ----------
        level:
            Confidence level, already validated by :meth:`confint`.
        idx:
            Indices into :attr:`theta_` to compute intervals for.

        Returns
        -------
        NDArray[np.float64]
            ``(len(idx), 2)`` array with columns ``[lower, upper]``.
        """
        if self.theta_ is None or self.result_ is None:
            raise RuntimeError(
                "Model parameters are unexpectedly missing after fitting."
            )

        se = self._profile_seed_se()
        theta_hat = self.theta_
        ll_hat = float(self.result_.log_likelihood)
        crit = float(chi2.ppf(level, df=1))

        # #280: a refit at θ̂_j this far below ℓ̂ has left θ̂'s basin.
        shortfall_tol = self._PROFILE_BETTER_TOL * self._total_weight()

        feasible_range = self._profile_rows() is not None
        out = np.empty((idx.size, 2), dtype=np.float64)
        for row, raw_j in enumerate(idx):
            j = int(raw_j)
            th = float(theta_hat[j])
            # None: vcov() is refused or ridged, so the small seed below.
            s = None if se is None else float(se[j])
            lower_bound, upper_bound = self._profile_bounds(j)
            # ADR 0010 Decision 11: θ̂_j past an end by rounding starts from
            # the end; with a zero SE, θ̂_j within the same tolerance inside
            # it counts as on it.
            anchor = th
            outside: dict[str, float] = {}
            for side, bound in (("lower", lower_bound), ("upper", upper_bound)):
                if bound is None:
                    continue
                past = bound - th if side == "lower" else th - bound
                tol = self._PROFILE_END_TOL * max(1.0, abs(bound))
                if 0.0 < past <= tol or (s == 0.0 and abs(past) <= tol):
                    anchor = bound
                elif past > tol and feasible_range:
                    outside[side] = past
            on_end = anchor in (lower_bound, upper_bound)
            if s is not None and (
                not np.isfinite(s) or s < 0.0 or (s == 0.0 and not on_end)
            ):
                raise RuntimeError(
                    f"Profile-CI requires a finite, positive Wald SE to "
                    f"seed the bracket search; se[{j}] = {s!r}. The "
                    f"Hessian may be singular at this parameter — try "
                    f"confint(type='wald') with regularize='active' "
                    f"first to diagnose."
                )
            # ADR 0010 Decision 11's zero-SE seed is also ADR 0014 Decision
            # 12's seed where vcov() is refused or ridged.
            if s is not None and s > 0.0:
                step = s
            else:
                step = self._PROFILE_ZERO_SE_STEP * max(1.0, abs(th))

            def f(v: float, _j: int = j) -> float:
                return 2.0 * (ll_hat - self._profile_loglik_at(_j, v)) - crit

            for col, side, bound in (
                (0, "lower", lower_bound),
                (1, "upper", upper_bound),
            ):
                if side in outside:
                    out[row, col] = self._handle_inner_failure(
                        _ProfileInnerFailure(
                            j=j,
                            diagnostic=(
                                f"theta_hat[{j}]={th:.6g} lies "
                                f"{outside[side]:.3g} past the {side} end "
                                f"{bound!r} of its feasible range"
                            ),
                        ),
                        side=cast("Literal['lower', 'upper']", side),
                        strict=strict,
                    )
                    continue
                out[row, col] = self._profile_root(
                    f,
                    anchor=anchor,
                    step=step,
                    j=j,
                    side=cast("Literal['lower', 'upper']", side),
                    strict=strict,
                    bound=bound,
                    anchor_max=min(0.0, 2.0 * shortfall_tol - crit),
                )
        return out

    def _profile_seed_se(self) -> NDArray[np.float64] | None:
        """The standard errors that seed the profile bracket, if usable.

        ``sqrt(diag(vcov(regularize="active")))`` where :meth:`vcov` returns
        ``inv(H)`` or the active-set form, bit for bit as
        :meth:`standard_errors`.  ``None`` where :meth:`vcov` refuses the
        matrix (ADR 0014, Decision 8) or would return R's ridge (Decision 2):
        the profile interval does not inherit the refusal (Decision 11), and
        a ridge SE measures the regulariser, not the likelihood, so the
        bracket starts from ``1e-4·max(1, |θ̂_j|)`` instead (Decision 12),
        without R's ridge warning.  Every other error of :meth:`_vcov`
        propagates.
        """
        try:
            V = self._vcov("active", refuse_ridge=True)
        except (_VcovRefusedError, _VcovRidgedError):
            return None
        return cast(NDArray[np.float64], np.sqrt(np.diag(V)))

    def _profile_root(
        self,
        f: Callable[[float], float],
        *,
        anchor: float,
        step: float,
        j: int,
        side: Literal["lower", "upper"],
        strict: bool = True,
        bound: float | None = None,
        anchor_max: float = 0.0,
    ) -> float:
        """Adaptive bracket then ``brentq`` for one side of one parameter.

        Returns the root ``v`` such that ``f(v) ≈ 0``.  ``bound`` is the
        end of the parameter space on this side (:meth:`_profile_bounds`),
        or ``None``.  A bracket endpoint past it is moved onto it; if
        ``f(bound) ≤ 0`` there, ``bound`` is returned, since the
        likelihood-ratio set ends at the parameter space.  When ``anchor``
        already lies on ``bound`` (or past it by rounding), ``bound`` is
        returned without evaluating ``f``.

        If the refit at a bracket point fails, at ``bound`` or short of it,
        the remaining steps bisect between the failed point and the last one
        with ``f ≤ 0``, at first ``anchor``: a further failure moves the
        outer point in, ``f ≤ 0`` moves the inner point out, and ``f > 0``
        ends the search (ADR 0019, Decisions 5–9).  ``brentq`` then runs
        between ``anchor`` and that point, so every failed point lies beyond
        the root.  The retreat needs a valid refit at ``anchor``; without one
        the side fails with the bracket point's failure.  A retreat that uses
        up the bracket budget is an inner-fit failure naming its last failed
        refit, for either ``strict``.  None of the successful cases warns.

        ``f(anchor) > anchor_max`` means the refit at ``θ̂_j`` left its
        basin; that, a refit that fails during ``brentq``, and a root where
        ``f`` jumps (:meth:`_check_profile_crossing`) are inner-fit failures
        (ADR 0019).  If no refit fails and no sign change is observed within
        the bracket budget, the behaviour splits on ``strict``:

        * ``strict=True`` (caller passed ``parm=[j]``) — raise
          :class:`RuntimeError` with the largest ``|f|`` observed and the
          widest bracket multiplier tried, so the caller can decide
          whether to widen further.
        * ``strict=False`` (caller passed ``parm=None``) — emit a
          :class:`ConvergenceWarning` naming the parameter and return
          ``-np.inf`` (lower side) or ``np.inf`` (upper side), so a
          single un-bracketable parameter does not abort the whole call.
        """
        # brentq evaluates both ends of its bracket again.
        known: dict[float, float] = {}

        def f_known(v: float) -> float:
            if v not in known:
                known[v] = f(v)
            return known[v]

        def check_anchor() -> None:
            f_anchor = f_known(anchor)
            if f_anchor > anchor_max:
                raise _ProfileInnerFailure(
                    j=j,
                    diagnostic=(
                        f"the verified refit at the fitted value "
                        f"theta[{j}]={anchor:.6g} does not reach the fitted "
                        f"log-likelihood (likelihood-ratio excess {f_anchor:.6g} "
                        f"over the critical value, expected at most "
                        f"{anchor_max:.6g}): it left the fitted basin"
                    ),
                )

        sign = -1.0 if side == "lower" else 1.0
        if bound is not None and sign * (bound - anchor) <= 0.0:
            # ADR 0010 Decision 6: θ̂_j sits on its fixed neighbour, so the
            # parameter space ends at θ̂_j on this side.
            return float(bound)
        best_abs_f = -np.inf
        endpoint = anchor
        widest_mult = 0.0
        # ADR 0019 Decision 5: the last bracket point with f ≤ 0, and the last
        # one whose refit failed, with its failure. Once a refit has failed,
        # the search bisects between the two.
        inner = anchor
        failed: tuple[float, _ProfileInnerFailure] | None = None
        for k in range(1, self._PROFILE_BRACKET_MAX_DOUBLINGS + 1):
            at_bound = False
            if failed is not None:
                endpoint = 0.5 * (inner + failed[0])
            else:
                mult = self._PROFILE_BRACKET_INIT * (2.0 ** (k - 1))
                widest_mult = mult
                endpoint = anchor + sign * mult * step
                if bound is not None and sign * (endpoint - bound) >= 0.0:
                    endpoint, at_bound = float(bound), True
            try:
                f_end = f_known(endpoint)
            except _ProfileInnerFailure as exc:
                if failed is None:
                    # Decision 6: without a valid refit at θ̂_j there is
                    # nothing to retreat to, and the side fails with this
                    # point's failure.
                    try:
                        check_anchor()
                    except _ProfileInnerFailure:
                        return self._handle_inner_failure(exc, side=side, strict=strict)
                failed = endpoint, exc
                continue
            if abs(f_end) > best_abs_f:
                best_abs_f = abs(f_end)
            if f_end > 0.0:
                break
            if at_bound:
                # The likelihood ratio at the end of the range is still below
                # the critical value: the interval ends at the bound.
                return endpoint
            inner = endpoint
        else:
            if failed is not None:
                # Decision 8: ±inf would hide the failed refits.
                last = failed[1]
                exhausted = _ProfileInnerFailure(
                    j=j,
                    diagnostic=(
                        f"a bracket refit failed, and no point closer to "
                        f"theta[{j}]={anchor:.6g} reached the likelihood-ratio "
                        f"critical value within "
                        f"{self._PROFILE_BRACKET_MAX_DOUBLINGS} bracket steps; "
                        f"the closest failure: {last.diagnostic}"
                    ),
                )
                exhausted.__cause__ = last.__cause__
                return self._handle_inner_failure(exhausted, side=side, strict=strict)
            msg = (
                f"Profile-CI bracket search for parameter {j} on the "
                f"{side} side did not change sign after "
                f"{self._PROFILE_BRACKET_MAX_DOUBLINGS} doublings (widest "
                f"bracket multiplier {widest_mult:.6g}·se); the largest "
                f"|f| observed was {best_abs_f:.6g}. The Wald SE may be "
                f"too small to span the LR critical value, or theta_[{j}] "
                f"may lie on a constraint boundary — try checking "
                f"model.standard_errors()[{j}] and "
                f"model.confint(type='wald')."
            )
            if strict:
                raise RuntimeError(msg)
            warnings.warn(msg, ConvergenceWarning, stacklevel=2)
            return -np.inf if side == "lower" else np.inf
        lo, hi = (endpoint, anchor) if side == "lower" else (anchor, endpoint)
        try:
            check_anchor()
            root = float(brentq(f_known, lo, hi, xtol=self._PROFILE_BRENTQ_XTOL))
            self._check_profile_crossing(f_known, known, root, anchor=anchor, j=j)
            return root
        except _ProfileInnerFailure as exc:
            return self._handle_inner_failure(exc, side=side, strict=strict)

    def _check_profile_crossing(
        self,
        f: Callable[[float], float],
        known: dict[float, float],
        root: float,
        *,
        anchor: float,
        j: int,
    ) -> None:
        """Refuse a root where ``f`` jumps over zero (ADR 0019).

        Where the pinned likelihood has several local maxima, refits on the
        two sides of some ``v`` can settle in different ones.  ``f`` then
        jumps there, and ``brentq`` converges onto the jump, which lies closer
        to ``θ̂_j`` than the crossing of the better maximum.

        ``known`` holds every evaluated ``f``.  The test is the inner side's
        ``f ≤ 0`` next to the root, the distance the better maximum still has
        to its own crossing: brentq returns the end of its last bracket with
        the smaller ``|f|``, so a jump from −3 to 0.05 looks like a crossing
        at the root itself.  ``f ≥ −_PROFILE_JUMP_TOL`` there passes with no
        further refit.  A lower value is also what a continuous but steep
        ``f`` leaves at brentq's absolute tolerance, so the bracket is shrunk
        about a thousandfold first; only what survives is a jump.

        Raises
        ------
        _ProfileInnerFailure
            If ``f`` jumps at ``root``, or a refit of the finer search fails.
        """

        def nearest(v: float) -> tuple[float, float]:
            inner = min((u for u in known if known[u] <= 0.0), key=lambda u: abs(u - v))
            outer = min((u for u in known if known[u] > 0.0), key=lambda u: abs(u - v))
            return inner, outer

        inner, outer = nearest(root)
        if known[inner] >= -self._PROFILE_JUMP_TOL:
            return
        xtol = max(
            1e-3 * min(self._PROFILE_BRENTQ_XTOL, abs(outer - anchor)),
            4.0 * float(np.finfo(np.float64).eps) * max(1.0, abs(root)),
        )
        inner, outer = nearest(float(brentq(f, inner, outer, xtol=xtol)))
        if known[inner] >= -self._PROFILE_JUMP_TOL:
            return
        raise _ProfileInnerFailure(
            j=j,
            diagnostic=(
                f"the profile jumps at theta[{j}]={inner:.6g}: the likelihood "
                f"ratio minus its critical value goes from {known[inner]:.3g} to "
                f"{known[outer]:.3g} there, so pinned refits on the two sides "
                f"reach different local maxima and this is not an endpoint "
                f"(expected at least -{self._PROFILE_JUMP_TOL:g} before the "
                f"crossing)"
            ),
        )

    def _handle_inner_failure(
        self,
        exc: _ProfileInnerFailure,
        *,
        side: Literal["lower", "upper"],
        strict: bool,
    ) -> float:
        """Translate a :class:`_ProfileInnerFailure` into the user-facing
        return value (or ``RuntimeError``) for the current side.

        ``strict=True`` (explicit ``parm``) raises ``RuntimeError``, chained
        from the optimiser's own error when the refit raised one and from
        ``exc`` otherwise; ``strict=False`` (``parm=None``) warns and returns
        ``NaN``.  No endpoint is built from an unverified refit on any solver.
        """
        msg = (
            f"Profile-CI inner-fit failure for parameter {exc.j} on the "
            f"{side} side: {exc.diagnostic}"
        )
        if strict:
            cause = exc if exc.__cause__ is None else exc.__cause__
            raise RuntimeError(msg) from cause
        warnings.warn(msg, ConvergenceWarning, stacklevel=3)
        return float("nan")

    def confband(
        self,
        y_grid: NDArray[np.float64],
        X: NDArray[np.float64] | None = None,
        level: float = 0.95,
        what: Literal[
            "trafo", "distribution", "survivor", "density", "hazard"
        ] = "distribution",
        offset: NDArray[np.float64] | None = None,
        X_scale: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Pointwise delta-method confidence band for a predicted curve.

        For each grid point ``y_i`` (with an optional covariate profile
        ``x``), compute a "linear-predictor" scale ``η_i`` together with its
        asymptotic variance via the delta method

        .. math::
            \\eta_i = g(y_i, x;\\,\\theta),\\qquad
            \\mathrm{Var}(\\eta_i) = J_i\\,V\\,J_i^\\top,\\quad
            J_i = \\partial\\eta_i/\\partial\\theta,

        form the Wald interval ``η_i ± z · sqrt(Var(η_i))``, and
        back-transform the endpoints to the requested ``what`` scale.  The
        intervals are *pointwise*, not simultaneous.

        The linear predictor and back-transform depend on ``what``:

        * ``"trafo"``        — ``η = h``; back-transform = identity
        * ``"distribution"`` — ``η = h``; back-transform = ``F_base(·)``
        * ``"survivor"``     — ``η = h``; back-transform = ``1 − F_base(·)``
          (endpoints swapped, since ``1 − F`` is decreasing)
        * ``"density"``      — ``η = log f(h) + log h'``; back-transform = ``exp(·)``
        * ``"hazard"``       — ``η = log f(h) + log h' − log S(h)``;
          back-transform = ``exp(·)``

        For models fitted with ``scaling=`` (ADR 0002) the transformation is
        ``h(y|x_d, x_s) = h_0(y)·s + x_d·β`` with the strictly-positive
        scale factor ``s = exp(0.5·x_s·γ)`` and derivative ``h' = h_0'·s``
        (so ``log h' = log h_0' + 0.5·x_s·γ``).  The delta-method Jacobian
        therefore gains a ``γ`` block; supply the scaling profile via
        ``X_scale``.  The fitted ``vcov()`` already returns the full
        ``[θ_b | β | γ]`` block, so the band is the correct asymptotic
        interval, not a baseline-only approximation.

        Parameters
        ----------
        y_grid:
            Response values at which to evaluate the band.  Must lie within
            ``basis.support``.
        X:
            Shift-covariate profile for a single curve.  Accepts a 1D array
            of length ``q_d`` or a 2D ``(1, q_d)`` array; broadcast across
            ``y_grid``.  Required when the model was fit with shift
            covariates; must be ``None`` when it was not.
        level:
            Confidence level in ``(0, 1)``.  Defaults to ``0.95``.
        what:
            One of ``"trafo"``, ``"distribution"``, ``"survivor"``,
            ``"density"``, ``"hazard"``.  Defaults to ``"distribution"``.
        offset:
            Optional per-grid-point offset of shape ``(len(y_grid),)``.
            Added to ``h`` before computing the band; does not affect the
            delta-method Jacobian (offset is constant w.r.t. ``theta``).
        X_scale:
            Scaling-covariate profile for a single curve, shape ``(q_s,)``
            or ``(1, q_s)``, broadcast across ``y_grid``.  Required when the
            model was fitted with ``scaling=`` and must be ``None``
            otherwise.

        Returns
        -------
        NDArray[np.float64]
            Array of shape ``(len(y_grid), 3)`` with columns
            ``[estimate, lower, upper]`` on the ``what`` scale.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``level`` is outside ``(0, 1)``, ``what`` is not supported,
            or the shape/presence of ``X`` / ``X_scale`` is inconsistent
            with the fitted model.
        RuntimeError
            Propagated from :meth:`vcov` on singular Hessians or where it
            refuses a negative diagonal entry (R's rule, ADR 0014, Decision
            8), or if the fitted basis violates monotonicity at a grid point
            (``h'(y) ≤ 0``), which would make the ``density``/``hazard``
            linear predictor ill-defined.

        Warns
        -----
        ConvergenceWarning
            Once per call on an unverified fit (``result_.converged`` is
            ``False``), naming the verdict and reason of its final
            certificate. The returned band is unchanged.
        UserWarning
            Once per call on a Laplace fit with a positive-weight exact row,
            verified or not: the Hessian omits the ``|h|`` terms of those
            rows, so the standard errors are not valid (ADR 0014, Decision
            13). The returned band is unchanged.

        Notes
        -----
        Working on the transformation scale before back-transforming keeps
        probability bands in ``[0, 1]`` and density/hazard bands positive.
        The reference R routine ``mlt::confband`` builds *simultaneous*
        bands via multivariate-normal quantiles; this implementation is
        pointwise to match the Wald construction used in most applied
        survival plots.

        Examples
        --------
        >>> model = Coxph(support=(0.01, t.max())).fit(cd, X=X)
        >>> grid = np.linspace(0.1, t.max(), 100)
        >>> band = model.confband(grid, X=X[:1], what="survivor")
        >>> ax.fill_between(grid, band[:, 1], band[:, 2], alpha=0.2)
        >>> ax.plot(grid, band[:, 0])
        """
        self._check_is_fitted()
        if isinstance(self.basis, InteractionBasis):
            raise NotImplementedError(
                "confband() is not supported for InteractionBasis models."
            )
        if self.theta_ is None:
            raise RuntimeError(
                "Model parameters (theta_) are unexpectedly missing after fitting."
            )
        if not (0.0 < level < 1.0):
            raise ValueError(f"level={level!r} is invalid. Expected: 0 < level < 1.")
        if what not in _VALID_CONFBAND_WHAT:
            raise ValueError(
                f"what={what!r} is invalid. Allowed: {_VALID_CONFBAND_WHAT}."
            )

        # Parameter layout: theta_ = [theta_b (p) | beta (q_d, shift) |
        # gamma (q_s, scaling)] (ADR 0002).  vcov() returns the matching full
        # block, so the Jacobian below is assembled in the same
        # [theta_b | beta | gamma] column order.
        theta_b, beta, gamma, p, q_d, q_s = self._split_fitted_theta()
        n_par = p + q_d + q_s

        # Validate X (shift profile) versus the fitted parameter layout.
        if q_d == 0:
            if X is not None:
                raise ValueError(
                    "The model was fitted without shift covariates; X must be None."
                )
            x_row: NDArray[np.float64] | None = None
        else:
            if X is None:
                raise ValueError(
                    f"The model was fitted with {q_d} shift covariates; X is "
                    "required (shape (q_d,) or (1, q_d))."
                )
            X_arr = np.asarray(X, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr[None, :]
            if X_arr.shape != (1, q_d):
                raise ValueError(
                    f"X has shape {X_arr.shape}, expected (q_d,) or (1, q_d) "
                    f"with q_d={q_d}."
                )
            x_row = X_arr[0]

        # Validate X_scale (scaling profile) versus the fitted layout.
        if q_s == 0:
            if X_scale is not None:
                raise ValueError(
                    "The model was fitted without scaling=; X_scale must be None."
                )
            xs_row: NDArray[np.float64] | None = None
        else:
            if X_scale is None:
                raise ValueError(
                    f"The model was fitted with scaling= ({q_s} columns); "
                    "X_scale is required (shape (q_s,) or (1, q_s))."
                )
            Xs_arr = np.asarray(X_scale, dtype=float)
            if Xs_arr.ndim == 1:
                Xs_arr = Xs_arr[None, :]
            if Xs_arr.shape != (1, q_s):
                raise ValueError(
                    f"X_scale has shape {Xs_arr.shape}, expected (q_s,) or "
                    f"(1, q_s) with q_s={q_s}."
                )
            xs_row = Xs_arr[0]

        # Scale factor s = exp(0.5·x_s·γ) > 0 (constant across y_grid for a
        # single profile); s = 1 on the shift-only path.
        if xs_row is not None and gamma is not None:
            s = float(np.exp(0.5 * (xs_row @ gamma)))
        else:
            s = 1.0

        y_arr = np.asarray(y_grid, dtype=float).ravel()
        m = y_arr.size
        offset_arr: NDArray[np.float64] | None = (
            _validate_offset(offset, m) if offset is not None else None
        )
        self._warn_if_unverified("confband")
        self._warn_if_laplace_kink_fit("confband")
        V = self._vcov("active")

        B = self.basis.evaluate(y_arr)  # (m, p)
        D = self.basis.derivative(y_arr, order=1)  # (m, p)
        h0 = B @ theta_b  # baseline transformation h_0(y)
        hp0 = D @ theta_b  # baseline derivative h_0'(y)
        # Scaled transformation and its y-derivative: h = h_0·s + x_d·β,
        # h' = h_0'·s.  s = 1 reduces to the shift-only model exactly.
        h = h0 * s
        hp = hp0 * s
        if x_row is not None and beta is not None:
            h = h + float(x_row @ beta)

        if offset_arr is not None:
            h = h + offset_arr

        # Assemble per-grid-point Jacobian J of shape (m, n_par).
        # For scales whose η involves log h', also validate h' > 0.
        if what in ("density", "hazard") and np.any(hp <= 0.0):
            raise RuntimeError(
                "h'(y) <= 0 at at least one grid point — the "
                f"{what} target involves a log h' term and the "
                "confidence-band formula is undefined. Check monotonicity "
                "of the fit or choose a different what."
            )

        dist = _get_dist(self.base_distribution)

        if what in ("trafo", "distribution", "survivor"):
            # η = h = h_0·s + x_d·β.  Jacobian columns, in [θ_b | β | γ] order:
            #   ∂η/∂θ_b = s · B(y)
            #   ∂η/∂β   = x_d                       (broadcast across y_grid)
            #   ∂η/∂γ_k = h_0 · s · 0.5 · x_s,k     (since ∂s/∂γ_k = 0.5·x_s,k·s)
            J = np.empty((m, n_par), dtype=np.float64)
            J[:, :p] = s * B
            if q_d > 0 and x_row is not None:
                J[:, p : p + q_d] = x_row[None, :]
            if q_s > 0 and xs_row is not None:
                J[:, p + q_d :] = (0.5 * s * h0)[:, None] * xs_row[None, :]
            eta = h
        else:
            # "density" or "hazard":
            #   density:  η = log f(h) + log h'
            #   hazard :  η = log f(h) + log h' - log S(h)
            #   ∂/∂h  of log f(h)   = ψ(h)
            #   ∂/∂h  of (-log S(h)) = λ(h) = f(h)/S(h)
            # With h = h_0·s + x_d·β and log h' = log h_0' + 0.5·x_s·γ,
            # the chain rule gives (columns in [θ_b | β | γ] order):
            #   dη/dθ_b = coeff · s · B(y) + D(y) / h_0'
            #   dη/dβ   = coeff · x_d
            #   dη/dγ_k = 0.5 · x_s,k · (coeff · h_0 · s + 1)
            #             └ from log f(h) ┘   └ from log h' ┘
            # with coeff = ψ(h)         (density)
            #      coeff = ψ(h) + λ(h)  (hazard)
            # The "+1" on the γ term is ∂(0.5·x_s·γ)/∂γ_k from log h'.
            psi = -_neg_score(h, dist)  # ψ(h) = d log f(h)/dh
            if what == "hazard":
                # λ(h) = f(h)/S(h); compute in log-space for tail stability.
                lam = _tail_weight(h, dist, survival=True)
                coeff = (
                    np.ones_like(h) if dist.kind == "min_extreme_value" else psi + lam
                )
                if dist.kind == "normal":
                    upper = h >= 0
                    # d log(lambda)/dh = lambda'/lambda avoids lambda-h.
                    coeff[upper] = (
                        _tail_curvature(h[upper], dist, lam[upper], survival=True)
                        / lam[upper]
                    )
            else:
                coeff = psi

            # Empty β/γ blocks are simply skipped (n_par == p when both absent).
            J = np.empty((m, n_par), dtype=np.float64)
            J[:, :p] = coeff[:, None] * (s * B) + D / hp0[:, None]
            if q_d > 0 and x_row is not None:
                J[:, p : p + q_d] = coeff[:, None] * x_row[None, :]
            if q_s > 0 and xs_row is not None:
                J[:, p + q_d :] = (0.5 * (coeff * h0 * s + 1.0))[:, None] * xs_row[
                    None, :
                ]

            if what == "density":
                eta = dist.logpdf(h) + np.log(hp)
            else:  # hazard
                eta = _log_tail_weight(h, dist, survival=True) + np.log(hp)

        # Var(η_i) = J_i · V · J_i^T, vectorised across grid points.  Not
        # clipped: V has passed R's rule in _vcov (ADR 0014, Decision 8), and
        # no fit in the suite or the #252 corpus rounds J V Jᵀ below zero.
        var_eta = np.einsum("ij,jk,ik->i", J, V, J)
        se_eta = np.sqrt(var_eta)

        z = float(norm.ppf(0.5 * (1.0 + level)))
        lo_eta = eta - z * se_eta
        hi_eta = eta + z * se_eta

        if what == "trafo":
            est, lo, hi = eta, lo_eta, hi_eta
        elif what == "distribution":
            est = dist.cdf(h)
            lo = dist.cdf(lo_eta)
            hi = dist.cdf(hi_eta)
        elif what == "survivor":
            est = dist.sf(h)
            # 1 − F is monotone decreasing → swap endpoints
            lo = dist.sf(hi_eta)
            hi = dist.sf(lo_eta)
        else:  # density or hazard: both back-transformed with exp
            est = np.exp(eta)
            lo = np.exp(lo_eta)
            hi = np.exp(hi_eta)

        return cast(
            NDArray[np.float64],
            np.column_stack(
                (
                    np.asarray(est, dtype=np.float64),
                    np.asarray(lo, dtype=np.float64),
                    np.asarray(hi, dtype=np.float64),
                )
            ),
        )

    def aic(self) -> float:
        """Akaike Information Criterion of the fitted model.

        Returns
        -------
        float
            ``AIC = -2 · loglik + 2 · k`` where ``k`` is the number of free
            parameters (``n_free_params_``) and ``loglik`` is the maximised
            log-likelihood.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.

        Notes
        -----
        Lower is better.  The monotonicity inequality ``D @ theta_b >= 0``
        is not counted as a binding equality constraint, so ``k`` is the
        length of ``theta_`` less the fixed coefficients (``OptimizerConfig``
        ``lower``, ``upper`` or ``fixed_params``; ADR 0010) — matching R's
        ``AIC()``, which takes ``k`` from ``logLik(fit)``'s df, the number
        of coefficients not fixed through ``mlt(fixed=)``.  A coefficient
        squeezed between two equal fixed ones, or forced onto one value by the
        pins and the exponential support rows, is fixed too (ADR 0010,
        Decisions 9, 10 and 12); R counts it unless it is written into
        ``fixed=``.

        Examples
        --------
        >>> model = MLT(order=4, support=(0, 1)).fit(y)
        >>> model.aic()
        """
        self._check_is_fitted()
        if self.result_ is None or self.n_free_params_ is None:
            raise RuntimeError("Model state is unexpectedly missing after fitting.")
        return -2.0 * self.result_.log_likelihood + 2.0 * self.n_free_params_

    def bic(self) -> float:
        """Bayesian Information Criterion of the fitted model.

        Returns
        -------
        float
            ``BIC = -2 · loglik + log(n) · k`` where ``n`` is the number of
            observations (``n_obs_``), ``k`` the number of free parameters
            (``n_free_params_``), and ``loglik`` the maximised log-likelihood.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.

        Notes
        -----
        Lower is better.  Penalises additional parameters more heavily than
        :meth:`aic` for ``n > 7``.  ``k`` excludes fixed coefficients, as in
        :meth:`aic` (ADR 0010).  R's ``BIC()`` returns ``NA`` for ``mlt``
        fits (``mlt`` 1.8.4 has no ``nobs()`` method); this is the same
        formula with R's ``logLik`` df.

        Examples
        --------
        >>> model = MLT(order=4, support=(0, 1)).fit(y)
        >>> model.bic()
        """
        self._check_is_fitted()
        if self.result_ is None or self.n_free_params_ is None or self.n_obs_ is None:
            raise RuntimeError("Model state is unexpectedly missing after fitting.")
        return (
            -2.0 * self.result_.log_likelihood
            + math.log(self.n_obs_) * self.n_free_params_
        )

    def simulate(
        self,
        n: int,
        X: NDArray[np.float64] | None = None,
        random_state: int | np.random.Generator | None = None,
        X_scale: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Draw samples from the fitted model via the quantile transformation.

        Samples ``u ~ Uniform(0, 1)`` and returns
        ``predict(u, X, X_scale_new=X_scale, what="quantile")``.

        Parameters
        ----------
        n:
            Number of samples to draw.
        X:
            Covariate matrix of shape ``(n, q)``.  Each row yields one
            conditional draw; must be supplied when the model was fitted
            with covariates.  Pass ``None`` only for covariate-free fits.
        random_state:
            Seed or :class:`numpy.random.Generator` for reproducibility.
        X_scale:
            Scaling-design matrix of shape ``(n, q_s)``.  Required when the
            model was fitted with ``scaling=``; ignored otherwise.  Each
            row yields one heteroskedastic conditional draw via
            ``q_i = h_0⁻¹((Φ⁻¹(u_i) − x_d,i·β) / exp(0.5·x_s,i·γ))``.

        Returns
        -------
        NDArray of shape ``(n,)`` with values in ``basis.support``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``X`` is provided but its number of rows does not equal ``n``,
            or if ``X_scale`` shape is inconsistent with the fit.

        Warns
        -----
        UserWarning
            Every warning of the internal ``predict`` call (the ``h(a|x) < 0``
            exponential support warning, the upper-end bracket saturation,
            the ``|h| > 30`` clip, ...), re-emitted so that it points at the
            caller of ``simulate()``.  The support-atom quantile warning is
            the one exception; see Notes.

        Notes
        -----
        Under ``base_distribution="exponential"`` the fitted distribution has
        a support atom of mass ``F(a|x) = 1 − exp(−h(a|x))`` at the lower
        support end ``y = a`` (ADR 0005, consequence 3).  On the bisection
        quantile path a draw therefore equals ``a`` exactly with probability
        ``F(a|x)``: every ``u < F(a|x)`` inverts to ``a``.  That is correct
        sampling, not a saturation, so the support-atom warning that an
        explicit ``predict(what="quantile")`` emits for ``p < F(a|x)`` is not
        raised here.  Right-censored fits are the exception: their quantiles
        come from the R ``qmlt``-style grid inversion on ``[0, b]``, which
        interpolates instead of returning the atom ``a`` exactly.

        The warnings are captured with :func:`warnings.catch_warnings`, which
        swaps process-global filter state; as with any use of it, concurrent
        calls from several threads may interleave their filters.

        Examples
        --------
        >>> import numpy as np
        >>> from mltpy.basis import BernsteinBasis
        >>> from mltpy.model import ConditionalTransformationModel
        >>> y = np.random.default_rng(0).normal(size=100)
        >>> m = ConditionalTransformationModel(
        ...     BernsteinBasis(order=4, support=(-4.0, 4.0))
        ... ).fit(y)
        >>> m.simulate(5, random_state=0).shape
        (5,)
        """
        self._check_is_fitted()

        if X is not None:
            X_arr = np.asarray(X, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr[:, None]
            if X_arr.shape[0] != n:
                raise ValueError(
                    f"X has {X_arr.shape[0]} rows but n={n}; simulate() "
                    "draws one observation per row of X, so the counts "
                    "must match."
                )
        else:
            X_arr = None

        X_scale_arr: NDArray[np.float64] | None = None
        if X_scale is not None:
            X_scale_arr = np.asarray(X_scale, dtype=float)
            if X_scale_arr.ndim == 1:
                X_scale_arr = X_scale_arr[:, None]
            if X_scale_arr.shape[0] != n:
                raise ValueError(
                    f"X_scale has {X_scale_arr.shape[0]} rows but n={n}; "
                    "simulate() draws one observation per row, so the "
                    "counts must match."
                )

        if isinstance(random_state, np.random.Generator):
            rng = random_state
        else:
            rng = np.random.default_rng(random_state)

        # Clip away from 0/1 to avoid Φ⁻¹(0) = -inf and Φ⁻¹(1) = +inf.
        u = np.clip(rng.uniform(size=n), _SIMULATE_U_EPS, 1.0 - _SIMULATE_U_EPS)
        # Record predict()'s warnings unfiltered, drop the support atom (hit by
        # design, issue #159), and re-emit the rest through the caller's
        # filters, attributed to the caller of simulate().
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            draws = self.predict(
                u, X_new=X_arr, X_scale_new=X_scale_arr, what="quantile"
            )
        for w in caught:
            if not issubclass(w.category, _SupportAtomWarning):
                warnings.warn(w.message, w.category, stacklevel=2)
        return draws

    def plot(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None = None,
        ax: object = None,
    ) -> object:
        """Plot the estimated CDF and density.

        For non-interacting models, draws a single CDF/density curve over
        ``y`` (covariates are ignored — the unconditional baseline is shown).
        For :class:`InteractionBasis` models, draws one CDF curve and one
        density curve per row of ``X`` on a shared y-axis.

        Parameters
        ----------
        y:
            Response values at which to evaluate the model.  Must lie within
            ``basis.support``.
        X:
            Required for :class:`InteractionBasis` models: a 2-D matrix whose
            rows are the representative covariate values at which to draw the
            conditional curves.  Ignored for non-interacting models.
        ax:
            Optional 2-tuple ``(ax_cdf, ax_pdf)`` of ``matplotlib.axes.Axes``,
            or a single ``matplotlib.axes.Axes`` instance.  If a single axes
            is given, only the CDF is plotted.  If ``None``, a new figure
            with two subplots is created automatically.

        Returns
        -------
        list of matplotlib.axes.Axes, or matplotlib.axes.Axes
            ``[ax_cdf, ax_pdf]`` if two panels are plotted, otherwise the
            single ``ax_cdf``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ImportError
            If matplotlib is not installed.
        ValueError
            If ``X`` is not provided for an interacting model, or if it
            cannot be interpreted as a 2-D array.
        TypeError
            If ``ax`` is provided but cannot be unpacked into two axes nor
            used as a single axes.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "matplotlib is required for plot(). "
                "Install with: pip install 'mltpy[plots]'"
            ) from exc

        self._check_is_fitted()
        y_arr = np.asarray(y, dtype=float).ravel()
        y_sorted = np.sort(y_arr)

        is_interaction = isinstance(self.basis, InteractionBasis)
        X_rows: NDArray[np.float64] | None = None
        if is_interaction:
            if X is None:
                raise ValueError(
                    "plot() on an InteractionBasis model requires X — a 2-D "
                    "matrix whose rows are the representative covariate "
                    "values at which to draw conditional curves."
                )
            X_rows = np.asarray(X, dtype=float)
            if X_rows.ndim == 1:
                X_rows = X_rows[:, None]
            if X_rows.ndim != 2:
                raise ValueError(
                    f"plot(): X must be 1-D or 2-D; got {X_rows.ndim}-D array."
                )

        if ax is not None:
            if isinstance(ax, tuple) and len(ax) == 2:
                ax_cdf, ax_pdf = ax
            elif hasattr(ax, "plot"):
                ax_cdf = ax
                ax_pdf = None
            else:
                raise TypeError(
                    "ax must be a 2-tuple (ax_cdf, ax_pdf) or a single Axes"
                )
            fig = None
        else:
            fig, (ax_cdf, ax_pdf) = plt.subplots(1, 2, figsize=(10, 4))

        if is_interaction:
            assert X_rows is not None
            m = y_sorted.shape[0]
            for x_row in X_rows:
                X_rep = np.broadcast_to(x_row, (m, x_row.shape[0])).astype(float)
                cdf = self.predict(y_sorted, X_new=X_rep, what="distribution")
                ax_cdf.plot(y_sorted, cdf, label=f"x={np.round(x_row, 3).tolist()}")
                if ax_pdf is not None:
                    pdf = self.predict(y_sorted, X_new=X_rep, what="density")
                    ax_pdf.plot(y_sorted, pdf, label=f"x={np.round(x_row, 3).tolist()}")
            ax_cdf.legend(fontsize="small")
            if ax_pdf is not None:
                ax_pdf.legend(fontsize="small")
        else:
            cdf = self.predict(y_sorted, what="distribution")
            ax_cdf.plot(y_sorted, cdf)
            if ax_pdf is not None:
                pdf = self.predict(y_sorted, what="density")
                ax_pdf.plot(y_sorted, pdf)

        ax_cdf.set_xlabel("y")
        ax_cdf.set_ylabel("F(y|x)" if is_interaction else "F(y)")
        ax_cdf.set_title(f"{type(self).__name__} — CDF")
        if ax_pdf is not None:
            ax_pdf.set_xlabel("y")
            ax_pdf.set_ylabel("f(y|x)" if is_interaction else "f(y)")
            ax_pdf.set_title(f"{type(self).__name__} — Density")

        if fig is not None:
            fig.tight_layout()

        if ax_pdf is None:
            return ax_cdf
        return [ax_cdf, ax_pdf]

    def __repr__(self) -> str:
        name = type(self).__name__
        order = self.basis.order
        cens = self.censoring if self.censoring is not None else CensoringType.NONE
        censoring = cens.name
        if self.is_fitted_:
            if self.result_ is None:
                raise RuntimeError(
                    "Result (result_) is unexpectedly missing after fitting."
                )
            ll = self.result_.log_likelihood
            return (
                f"{name}(order={order}, censoring={censoring}, "
                f"fitted=True, ll={ll:.2f})"
            )
        return f"{name}(order={order}, censoring={censoring}, fitted=False)"


# ---------------------------------------------------------------------------
# MLT — convenience subclass
# ---------------------------------------------------------------------------


class MLT(ConditionalTransformationModel):
    """Most Likely Transformation — convenience interface.

    A :class:`ConditionalTransformationModel` with an explicit ``order`` and
    ``support`` parameter instead of a pre-built ``BernsteinBasis``.

    Parameters
    ----------
    order:
        Polynomial degree of the Bernstein basis.  Defaults to 6.
    support:
        Closed interval ``(a, b)`` with ``a < b``.  Defaults to ``(0, 1)``.
    censoring:
        Censoring type of the response data.
    optimizer_config:
        Optimisation settings.

    Examples
    --------
    >>> model = MLT(order=6, support=(0, 100))
    >>> model.fit(y)
    >>> cdf = model.predict(y_new, what="distribution")
    """

    def __init__(
        self,
        order: int = 6,
        support: tuple[float, float] = (0.0, 1.0),
        censoring: CensoringType = CensoringType.NONE,
        optimizer_config: OptimizerConfig | None = None,
        base_distribution: BaseDistribution = "normal",
        scaling: NDArray[np.float64] | None = None,
    ) -> None:
        basis = BernsteinBasis(order=order, support=support)
        super().__init__(
            basis=basis,
            censoring=censoring,
            optimizer_config=optimizer_config,
            base_distribution=base_distribution,
            scaling=scaling,
        )
        # Store for repr
        self._order = order
        self._support = support

    def __repr__(self) -> str:
        cens = self.censoring if self.censoring is not None else CensoringType.NONE
        censoring = cens.name
        if self.is_fitted_:
            if self.result_ is None:
                raise RuntimeError(
                    "Result (result_) is unexpectedly missing after fitting."
                )
            ll = self.result_.log_likelihood
            return (
                f"MLT(order={self._order}, support={self._support}, "
                f"censoring={censoring}, fitted=True, ll={ll:.2f})"
            )
        return (
            f"MLT(order={self._order}, support={self._support}, "
            f"censoring={censoring}, fitted=False)"
        )


# ---------------------------------------------------------------------------
# Likelihood-ratio test (anova)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnovaResult:
    """Result of a likelihood-ratio test comparing nested models.

    Models are sorted by ``n_params`` ascending (reduced → full).  For each
    model after the first, the entry at the same index gives the LR
    statistic comparing it to the *previous* model in the sequence.

    Parameters
    ----------
    model_names : tuple[str, ...]
        Display names of the compared models, in the same order as the rows.
    n_params : tuple[int, ...]
        Number of free parameters per model.
    log_lik : tuple[float, ...]
        Maximised log-likelihood per model.
    df : tuple[int | None, ...]
        Degrees of freedom for each pairwise test (``None`` for the first
        row, which has no predecessor).
    deviance : tuple[float | None, ...]
        Likelihood-ratio statistic ``D = 2·(loglik_full − loglik_reduced)``
        for each pairwise test (``None`` for the first row).
    p_value : tuple[float | None, ...]
        Right-tail probability of the chi-squared distribution with the
        corresponding degrees of freedom (``None`` for the first row).
    """

    model_names: tuple[str, ...]
    n_params: tuple[int, ...]
    log_lik: tuple[float, ...]
    df: tuple[int | None, ...]
    deviance: tuple[float | None, ...]
    p_value: tuple[float | None, ...]

    def __repr__(self) -> str:
        w = max(max(len(n) for n in self.model_names), len("Model"))
        header = (
            f"{'Model':<{w}} {'n_par':>5} {'logLik':>12} "
            f"{'df':>4} {'Deviance':>12} {'Pr(>Chisq)':>12}"
        )
        rows = [header, "-" * len(header)]
        for i in range(len(self.model_names)):
            df_str = "" if self.df[i] is None else str(self.df[i])
            dev_str = "" if self.deviance[i] is None else f"{self.deviance[i]:>12.4f}"
            p_str = "" if self.p_value[i] is None else f"{self.p_value[i]:>12.4g}"
            rows.append(
                f"{self.model_names[i]:<{w}} "
                f"{self.n_params[i]:>5} "
                f"{self.log_lik[i]:>12.4f} "
                f"{df_str:>4} "
                f"{dev_str:>12} "
                f"{p_str:>12}"
            )
        return "\n".join(rows)


@dataclass(frozen=True)
class WaldTestResult:
    """Result of a Wald test for linear restrictions on model parameters.

    Parameters
    ----------
    statistic : float
        Wald chi-squared statistic ``W = (Rθ - r)^T [R V R^T]^{-1} (Rθ - r)``.
    df : int
        Degrees of freedom (number of restrictions, i.e. number of rows in ``R``).
    p_value : float
        Right-tail probability ``Pr(χ²(df) > W)``.
    vcov_type : str
        Which variance–covariance matrix was used: ``"information"`` or
        ``"sandwich"``.
    """

    statistic: float
    df: int
    p_value: float
    vcov_type: str

    def __repr__(self) -> str:
        return (
            f"Wald test ({self.vcov_type} vcov)\n"
            f"  W = {self.statistic:.4f}, df = {self.df}, "
            f"p-value = {self.p_value:.4g}"
        )


def anova(*models: ConditionalTransformationModel) -> AnovaResult:
    """Likelihood-ratio test for a sequence of nested transformation models.

    Models are sorted internally by their number of free parameters
    (``n_free_params_``) in ascending order, and pairwise LR statistics are
    computed against the immediately smaller model.  The user is responsible
    for ensuring the models are *actually* nested (fitted on the same data
    with the smaller's parameter space contained in the larger's).  Sample
    size is checked; structural nesting is not.

    Parameters
    ----------
    *models:
        Two or more fitted :class:`ConditionalTransformationModel` instances.

    Returns
    -------
    AnovaResult
        See :class:`AnovaResult` for the column layout.

    Raises
    ------
    ValueError
        If fewer than two models are passed; if any model is not fitted; if
        the models were fitted on different sample sizes; or if two
        consecutive models (after sorting) have the same number of free
        parameters (cannot be nested).

    Notes
    -----
    The test statistic is ``D = 2·(loglik_full − loglik_reduced)``, which is
    asymptotically ``χ²_df`` with ``df = k_full − k_reduced`` under the null
    hypothesis that the reduced model is correct.  Mirrors R's
    ``anova.mlt``.

    Examples
    --------
    >>> small = MLT(order=3, support=(0, 1)).fit(y)
    >>> large = MLT(order=6, support=(0, 1)).fit(y)
    >>> print(anova(small, large))
    """
    if len(models) < 2:
        raise ValueError(
            f"anova() requires at least 2 models, received: {len(models)}."
        )
    for i, m in enumerate(models):
        if not m.is_fitted_:
            raise ValueError(f"Model #{i} is not fitted. Call fit() before anova().")

    n_obs_ref = models[0].n_obs_
    for i, m in enumerate(models):
        if m.n_obs_ != n_obs_ref:
            raise ValueError(
                f"Models must be fitted on the same sample size. "
                f"Model #0 has n={n_obs_ref}, model #{i} has n={m.n_obs_}."
            )

    # Label each model by its caller-input position *before* sorting, so that
    # row labels in the output table point back to the argument the user
    # actually passed. Without this, anova(large, small) would print the
    # smaller model as "#1" because sort moves it to row 0.
    indexed = list(enumerate(models))
    ordered_indexed = sorted(indexed, key=lambda im: cast(int, im[1].n_free_params_))
    ordered = [m for _, m in ordered_indexed]

    names = tuple(f"{type(m).__name__}#{i}" for i, m in ordered_indexed)
    n_params = tuple(cast(int, m.n_free_params_) for m in ordered)
    log_lik = tuple(cast(OptimizationResult, m.result_).log_likelihood for m in ordered)

    df: list[int | None] = [None]
    deviance: list[float | None] = [None]
    p_value: list[float | None] = [None]
    for i in range(1, len(ordered)):
        ddf = n_params[i] - n_params[i - 1]
        if ddf <= 0:
            raise ValueError(
                "Consecutive models must have strictly different parameter "
                f"counts (model {i - 1}: k={n_params[i - 1]}, "
                f"model {i}: k={n_params[i]})."
            )
        d = 2.0 * (log_lik[i] - log_lik[i - 1])
        if d < 0.0:
            warnings.warn(
                f"anova: deviance between model {i - 1} "
                f"(k={n_params[i - 1]}, ll={log_lik[i - 1]:.4f}) and "
                f"model {i} (k={n_params[i]}, ll={log_lik[i]:.4f}) is "
                f"negative (D={d:.4g}).  The larger model fits worse — "
                "possible causes: models are not nested, or the larger "
                "model failed to converge.  The p-value is computed with "
                "D clamped to 0 and is not meaningful.",
                UserWarning,
                stacklevel=2,
            )
        # Negative deviance can occur if the larger model failed to converge
        # to a strictly higher likelihood; clamp at 0 for the chi2 tail.
        d_clamped = max(d, 0.0)
        df.append(ddf)
        deviance.append(d)
        p_value.append(float(chi2.sf(d_clamped, ddf)))

    return AnovaResult(
        model_names=names,
        n_params=n_params,
        log_lik=log_lik,
        df=tuple(df),
        deviance=tuple(deviance),
        p_value=tuple(p_value),
    )
