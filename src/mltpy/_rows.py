"""The constraint rows and pins of one fit (#296).

:class:`FitRows` is built once per fit, by the fit's problem builder
(``optimizer._ShiftProblem.build`` or ``_InteractionProblem.build``; each
profile refit builds its own, and the ADR 0016 fallback reuses its fit's,
#297). It derives
the fixed coefficients of ADR 0010 (user pins, squeezed, forced) and the
reduced row set from them; the gate, the active-set polish and every solver
path take their views from it and build no rows themselves.

The feasible-range LPs of ADR 0010, Decisions 10–12, live here too; the
fitted model reads them for its fixed set and its profile bounds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import LinearConstraint, NonlinearConstraint, linprog

from mltpy.constraints import (
    ConstraintMatrices,
    MonotonicityConstraint,
    ScaledSupportConstraint,
    _constraint_parts,
    _ConstraintParts,
    build_constraint_matrices_interaction,
    fixed_only_rows,
)

if TYPE_CHECKING:
    from mltpy.basis import InteractionBasis


def _validate_parameter_pins(
    n_params: int,
    total_params: int,
    *,
    fixed_params: Mapping[int, float] | None,
    lower: float | None,
    upper: float | None,
) -> None:
    """Reject conflicting equality pins before constructing a solver problem.

    ``fixed_params``, ``lower`` and ``upper`` are those of
    :class:`~mltpy.optimizer.OptimizerConfig`.
    """
    pins = dict(fixed_params or {})
    bad = sorted(i for i in pins if not (0 <= i < total_params))
    if bad:
        raise ValueError(
            f"fixed_params indices must lie in [0, {total_params}); "
            f"got out-of-range indices {bad}."
        )
    for i, fixed_value in pins.items():
        if not np.isfinite(fixed_value):
            raise ValueError(f"fixed_params[{i}] must be finite, got {fixed_value}.")
    for i, name, value in (
        (0, "lower", lower),
        (n_params - 1, "upper", upper),
    ):
        if value is not None:
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}.")
            if i in pins and pins[i] != value:
                raise ValueError(
                    f"fixed_params[{i}] must equal {name}={value}, got {pins[i]}."
                )
            pins[i] = value
    basis_indices = sorted(i for i in pins if i < n_params)
    for left, right in zip(basis_indices, basis_indices[1:]):
        if pins[left] > pins[right]:
            raise ValueError(
                "lower, upper and fixed_params must preserve monotonicity: "
                f"expected theta[{left}] <= theta[{right}], "
                f"got {pins[left]} > {pins[right]}."
            )


def _user_pins(
    n_params: int,
    *,
    fixed_params: Mapping[int, float] | None,
    lower: float | None,
    upper: float | None,
) -> dict[int, float]:
    """The pins the user wrote: ``fixed_params``, ``lower`` and ``upper``.

    ``lower`` pins θ[0] and ``upper`` θ[n_params − 1]; with validated pins
    (:func:`_validate_parameter_pins`) a ``fixed_params`` entry there has the
    same value.
    """
    pins = {int(i): float(v) for i, v in (fixed_params or {}).items()}
    if lower is not None:
        pins[0] = float(lower)
    if upper is not None:
        pins[n_params - 1] = float(upper)
    return pins


def _squeezed_coefficients(pins: dict[int, float], n_params: int) -> dict[int, float]:
    """The free basis coefficients that monotonicity forces onto a pin value.

    Monotonicity orders the basis coefficients,
    :math:`\\theta_0 \\le \\dots \\le \\theta_{p-1}`, on every non-interaction
    fit.  A free basis coefficient :math:`\\theta_k` between two consecutive
    fixed basis coefficients of equal value (:math:`l < k < r`,
    :math:`c_l = c_r = c`) satisfies :math:`c \\le \\theta_k \\le c`, so
    :math:`\\theta_k = c` on the whole feasible set (ADR 0010, Decision 9).
    Left as inequality rows, its two monotonicity rows restrict to
    :math:`e_k` and :math:`-e_k` on the free coordinates, a rank-deficient
    active Jacobian that the gate reports ``inconclusive`` (issue #245).

    Parameters
    ----------
    pins:
        ``{index: value}`` of the user's pins, monotone on the basis block
        (:func:`_validate_parameter_pins`).
    n_params:
        Number of basis coefficients, ``basis.order + 1``.

    Returns
    -------
    dict[int, float]
        The squeezed coefficients, none of them in ``pins``; empty when no two
        consecutive fixed basis coefficients with a free one between them are
        equal.
    """
    basis_pins = sorted(i for i in pins if i < n_params)
    squeezed: dict[int, float] = {}
    for left, right in zip(basis_pins, basis_pins[1:], strict=False):
        if right - left > 1 and pins[left] == pins[right]:
            squeezed.update(dict.fromkeys(range(left + 1, right), pins[left]))
    return squeezed


# ADR 0010 Decision 10: a coefficient whose feasible range is at most this
# wide, relative to max(1, |c|), is forced onto c.
_FORCED_RANGE_TOL = 1e-8
# The library's own LP tolerances, as for the gate's MFCQ LP (ADR 0015).
_RANGE_LP_OPTIONS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}

_LinearRows = tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True, eq=False)
class _ScaledRows:
    """The range-LP data of a fit with nonlinear scaled support rows.

    ADR 0010, Decision 12. The scaled exponential support rows
    ``θ0·fᵢ + x_d,i·β ≥ −offsetᵢ``, ``fᵢ = exp(0.5·x_s,i·γ)`` (ADR 0005), are
    nonlinear in γ, so :func:`_feasible_ranges` builds their linear
    relaxation for the pins at hand (:func:`_scaled_ranges`).

    Attributes
    ----------
    monotone:
        ``(A, b)``: the padded monotonicity rows ``A θ ≥ b``, as
        :class:`FitRows` builds them, before any pin is applied.
    support:
        The nonlinear support block (its design, scaling design and offset).
    """

    monotone: _LinearRows
    support: ScaledSupportConstraint


_RangeRows = _LinearRows | _ScaledRows


def _range_rows(
    n_params: int,
    total_params: int,
    *,
    nonneg_lower: bool,
    X: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    q_s: int,
    X_scale: NDArray[np.float64] | None,
) -> _RangeRows | None:
    """The rows of the feasible-range LP of a fit with exponential support rows.

    These are the rows of ADR 0010, Decisions 10–12, as :class:`FitRows`
    builds them, before any pin is applied.

    Parameters
    ----------
    n_params, total_params:
        Basis and full parameter counts.
    nonneg_lower:
        ``True`` for the exponential base, the only one with support rows.
    X, offset, q_s, X_scale:
        As for :func:`~mltpy.constraints.build_constraint_matrices`.

    Returns
    -------
    tuple, _ScaledRows or None
        ``(A, b)``, the padded monotonicity rows stacked over the linear
        support rows ``h(a|x_i) ≥ −offset_i``, when those rows are linear
        (Decision 10); :class:`_ScaledRows` when they are nonlinear in γ
        (ADR 0005, Decision 2; ADR 0010, Decision 12); ``None`` for a base
        other than exponential.
    """
    if not nonneg_lower:
        return None
    cm = _constraint_parts(
        n_params,
        total_params=total_params,
        nonneg_lower=True,
        X=X,
        offset=offset,
        q_s=q_s,
        X_scale=X_scale,
    ).matrices()
    if cm.nonlinear_ineq is not None:
        return _ScaledRows((cm.A_ineq, cm.b_ineq), cm.nonlinear_ineq)
    if cm.A_ineq.shape[0] <= max(n_params - 1, 0):
        return None
    return cm.A_ineq, cm.b_ineq


def _linear_support_rows(
    n_params: int,
    total_params: int,
    *,
    nonneg_lower: bool,
    X: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    q_s: int,
    X_scale: NDArray[np.float64] | None,
) -> _LinearRows | None:
    """The linear rows ``A θ ≥ b`` of a fit with linear exponential support rows.

    :func:`_range_rows` where its rows are linear (ADR 0010, Decisions 10
    and 11); ``None`` for a base other than exponential and for scaled
    support rows that are nonlinear in γ (ADR 0005, Decision 2).
    """
    rows = _range_rows(
        n_params,
        total_params,
        nonneg_lower=nonneg_lower,
        X=X,
        offset=offset,
        q_s=q_s,
        X_scale=X_scale,
    )
    return rows if isinstance(rows, tuple) else None


# A linear programme ``A_ub x ≤ b_ub`` over the free columns, with the map
# from parameter index to column; ``None`` when a constant row is broken.
_RangeLP = tuple[NDArray[np.float64], NDArray[np.float64], dict[int, int]]


def _range_lp(
    A: NDArray[np.float64], b: NDArray[np.float64], pins: dict[int, float]
) -> _RangeLP | None:
    """``A z ≥ b`` with the pins substituted, as HiGHS's ``A_ub z ≤ b_ub``.

    Rows that are zero on every free coordinate are constant and are left
    out; identical rows are merged. Both steps leave the feasible set
    unchanged. ``None`` when a constant row is broken, so that no point is
    feasible (the builders raise ``ConstantRowError`` for it, ADR 0010,
    Decision 7). Pin indices are columns of ``A``.
    """
    total = A.shape[1]
    fixed = np.zeros(total, dtype=bool)
    theta_c = np.zeros(total, dtype=np.float64)
    if pins:
        fixed[list(pins)] = True
        theta_c[list(pins)] = list(pins.values())
    A_free = A[:, ~fixed]
    rhs = b - A @ theta_c
    varying = np.any(A_free != 0.0, axis=1)
    if np.any(rhs[~varying] > 0.0):
        return None
    reduced = np.unique(np.column_stack([A_free[varying], rhs[varying]]), axis=0)
    column = {int(k): i for i, k in enumerate(np.flatnonzero(~fixed))}
    return -reduced[:, :-1], -reduced[:, -1], column


def _lp_end(lp: _RangeLP | None, j: int, sense: float) -> float | None:
    """``min`` (``sense = 1``) or ``max`` (``sense = −1``) of column ``j``.

    ``−sense·inf`` where the LP is unbounded, where column ``j`` touches no
    row, or where HiGHS fails; ``None`` where the LP is infeasible.
    """
    if lp is None:
        return None
    A_lp, b_lp, column = lp
    i = column[j]
    if not A_lp[:, i].any():
        return -sense * np.inf
    cost = np.zeros(A_lp.shape[1], dtype=np.float64)
    cost[i] = sense
    res = linprog(
        cost,
        A_ub=A_lp,
        b_ub=b_lp,
        bounds=(None, None),
        method="highs",
        options=_RANGE_LP_OPTIONS,
    )
    if res.status == 0:
        return sense * float(res.fun)
    if res.status == 2:
        return None
    return -sense * np.inf


def _feasible_ranges(
    pins: dict[int, float], rows: _RangeRows, indices: list[int]
) -> dict[int, tuple[float, float]]:
    """Feasible range of each free coefficient in ``indices`` (ADR 0010).

    The *feasible range* of θ_j is ``[min θ_j, max θ_j]`` over the feasible
    set with the fixed coefficients held, ``θ_F = c_F``.

    With linear rows ``A θ ≥ b`` (Decision 10), each end is a linear
    programme over the free coordinates ``x``:

        min / max  x_j   s.t.   A_free x ≥ b − A_F c_F,

    solved by HiGHS. Rows that are zero on every free coordinate are
    constant and are left out; identical rows are merged. Both steps leave
    the feasible set unchanged. Scaled support rows, which are nonlinear,
    give ends that enclose the range instead (Decision 12,
    :func:`_scaled_ranges`).

    Parameters
    ----------
    pins:
        ``{index: value}`` of the fixed coefficients.
    rows:
        ``(A, b)`` or :class:`_ScaledRows` from :func:`_range_rows`.
    indices:
        Free coefficients whose range is wanted.

    Returns
    -------
    dict[int, tuple[float, float]]
        ``{j: (lo, hi)}``. An end is ``−inf`` / ``inf`` where the LP is
        unbounded, and also where it is not solved to optimality
        (infeasible pins, or a HiGHS failure): an understated range is never
        wrong, since nothing is forced on it and a profile is not clipped.
        A coefficient that no row touches, such as a γ of linear rows, has
        ``(−inf, inf)``.
    """
    if isinstance(rows, _ScaledRows):
        return _scaled_ranges(pins, rows, indices)
    A, b = rows
    lp = _range_lp(A, b, pins)
    out: dict[int, tuple[float, float]] = {}
    for j in indices:
        lo, hi = _lp_end(lp, j, 1.0), _lp_end(lp, j, -1.0)
        out[j] = (-np.inf if lo is None else lo, np.inf if hi is None else hi)
    return out


def _scaled_ranges(
    pins: dict[int, float], rows: _ScaledRows, indices: list[int]
) -> dict[int, tuple[float, float]]:
    """Ranges that enclose the feasible ranges under scaled support rows.

    ADR 0010, Decision 12. Split γ into its fixed components γ_F and free
    components γ_R, and let ``κᵢ = exp(0.5·x_s,i,F·γ_F)`` (1 when no γ is
    fixed).

    * With every γ fixed (R empty) the rows ``κᵢ·θ0 + x_d,i·β ≥ −offsetᵢ``
      are exactly linear, and Decision 10 applies to them as written.
    * Otherwise, for θ0 ≤ 0, ``e^u ≥ 1 + u`` gives
      ``θ0·fᵢ ≤ κᵢ·θ0 + 0.5·κᵢ·x_s,i,R·δ`` with ``δ = θ0·γ_R``. Every
      feasible point with θ0 ≤ 0 is then a point of the *relaxed rows*

          κᵢ·θ0 + 0.5·κᵢ·x_s,i,R·δ + x_d,i·β ≥ −offsetᵢ,   θ0 ≤ 0,

      with δ ∈ ℝ^{|R|} free, which enter the LP with monotonicity and the
      pins. Ranges over the relaxed set enclose the true ones, and the
      relaxation is exact at γ_R = 0.

      - The lower end of a basis coefficient θ_k is min(L₋, L₊): L₋ is
        min θ_k over the relaxed rows, L₊ over monotonicity, the pins and
        θ0 ≥ 0. An infeasible LP contributes +∞; if both are infeasible the
        end is unknown (−∞).
      - Upper ends of basis coefficients come from monotonicity and the
        pins alone: a support row has the positive factor κᵢ·fᵢ on θ0 and
        no entry on θ1, …, θ_{p−1}, so it never bounds them above.
      - β's range comes from the relaxed rows only when every feasible
        point has θ0 ≤ 0, i.e. when max θ0 over monotonicity and the pins
        is ≤ 0.
      - γ_R's range is ``[δ_hi/a, δ_lo/a]`` componentwise, and only when θ0
        is fixed at a < 0 (then δ = a·γ_R exactly). At a = 0 the rows do
        not involve γ, and with θ0 free δ/θ0 is unbounded, so the range is
        unknown in both cases.

    Every other end is unknown, ``(−inf, inf)``. Parameters and return value
    as for :func:`_feasible_ranges`.
    """
    g = rows.support
    p, q_d = g.n_params, g.q_d
    total = g.n_total
    A_mono, b_mono = rows.monotone
    gamma = [p + q_d + k for k in range(g.q_s)]
    fixed_g = [k for k in range(g.q_s) if gamma[k] in pins]
    free_g = [k for k in range(g.q_s) if gamma[k] not in pins]
    gamma_f = np.array([pins[gamma[k]] for k in fixed_g], dtype=np.float64)
    kappa = np.exp(0.5 * (g.X_scale[:, fixed_g] @ gamma_f))
    support = np.zeros((g.n_rows, total), dtype=np.float64)
    support[:, 0] = kappa
    support[:, p : p + q_d] = g.X
    if not free_g:
        A = np.vstack([A_mono, support])
        b = np.concatenate([b_mono, -g.offset])
        return _feasible_ranges(pins, (A, b), indices)

    m = len(free_g)
    e0 = np.zeros((1, total + m), dtype=np.float64)
    e0[0, 0] = 1.0
    A_pad = np.hstack([A_mono, np.zeros((A_mono.shape[0], m))])
    delta = 0.5 * kappa[:, None] * g.X_scale[:, free_g]
    relaxed = _range_lp(
        np.vstack([A_pad, np.hstack([support, delta]), -e0]),
        np.concatenate([b_mono, -g.offset, [0.0]]),
        pins,
    )
    plus = _range_lp(np.vstack([A_pad, e0]), np.concatenate([b_mono, [0.0]]), pins)
    mono = _range_lp(A_pad, b_mono, pins)
    theta0_max = pins[0] if 0 in pins else _lp_end(mono, 0, -1.0)
    nonpositive = theta0_max is not None and theta0_max <= 0.0
    a = pins.get(0)

    def relaxed_range(column: int) -> tuple[float, float]:
        lo, hi = _lp_end(relaxed, column, 1.0), _lp_end(relaxed, column, -1.0)
        if lo is None or hi is None:
            return -np.inf, np.inf
        return lo, hi

    unknown = (-np.inf, np.inf)
    out: dict[int, tuple[float, float]] = {}
    for j in indices:
        if j < p:
            ends = [
                v
                for v in (_lp_end(relaxed, j, 1.0), _lp_end(plus, j, 1.0))
                if v is not None
            ]
            hi = _lp_end(mono, j, -1.0)
            out[j] = (min(ends) if ends else -np.inf, np.inf if hi is None else hi)
        elif j < p + q_d:
            out[j] = relaxed_range(j) if nonpositive else unknown
        elif a is not None and a < 0.0:
            d_lo, d_hi = relaxed_range(total + free_g.index(j - p - q_d))
            out[j] = (d_hi / a, d_lo / a)
        else:
            out[j] = unknown
    return out


def _forced_pass(
    pins: dict[int, float], rows: _RangeRows, n_params: int
) -> dict[int, float]:
    """One pass of Decision 10's width rule over every free coefficient."""
    total = rows.support.n_total if isinstance(rows, _ScaledRows) else rows[0].shape[1]
    ranges = _feasible_ranges(pins, rows, [j for j in range(total) if j not in pins])
    forced: dict[int, float] = {}
    for j, (lo, hi) in ranges.items():
        if not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        if j < n_params:
            right = [i for i in pins if j < i < n_params]
            if not right:
                continue
            c = float(pins[min(right)])
        else:
            # + 0.0 turns the −0.0 of a forced γ = 0/a into 0.0.
            c = 0.5 * (lo + hi) + 0.0
        if hi - lo <= _FORCED_RANGE_TOL * max(1.0, abs(c)):
            forced[j] = c
    return forced


def _forced_coefficients(
    pins: dict[int, float], rows: _RangeRows, n_params: int
) -> dict[int, float]:
    """The free coefficients the pins and support rows force onto one value.

    ADR 0010, Decisions 10 and 12: a free coefficient whose feasible range
    (:func:`_feasible_ranges`) ``[lo, hi]`` satisfies
    ``hi − lo ≤ 1e-8 · max(1, |c|)`` is a fixed coefficient, pinned to c.

    * A basis coefficient θ_j is bounded above only through monotonicity,
      since a support row has a positive entry on θ_0 and none on
      θ_1, …, θ_{p−1}. So ``hi`` is its nearest fixed basis neighbour to
      the right, ``c = c_r``, and c is exactly a pin value.
    * Any other coefficient takes the midpoint ``c = (lo + hi) / 2``: a
      shift coefficient β, and, on scaled support rows with θ0 fixed at
      a < 0, a scaling coefficient γ_k, whose midpoint is ``d_k/a`` with
      ``d_k`` the midpoint of δ_k's range. A row it makes constant is then
      checked against the gate's feasibility tolerance (``forced=`` of the
      constraint builders), not exactly.

    On scaled support rows a first pass that forces θ0 is followed by one
    more with θ0 (and every coefficient forced so far) pinned, since only
    then does γ get a range (Decision 12). A γ of linear rows is never
    forced: no linear row has a non-zero entry on it.

    Parameters
    ----------
    pins:
        ``{index: value}`` of the user's and squeezed pins.
    rows:
        ``(A, b)`` or :class:`_ScaledRows` from :func:`_range_rows`.
    n_params:
        Number of basis coefficients.

    Returns
    -------
    dict[int, float]
        The forced coefficients, none of them in ``pins``; empty without a
        pin (monotonicity leaves the top basis coefficient free above, so
        nothing can be forced and no LP runs).
    """
    if not pins:
        return {}
    forced = _forced_pass(pins, rows, n_params)
    if isinstance(rows, _ScaledRows) and 0 in forced:
        later = _forced_pass({**pins, **forced}, rows, n_params)
        forced.update(later)
    return forced


def _parameter_pins(
    n_params: int,
    rows: _RangeRows | None = None,
    *,
    fixed_params: Mapping[int, float] | None,
    lower: float | None,
    upper: float | None,
) -> dict[int, float]:
    """The coefficients a fit pins on a non-interaction basis.

    These are the *fixed coefficients* of ADR 0010: ``fixed_params``, then
    ``lower`` on θ[0] and ``upper`` on θ[n_params − 1], then every free basis
    coefficient that monotonicity squeezes between two of them of equal value
    (Decision 9, :func:`_squeezed_coefficients`), then, on a fit with
    exponential support rows, every coefficient that the pins and those rows
    force onto one value (Decisions 10 and 12, :func:`_forced_coefficients`).
    Inference conditions on them (zero covariance, no interval, no degree of
    freedom). The interaction path pins nothing.

    Parameters
    ----------
    n_params:
        Number of basis coefficients, ``basis.order + 1``.
    rows:
        The fit's range rows (:func:`_range_rows`), or ``None`` (default)
        when it has no exponential support rows; then no coefficient is
        forced and the result depends on the user's pins alone.
    fixed_params, lower, upper:
        The pins of :class:`~mltpy.optimizer.OptimizerConfig`, validated by
        :func:`_validate_parameter_pins` when a fit uses them, so a
        ``fixed_params`` entry on index 0 or ``n_params − 1`` equals
        ``lower`` / ``upper``.

    Returns
    -------
    dict[int, float]
        ``{index: value}`` into the full ``[θ_b | β | γ]`` vector; empty when
        nothing is pinned.
    """
    pins = _user_pins(n_params, fixed_params=fixed_params, lower=lower, upper=upper)
    pins.update(_squeezed_coefficients(pins, n_params))
    if rows is not None:
        pins.update(_forced_coefficients(pins, rows, n_params))
    return pins


def _fixed_params_split(
    fixed_params: dict[int, float],
    total_params: int,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """Split a validated ``fixed_params`` mapping into index/value arrays.

    Used by the SLSQP / trust-constr paths (:attr:`FitRows.scipy_split`) to
    reduce the problem to its free subvector (issue #86).  The auglag path
    keeps the equality-row treatment introduced in #85; inference conditions
    on the pins through the fitted model's fixed indices on both paths (ADR
    0010).

    Parameters
    ----------
    fixed_params:
        ``{index: value}`` pin mapping.  Caller is expected to gate on falsy
        values (``if fixed_params:``) so an empty dict never reaches
        this function. Validated (:func:`_validate_parameter_pins`) before
        dispatch.
    total_params:
        Length of the full parameter vector ``[theta_b | beta | gamma]``.

    Returns
    -------
    tuple
        ``(free_idx, fixed_idx, fixed_vals)``:

        * ``free_idx`` — sorted ``np.intp`` indices NOT pinned.
        * ``fixed_idx`` — sorted ``np.intp`` indices that ARE pinned.
        * ``fixed_vals`` — pin values in the same order as ``fixed_idx``.

    """
    fixed_idx = np.array(sorted(fixed_params.keys()), dtype=np.intp)
    fixed_vals = np.array([float(fixed_params[i]) for i in fixed_idx], dtype=np.float64)
    free_mask = np.ones(total_params, dtype=bool)
    free_mask[fixed_idx] = False
    free_idx = np.flatnonzero(free_mask).astype(np.intp)
    return free_idx, fixed_idx, fixed_vals


_ScipyConstraints = list[dict[str, Any]] | list[LinearConstraint | NonlinearConstraint]


@dataclass(frozen=True, eq=False)
class FitRows:
    """The constraint rows and fixed coefficients of one fit.

    Built once per fit by :meth:`shift` or :meth:`interaction`; the gate, the
    active-set polish and every solver path take their views from the same
    instance, so the rows the gate judges are the rows each solver solves.

    :attr:`matrices` holds the **Reduced row set** (``GLOSSARY.md``): every
    row that touches only fixed coefficients has been checked at their values
    and dropped (ADR 0010, Decision 7), and the fixed coefficients that remain
    to be held are equality rows. The gate and auglag solve on it. SciPy
    removes those pins from its free vector instead (:attr:`scipy_split`), so
    :meth:`scipy` holds the rows of :attr:`matrices` without the pin rows.

    Attributes
    ----------
    n_params, total_params:
        Basis and full parameter counts.
    matrices:
        The Reduced row set: ``A_ineq = [D; support]``, ``b_ineq``,
        ``C_eq = [boundary; pins]``, ``d_eq`` and the scaled support block
        ``nonlinear_ineq``.
    pins:
        Every fixed coefficient (ADR 0010): ``fixed_params``, ``lower``,
        ``upper``, then the squeezed (Decision 9) and the forced coefficients
        (Decisions 10 and 12). Empty on an interaction fit.
    pin_rows:
        The pins held as equality rows of :attr:`matrices`, in row order:
        ``fixed_params`` with the squeezed and forced coefficients. ``lower``
        and ``upper`` are boundary rows instead, unless a pin row already
        fixes their coefficient.
    forced:
        The forced coefficients, a subset of :attr:`pins`.
    range_rows:
        The feasible-range rows the forced coefficients were derived from
        (:func:`_range_rows`); ``None`` without exponential support rows or
        without a user pin.
    """

    n_params: int
    total_params: int
    matrices: ConstraintMatrices
    pins: dict[int, float] = field(default_factory=dict)
    pin_rows: dict[int, float] = field(default_factory=dict)
    forced: dict[int, float] = field(default_factory=dict)
    range_rows: _RangeRows | None = None
    _parts: _ConstraintParts | None = field(default=None, repr=False)

    @classmethod
    def shift(
        cls,
        *,
        fixed_params: Mapping[int, float] | None,
        lower: float | None,
        upper: float | None,
        n_params: int,
        total_params: int,
        nonneg_lower: bool,
        X: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        scaling: NDArray[np.float64] | None,
    ) -> FitRows:
        """The rows of a shift fit, ``θ = [θ_b | β | γ]``.

        In order: the range rows and the pins (the user's, then the squeezed,
        then the forced coefficients), then the row blocks, each row on fixed
        coefficients only checked and dropped, the boundary rows of ``lower``
        and ``upper`` unless a pin row fixes their coefficient, and the pin
        rows.

        Parameters
        ----------
        fixed_params, lower, upper:
            The pins of :class:`~mltpy.optimizer.OptimizerConfig`, validated
            by :func:`_validate_parameter_pins`.
        n_params, total_params:
            Basis and full parameter counts.
        nonneg_lower:
            ``True`` for the exponential base, whose support rows are added.
        X, offset, scaling:
            The fit's shift design, offset and scaling design; consulted only
            for the exponential support rows.

        Raises
        ------
        ConstantRowError
            If the pins violate a row they fix entirely (ADR 0010, Decision
            7).
        """
        q_s = scaling.shape[1] if scaling is not None else 0
        pin_rows = {int(i): float(v) for i, v in (fixed_params or {}).items()}
        # ADR 0010 Decision 9: a squeezed coefficient is fixed, and held as
        # the user's fixed_params are.
        squeezed = _squeezed_coefficients(
            _user_pins(n_params, fixed_params=pin_rows, lower=lower, upper=upper),
            n_params,
        )
        if squeezed:
            pin_rows = dict(sorted({**pin_rows, **squeezed}.items()))
        # ADR 0010 Decisions 10 and 12: on a fit with exponential support rows
        # (linear, or the relaxation of the scaled rows) and a pin, a
        # coefficient they force onto one value is fixed too.
        range_rows: _RangeRows | None = None
        forced: dict[int, float] = {}
        if pin_rows or lower is not None or upper is not None:
            range_rows = _range_rows(
                n_params,
                total_params,
                nonneg_lower=nonneg_lower,
                X=X,
                offset=offset,
                q_s=q_s,
                X_scale=scaling,
            )
            if range_rows is not None:
                pinned = _parameter_pins(
                    n_params, fixed_params=pin_rows, lower=lower, upper=upper
                )
                with_rows = _parameter_pins(
                    n_params,
                    range_rows,
                    fixed_params=pin_rows,
                    lower=lower,
                    upper=upper,
                )
                forced = {k: v for k, v in with_rows.items() if k not in pinned}
        if forced:
            pin_rows = dict(sorted({**pin_rows, **forced}.items()))
        pins = _parameter_pins(
            n_params, fixed_params=pin_rows, lower=lower, upper=upper
        )

        # ADR 0010 Decision 7: rows that touch only fixed coefficients are
        # validated here, before solver setup, and dropped. A boundary row
        # whose coefficient a pin row fixes would duplicate that row.
        parts = _constraint_parts(
            n_params,
            lower=None if 0 in pin_rows else lower,
            upper=None if n_params - 1 in pin_rows else upper,
            total_params=total_params,
            nonneg_lower=nonneg_lower,
            X=X if nonneg_lower else None,
            offset=offset if nonneg_lower else None,
            q_s=q_s,
            X_scale=scaling if nonneg_lower else None,
            fixed=pins,
            forced=forced,
        )
        cm = parts.matrices()
        if pin_rows:
            cm = ConstraintMatrices(
                A_ineq=cm.A_ineq,
                b_ineq=cm.b_ineq,
                C_eq=np.vstack([cm.C_eq, np.eye(total_params)[list(pin_rows)]]),
                d_eq=np.r_[cm.d_eq, list(pin_rows.values())],
                nonlinear_ineq=cm.nonlinear_ineq,
            )
        return cls(
            n_params=n_params,
            total_params=total_params,
            matrices=cm,
            pins=pins,
            pin_rows=pin_rows,
            forced=forced,
            range_rows=range_rows,
            _parts=parts,
        )

    @classmethod
    def interaction(
        cls,
        basis: InteractionBasis,
        *,
        q_s: int,
        nonneg_lower: bool,
        X: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
    ) -> FitRows:
        """The rows of an interaction fit, ``θ = [vec_C(Θ) | γ]``.

        The Kronecker monotonicity rows and, with ``nonneg_lower``, the
        exponential support rows on the coerced ``X`` and ``offset``
        (:func:`~mltpy.constraints.build_constraint_matrices_interaction`).
        Nothing is pinned.
        """
        cm = build_constraint_matrices_interaction(
            basis,
            q_s=q_s,
            nonneg_lower=nonneg_lower,
            X=X if nonneg_lower else None,
            offset=offset if nonneg_lower else None,
        )
        return cls(
            n_params=basis.n_y_params,
            total_params=int(cm.A_ineq.shape[1]),
            matrices=cm,
        )

    @overload
    def scipy(self, solver: Literal["slsqp"]) -> list[dict[str, Any]]: ...

    @overload
    def scipy(
        self, solver: Literal["trust-constr"]
    ) -> list[LinearConstraint | NonlinearConstraint]: ...

    def scipy(self, solver: Literal["slsqp", "trust-constr"]) -> _ScipyConstraints:
        """The SciPy constraint list on full θ, before free-column slicing.

        Shift fits: the blocks ``D``, linear support rows, scaled support
        rows and boundary rows of :attr:`matrices`, each non-empty one an
        entry, in that order; the pin rows are left out, since SciPy removes
        the pins from its free vector (:attr:`scipy_split`). Interaction
        fits: ``A_ineq θ ≥ b_ineq`` as one entry, if it has rows.
        """
        if self._parts is not None:
            return self._parts.scipy(solver)
        A, b = self.matrices.A_ineq, self.matrices.b_ineq
        if not A.shape[0]:
            return []
        if solver == "slsqp":
            return [
                {
                    "type": "ineq",
                    "fun": lambda theta, _A=A, _b=b: _A @ theta - _b,
                    "jac": lambda theta, _A=A: _A,
                }
            ]
        return [LinearConstraint(A, lb=b, ub=np.inf)]

    @property
    def scipy_split(
        self,
    ) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]] | None:
        """SciPy's free/fixed split of θ, ``None`` without pin rows.

        ``(free_idx, fixed_idx, fixed_vals)`` of :func:`_fixed_params_split`
        over :attr:`pin_rows`: the SLSQP / trust-constr paths solve over the
        free subvector (issue #86).
        """
        if not self.pin_rows:
            return None
        return _fixed_params_split(self.pin_rows, self.total_params)

    @property
    def mono_rows(self) -> NDArray[np.intp]:
        """Indices of the monotonicity rows ``D θ_b ≥ 0`` that remain.

        Row ``k`` of the full set is the bound ``δ_{k+1} ≥ 0`` of auglag's
        increment-coordinate solve; the rows that remain head ``A_ineq`` of
        :attr:`matrices` in this order.
        """
        D_full = np.zeros((self.n_params - 1, self.total_params), dtype=np.float64)
        D_full[:, : self.n_params] = MonotonicityConstraint(self.n_params).as_matrix()
        return np.flatnonzero(~fixed_only_rows(D_full, self.pins))
