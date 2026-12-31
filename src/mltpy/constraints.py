"""Constraint rows for monotone Bernstein coefficient optimisation.

The row blocks of a fit: the monotonicity rows ``D θ_b ≥ 0``, the
exponential support rows (linear, or the nonlinear block
:class:`ScaledSupportConstraint` under a scaling term, ADR 0005) and the
interaction rows (:func:`build_constraint_matrices_interaction`). A shift
fit's rows are assembled by ``_rows.FitRows.shift``, which checks and drops
every row on fixed coefficients only (ADR 0010, Decision 7); every solver
and the gate read them from there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import LinearConstraint, NonlinearConstraint

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mltpy.basis import InteractionBasis


class ConstantRowError(ValueError):
    """A constraint row on fixed coefficients only is violated at their values.

    Raised when a fit's rows are built (``_rows.FitRows.shift``, before
    solver setup; ADR 0010, Decision 7): the row takes one value wherever
    the fixed coefficients hold, so the problem has no feasible point. A
    subclass of :class:`ValueError`, so callers that catch bad input keep
    working; profile refits catch it to report an infeasible pinned value as
    an inner-fit failure.
    """


# ---------------------------------------------------------------------------
# Monotonicity constraint
# ---------------------------------------------------------------------------


def _difference_matrix(n_params: int, total: int | None = None) -> NDArray[np.float64]:
    """The forward-difference rows ``D`` of monotonicity, ``D θ_b ≥ 0``.

    The one builder of ``D``: :class:`MonotonicityConstraint`, the shift and
    interaction rows, the auglag increment map and the objective's recovery
    gradient all take it from here.

    Parameters
    ----------
    n_params:
        Number of basis coefficients ``p`` (at least 1).
    total:
        Width of the rows, ``p`` plus any trailing zero columns for β and γ;
        ``None`` (default) for ``p``.

    Returns
    -------
    NDArray of shape ``(p − 1, total)``
        Row ``k`` is ``θ_{k+1} − θ_k``; empty (``(0, total)``) for ``p = 1``.
    """
    D = np.diff(np.eye(n_params), axis=0)
    if total is not None and total > n_params:
        D = np.hstack([D, np.zeros((D.shape[0], total - n_params))])
    return D


@dataclass
class MonotonicityConstraint:
    """Encodes the constraint that Bernstein coefficients are non-decreasing.

    For a coefficient vector ``theta`` of length ``n_params``, monotonicity
    of the transformation h(y) = B_k(y) · theta requires::

        theta[0] <= theta[1] <= ... <= theta[n_params-1]

    This is equivalent to the linear inequality::

        D @ theta >= 0

    where ``D`` is the ``(n_params-1, n_params)`` forward-difference matrix::

        D = [[-1,  1,  0,  0, ...],
             [ 0, -1,  1,  0, ...],
             [ 0,  0, -1,  1, ...],
             ...]

    Parameters
    ----------
    n_params:
        Number of Bernstein coefficients (= polynomial degree + 1).
    """

    n_params: int
    _D: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_params < 1:
            raise ValueError(f"n_params must be >= 1, got {self.n_params}")
        # When n_params == 1 (e.g. K=2 ordinal model) this is a (0, 1) array
        # and ``D @ theta`` is empty: the monotonicity condition is vacuous.
        self._D = _difference_matrix(self.n_params)

    # ------------------------------------------------------------------

    def as_matrix(self) -> NDArray[np.float64]:
        """Return the (n_params-1, n_params) difference matrix D."""
        return self._D.copy()


# ---------------------------------------------------------------------------
# Constraint matrix dataclass for auglag solver
# ---------------------------------------------------------------------------


@dataclass
class ConstraintMatrices:
    """Constraint matrices in the canonical form used by :func:`auglag_minimize`.

    Represents the linear constraints as:

        A_ineq @ θ ≥ b_ineq   (inequality)
        C_eq   @ θ  = d_eq    (equality)

    Parameters
    ----------
    A_ineq:
        Inequality constraint matrix, shape (m_ineq, total_params).
    b_ineq:
        Inequality right-hand side, shape (m_ineq,).
    C_eq:
        Equality constraint matrix, shape (m_eq, total_params).
        Zero-row matrix when there are no equality constraints.
    d_eq:
        Equality right-hand side, shape (m_eq,).
        Zero-length array when there are no equality constraints.
    nonlinear_ineq:
        Optional smooth inequality block ``g(θ) ≥ 0`` stacked below
        ``A_ineq`` (passed to ``auglag_minimize(nonlinear_ineq=…)``): the
        exponential support rows under a scaling term
        (:class:`ScaledSupportConstraint`, issue #115).  ``None`` when every
        constraint is linear.
    """

    A_ineq: NDArray[np.float64]
    b_ineq: NDArray[np.float64]
    C_eq: NDArray[np.float64]
    d_eq: NDArray[np.float64]
    nonlinear_ineq: ScaledSupportConstraint | None = None


@dataclass(frozen=True, eq=False)
class ScaledSupportConstraint:
    """Exponential support rows under a scaling term, as a nonlinear block.

    Callable ``θ ↦ (g(θ), J(θ))`` for the rows (ADR 0005 Decision 2)

        g_i(θ) = θ_b[0] · f_i + x_d,i · β + offset_i ≥ 0,
        f_i = exp(0.5 · x_s,i · γ),    i = 1, …, n,

    on the parameter vector ``θ = [θ_b | β | γ]``.  A fit's block is built
    from its validated, copied design when its rows are
    (``_rows.FitRows.shift``); the fields are used as given.

    Parameters
    ----------
    n_params:
        Number of Bernstein coefficients ``p`` (length of ``θ_b``).
    X:
        Shift design, shape ``(n, q_d)``; ``q_d = 0`` for none.
    X_scale:
        Scaling design, shape ``(n, q_s)`` with ``q_s ≥ 1``.
    offset:
        Per-observation offset, shape ``(n,)`` (zeros for none).

    Notes
    -----
    ``h(y|x_i) = h_0(y)·f_i + x_d,i·β + offset_i`` and ``h_0`` is
    non-decreasing with ``h_0(a) = θ_b[0]``, so ``g_i(θ) = h(a|x_i)`` is the
    minimum of ``h(·|x_i)`` over the support (ADR 0005 Decision 1).  Rows of
    the Jacobian ``J = ∂g/∂θ``:

    ==========================  ===============================
    Block                       Entry
    ==========================  ===============================
    ``∂g_i/∂θ_b[0]``            ``f_i``
    ``∂g_i/∂θ_b[k]``, k ≥ 1     ``0``
    ``∂g_i/∂β``                 ``x_d,i``
    ``∂g_i/∂γ``                 ``0.5 · θ_b[0] · f_i · x_s,i``
    ==========================  ===============================

    At ``γ = 0`` (``f_i = 1``) the rows are the unscaled linear support rows
    ``θ_b[0] + x_d,i·β ≥ −offset_i`` (ADR 0005 Decision 2, simplification 2).
    ``f_i`` is evaluated as ``np.exp(0.5 · x_s,i · γ)``, exactly as the scaled
    likelihood evaluates it.

    Examples
    --------
    >>> import numpy as np
    >>> g = ScaledSupportConstraint(
    ...     2, np.array([[1.0]]), np.array([[2.0]]), np.array([0.5])
    ... )
    >>> values, jac = g(np.array([1.0, 2.0, -1.0, 0.0]))  # [θ_b | β | γ]
    >>> values.tolist()  # 1·e⁰ − 1 + 0.5
    [0.5]
    >>> jac.tolist()
    [[1.0, 0.0, 1.0, 1.0]]
    """

    n_params: int
    X: NDArray[np.float64]
    X_scale: NDArray[np.float64]
    offset: NDArray[np.float64]

    @property
    def n_rows(self) -> int:
        """Number of support rows ``n`` (training observations)."""
        return int(self.X_scale.shape[0])

    @property
    def q_d(self) -> int:
        """Number of shift columns (length of ``β``)."""
        return int(self.X.shape[1])

    @property
    def q_s(self) -> int:
        """Number of scaling columns (length of ``γ``)."""
        return int(self.X_scale.shape[1])

    @property
    def n_total(self) -> int:
        """Full parameter length ``p + q_d + q_s``."""
        return self.n_params + self.q_d + self.q_s

    def __call__(
        self, theta: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate the support rows and their Jacobian at ``theta``.

        Parameters
        ----------
        theta:
            Parameter vector ``[θ_b | β | γ]``, shape ``(n_total,)``.

        Returns
        -------
        values : NDArray of shape ``(n,)``
            ``g_i(θ) = θ_b[0]·f_i + x_d,i·β + offset_i``.
        jac : NDArray of shape ``(n, n_total)``
            ``∂g/∂θ`` (see the class Notes).

        Raises
        ------
        ValueError
            If ``theta`` does not have shape ``(n_total,)``.
        """
        th = np.asarray(theta, dtype=np.float64)
        if th.shape != (self.n_total,):
            raise ValueError(
                f"theta must have shape ({self.n_total},) = p + q_d + q_s; got "
                f"shape {th.shape}."
            )
        p, q_d = self.n_params, self.q_d
        # θ_b[0]: lower-end coefficient, β: shift block, γ: scaling block.
        t0 = th[0]
        beta = th[p : p + q_d]
        gamma = th[p + q_d :]
        f = np.exp(0.5 * (self.X_scale @ gamma))  # f_i = exp(0.5·x_s,i·γ)
        values = t0 * f + self.X @ beta + self.offset
        jac = np.zeros((self.n_rows, self.n_total), dtype=np.float64)
        jac[:, 0] = f
        jac[:, p : p + q_d] = self.X
        jac[:, p + q_d :] = (0.5 * t0 * f)[:, None] * self.X_scale
        return np.asarray(values, dtype=np.float64), jac

    def hessian(
        self, theta: NDArray[np.float64], v: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Weighted sum of the row Hessians, ``Σ_i v_i ∇²g_i(θ)``.

        The form scipy's ``NonlinearConstraint(hess=…)`` expects (issue #116).

        Parameters
        ----------
        theta:
            Parameter vector ``[θ_b | β | γ]``, shape ``(n_total,)``.
        v:
            One weight per support row (trust-constr's Lagrange multipliers),
            shape ``(n,)``.

        Returns
        -------
        NDArray of shape ``(n_total, n_total)``
            Symmetric; zero outside the ``θ_b[0]`` / ``γ`` rows and columns.

        Raises
        ------
        ValueError
            If ``theta`` does not have shape ``(n_total,)`` or ``v`` does not
            have shape ``(n,)``.

        Notes
        -----
        ``g_i`` is linear in ``θ_b[1:]`` and ``β``; its only curvature is in
        ``(θ_b[0], γ)``:

        .. math::

            \\frac{∂^2 g_i}{∂θ_b[0]\\,∂γ} = 0.5\\, f_i\\, x_{s,i}, \\qquad
            \\frac{∂^2 g_i}{∂γ\\,∂γ^\\top} = 0.25\\, θ_b[0]\\, f_i\\,
            x_{s,i} x_{s,i}^\\top .
        """
        th = np.asarray(theta, dtype=np.float64)
        if th.shape != (self.n_total,):
            raise ValueError(
                f"theta must have shape ({self.n_total},) = p + q_d + q_s; got "
                f"shape {th.shape}."
            )
        w = np.asarray(v, dtype=np.float64)
        if w.shape != (self.n_rows,):
            raise ValueError(
                f"v must have one weight per support row, shape ({self.n_rows},); "
                f"got shape {w.shape}."
            )
        g0 = self.n_params + self.q_d  # first γ index
        t0 = th[0]
        wf = w * np.exp(0.5 * (self.X_scale @ th[g0:]))  # v_i · f_i
        hess = np.zeros((self.n_total, self.n_total), dtype=np.float64)
        cross = 0.5 * (self.X_scale.T @ wf)
        hess[0, g0:] = cross
        hess[g0:, 0] = cross
        gg = 0.25 * t0 * ((self.X_scale * wf[:, None]).T @ self.X_scale)
        # Exact symmetry; the product is symmetric only up to rounding.
        hess[g0:, g0:] = 0.5 * (gg + gg.T)
        return hess


def _scaled_support_is_nonlinear(
    n_params: int,
    total: int,
    q_s: int,
    X: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
) -> bool:
    """Whether the scaled exponential support rule needs the nonlinear block.

    ``θ_b[0]·f_i + x_d,i·β ≥ −offset_i`` collapses to the linear row
    ``θ_b[0] ≥ 0`` only with no shift block and a zero (or absent) offset
    (ADR 0005 Decision 2, simplification 1; issue #114).  Shape errors are
    left to :func:`_assemble_constraint_arrays` and :func:`_scaled_support_block`.
    """
    q_d = total - n_params - q_s
    if X is not None and np.ndim(X) == 2:
        q_d = max(q_d, int(np.shape(X)[1]))
    if q_d > 0:
        return True
    if offset is None:
        return False
    off = np.asarray(offset, dtype=np.float64)
    return bool(off.size > 0 and np.any(off != 0.0))


def _validate_support_offset(
    offset: NDArray[np.float64] | None, n_rows: int | None
) -> NDArray[np.float64] | None:
    """Validate the per-observation offset that shifts the support rows.

    Parameters
    ----------
    offset:
        Per-observation offset, any shape that ravels to ``(n,)``, or ``None``.
    n_rows:
        Required length (number of rows of ``X``), or ``None`` when there are
        no covariate rows to match (the single no-covariate support row), in
        which case any non-empty length is accepted.

    Returns
    -------
    NDArray of shape ``(n,)`` or None
        The offset as a flat ``float64`` array, or ``None``.

    Raises
    ------
    ValueError
        If ``offset`` has the wrong length, is empty, or is not finite.
    """
    if offset is None:
        return None
    off = np.asarray(offset, dtype=np.float64).ravel()
    if n_rows is not None and off.shape[0] != n_rows:
        raise ValueError(
            f"offset must have one entry per row of X ({n_rows}); got {off.shape[0]}."
        )
    if off.shape[0] == 0:
        raise ValueError(
            "offset must have at least one entry when nonneg_lower=True; "
            "got an empty array."
        )
    if not np.all(np.isfinite(off)):
        raise ValueError(
            "offset must be finite to define the exponential support rows "
            "h(a|x_i) >= 0; got NaN or infinite entries."
        )
    return off


def _single_row_rhs(offset: NDArray[np.float64] | None) -> NDArray[np.float64]:
    """Right-hand side of the no-covariate row ``θ_b[0] ≥ max_i(−offset_i)``.

    Parameters
    ----------
    offset:
        Validated per-observation offset, or ``None`` (right-hand side 0).

    Returns
    -------
    NDArray of shape ``(1,)``
    """
    if offset is None:
        return np.zeros(1, dtype=np.float64)
    return np.array([float(np.max(-offset))], dtype=np.float64)


def _scaled_support_row(
    n_params: int,
    total: int,
    *,
    q_s: int,
    X: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exponential support row under a scaling term with no shift block.

    Parameters
    ----------
    n_params:
        Number of Bernstein coefficients.
    total:
        Full parameter length ``n_params + q_d + q_s``.
    q_s:
        Number of scaling columns (``q_s > 0``).
    X:
        Shift design, shape ``(n, q_d)``, or ``None``.  Must have no columns.
    offset:
        Per-observation offset, or ``None``.  Must be identically zero.

    Returns
    -------
    rows : NDArray of shape ``(1, total)``
        The row ``[1, 0, …, 0 | 0_{q_s}]``.
    rhs : NDArray of shape ``(1,)``
        Zero.

    Raises
    ------
    NotImplementedError
        If a shift block is present (``q_d > 0``) or the offset is non-zero:
        an internal guard, since :func:`_constraint_parts` routes those cases
        to the nonlinear block before reaching this helper.
    ValueError
        If ``X`` is not 2-D, or ``offset`` is empty, not finite, or does not
        match the rows of ``X``.

    Notes
    -----
    ``h(a|x_i) = θ_b[0]·f_i + x_i·β + offset_i`` with
    ``f_i = exp(0.5·x_s,i·γ) > 0``.  With ``q_d = 0`` and ``offset ≡ 0`` the
    rule ``h(a|x_i) ≥ 0`` is ``θ_b[0]·f_i ≥ 0 ⇔ θ_b[0] ≥ 0`` for every ``i``
    (ADR 0005 Decision 2, simplification 1).  Otherwise the row is non-linear
    in ``γ`` (``θ_b[0] ≥ −offset_i / f_i``, or the β term), which needs the
    nonlinear inequality block of ADR 0005 Decision 2 (issues #115, #116);
    :func:`_constraint_parts` builds it and never reaches this helper in that
    case.
    """
    q_d = total - n_params - q_s
    n_rows: int | None = None
    if X is not None:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X_arr.shape}")
        q_d = max(q_d, X_arr.shape[1])
        n_rows = X_arr.shape[0]
    if q_d > 0:
        raise NotImplementedError(
            "The exponential support row with scaling= and a shift block "
            f"(q_d={q_d}) is θ_b[0]·exp(0.5·x_s·γ) + x·β ≥ 0, which is "
            "non-linear in γ and has no linear-row form; it is the nonlinear "
            "block of _constraint_parts (see "
            "docs/adr/0005-exponential-scaling-constraint.md, Decision 2)."
        )
    off = _validate_support_offset(offset, n_rows)
    if off is not None and np.any(off != 0.0):
        raise NotImplementedError(
            "The exponential support row with scaling= and a non-zero offset "
            "is θ_b[0] ≥ −offset_i·exp(−0.5·x_s,i·γ), which is non-linear in "
            "γ and has no linear-row form; it is the nonlinear block of "
            "_constraint_parts (see "
            "docs/adr/0005-exponential-scaling-constraint.md, Decision 2)."
        )
    rows = np.zeros((1, total), dtype=np.float64)
    rows[0, 0] = 1.0
    return rows, np.zeros(1, dtype=np.float64)


def _assemble_constraint_arrays(
    n_params: int,
    total: int,
    *,
    nonneg_lower: bool,
    X: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None = None,
    q_s: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Build the linear inequality rows of a shift fit.

    Returns the padded monotonicity matrix ``D`` (shape
    ``(n_params-1, total)``), the optional support-feasibility rows
    ``support_rows`` (shape ``(n_rows, total)`` or ``None``) and their
    right-hand side ``support_rhs`` (shape ``(n_rows,)`` or ``None``).

    Parameters
    ----------
    n_params:
        Number of Bernstein coefficients (= ``BernsteinBasis.order + 1``).
    total:
        Full parameter-vector length ``n_params + q_d + q_s``; the
        monotonicity matrix and the support rows are padded with zero
        columns for the ``β`` and ``γ`` blocks.
    nonneg_lower:
        If ``True``, append support-feasibility rows enforcing
        ``h(a|x_i) >= 0`` (exponential support, ADR 0005).
    X:
        Shift design, shape ``(n, q_d)``.  Only consulted when
        ``nonneg_lower=True``.
    offset:
        Per-observation offset, shape ``(n,)``, or ``None``.  Only consulted
        when ``nonneg_lower=True``; it sets the support right-hand side (see
        Notes).
    q_s:
        Number of scaling-design columns (``γ`` block, trailing in
        ``[θ_b | β | γ]``).  Only consulted when ``nonneg_lower=True``; see
        Notes.

    Returns
    -------
    D : NDArray of shape ``(n_params-1, total)``
        Padded forward-difference (monotonicity) matrix.
    support_rows : NDArray of shape ``(n_rows, total)`` or None
        Support-feasibility inequality rows, or ``None`` when
        ``nonneg_lower=False``.
    support_rhs : NDArray of shape ``(n_rows,)`` or None
        Right-hand side ``b`` of ``support_rows @ θ ≥ b``: ``−offset`` per
        observation (zeros without an offset), or ``None`` when
        ``nonneg_lower=False``.

    Raises
    ------
    ValueError
        If ``nonneg_lower=True`` and ``X`` is not 2-D, ``X`` columns do not
        match ``total - n_params``, ``X`` is missing while
        ``total > n_params``, ``offset`` is empty, not finite, or does not
        have one entry per row of ``X``, or ``q_s`` exceeds
        ``total - n_params``.
    NotImplementedError
        If ``nonneg_lower=True`` and ``q_s > 0`` with a shift block or a
        non-zero offset (the support row is then non-linear in ``γ``).
        :func:`_constraint_parts` never passes that case here: it builds the
        nonlinear block instead.

    Notes
    -----
    ADR 0005 Decision 1 requires ``h(a|x_i) ≥ 0`` for every training row,
    with ``h`` the transformation as the likelihood evaluates it, offset
    included: ``h(a|x_i) = θ_b[0] + x_i·β + offset_i`` (issue #160).  With
    covariates that is one row ``[1, 0, …, 0 | x_i]·θ ≥ −offset_i`` per
    observation.  Without covariates the rows all read ``θ_b[0] ≥ −offset_i``
    and collapse to the single row ``θ_b[0] ≥ max_i(−offset_i)``.

    With a scaling term (``q_s > 0``) the rule reads
    ``θ_b[0]·f_i + x_i·β ≥ −offset_i`` with ``f_i = exp(0.5·x_s,i·γ) > 0``,
    which is non-linear in ``γ``.  Without a shift block and with a zero
    offset it collapses to ``θ_b[0]·f_i ≥ 0 ⇔ θ_b[0] ≥ 0`` (ADR 0005
    Decision 2, simplification 1): the single row ``[1, 0, …, 0 | 0_{q_s}]``
    (issue #114).  Every other scaled case needs the nonlinear block of ADR
    0005 Decision 2 and raises ``NotImplementedError`` here.
    """
    if q_s > total - n_params:
        raise ValueError(
            f"q_s must lie in [0, total_params - n_params] = "
            f"[0, {total - n_params}]; got q_s={q_s}."
        )
    D = _difference_matrix(n_params, total)

    # Support-feasibility rows.  No covariates: one row [1, 0, ..., 0].
    # With covariates: n rows [1, 0, ..., 0 | X_i].
    support_rows: NDArray[np.float64] | None = None
    support_rhs: NDArray[np.float64] | None = None
    if nonneg_lower and q_s > 0:
        support_rows, support_rhs = _scaled_support_row(
            n_params, total, q_s=q_s, X=X, offset=offset
        )
    elif nonneg_lower:
        if X is None:
            if total > n_params:
                raise ValueError(
                    "X must be provided when nonneg_lower=True and "
                    "total_params > n_params so support-feasibility "
                    "constraints can include the regression coefficients."
                )
            support_rows = np.zeros((1, total), dtype=np.float64)
            support_rows[0, 0] = 1.0
            support_rhs = _single_row_rhs(_validate_support_offset(offset, None))
        else:
            X_arr = np.asarray(X, dtype=np.float64)
            if X_arr.ndim != 2:
                raise ValueError(f"X must be 2-D, got shape {X_arr.shape}")
            if X_arr.shape[1] != total - n_params:
                raise ValueError(
                    f"X has {X_arr.shape[1]} columns but total_params - "
                    f"n_params = {total - n_params}"
                )
            off = _validate_support_offset(offset, X_arr.shape[0])
            if X_arr.shape[1] == 0:
                support_rows = np.zeros((1, total), dtype=np.float64)
                support_rows[0, 0] = 1.0
                support_rhs = _single_row_rhs(off)
            else:
                n_obs = X_arr.shape[0]
                support_rows = np.zeros((n_obs, total), dtype=np.float64)
                support_rows[:, 0] = 1.0
                support_rows[:, n_params:] = X_arr
                support_rhs = (
                    -off if off is not None else np.zeros(n_obs, dtype=np.float64)
                )

    return D, support_rows, support_rhs


def _interaction_support_rows(
    basis: "InteractionBasis",
    q_s: int,
    X: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exponential support rows ``(a(a) ⊗ b(x_i))ᵀ vec(Θ) ≥ −offset_i``.

    See :func:`build_constraint_matrices_interaction` (Notes) for the math.

    Returns
    -------
    rows : NDArray of shape ``(n, p*q)``
        One row per training observation.
    rhs : NDArray of shape ``(n,)``
        ``−offset`` or zeros.

    Raises
    ------
    ValueError
        If ``X`` is missing, ``q_s > 0``, or ``offset`` has the wrong length.
    """
    if X is None:
        raise ValueError(
            "X must be provided when nonneg_lower=True on an InteractionBasis: "
            "the exponential support rows h(a|x_i) >= 0 need one b(x_i) per "
            "training observation."
        )
    if q_s > 0:
        raise ValueError(
            "nonneg_lower=True requires q_s=0 on an InteractionBasis; got "
            f"q_s={q_s}. The exponential support row is non-linear in γ "
            "(see docs/adr/0003-scaling-with-interaction.md, Decision 5)."
        )
    x = basis._coerce_x(np.asarray(X, dtype=np.float64))
    n = x.shape[0]
    a = basis.support[0]
    rows = basis.evaluate(np.full(n, a, dtype=np.float64), x)  # (n, p*q)
    if offset is None:
        return rows, np.zeros(n, dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64).ravel()
    if off.shape[0] != n:
        raise ValueError(
            f"offset must have one entry per row of X ({n}); got {off.shape[0]}."
        )
    return rows, -off


def build_constraint_matrices_interaction(
    basis: "InteractionBasis",
    q_s: int = 0,
    *,
    nonneg_lower: bool = False,
    X: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
) -> ConstraintMatrices:
    """Build constraint matrices for an :class:`~mltpy.basis.InteractionBasis`.

    Constructs the Kronecker inequality ``(D ⊗ I_q) @ vec(Θ) ≥ 0`` that
    enforces column-wise monotonicity: ``D @ Θ[:, j] ≥ 0`` for every
    column ``j = 0, …, q-1``.  With ``nonneg_lower=True`` it appends the
    exponential-link support rows ``h(a|x_i) ≥ 0`` (ADR 0005, Decision 1).

    Parameters
    ----------
    basis:
        The :class:`~mltpy.basis.InteractionBasis` to build constraints for.
    q_s:
        Number of scaling-design columns (``γ`` block).  When non-zero, the
        parameter vector is ``[vec_C(Θ) | γ]`` and ``q_s`` zero columns are
        appended to every constraint matrix so their width matches; ``γ`` is
        unconstrained (ADR 0003 Decision 3).
    nonneg_lower:
        If ``True``, append one support row per training observation so the
        transformation stays in the exponential support ``[0, ∞)`` at the
        lower support end ``a`` of the y-basis.  Required for
        ``base_distribution="exponential"``.
    X:
        Training covariates for the x-basis, shape ``(n,)`` or ``(n, 1)``.
        Required when ``nonneg_lower=True``, ignored otherwise.
    offset:
        Optional per-observation offset, shape ``(n,)``.  Only consulted when
        ``nonneg_lower=True``; it moves the support-row right-hand side to
        ``−offset_i``.

    Returns
    -------
    ConstraintMatrices
        ``A_ineq`` has shape ``((p-1)*q + n_s, p*q + q_s)``, where ``n_s`` is
        ``n`` with ``nonneg_lower=True`` and 0 otherwise.  ``b_ineq`` is zero
        on the monotonicity rows and ``−offset`` (or zero) on the support
        rows.  ``C_eq`` is a zero-row matrix (no equality constraints).
        ``d_eq`` is a zero-length array.

    Raises
    ------
    ValueError
        If the x-basis type is not supported for closed-form constraints
        (already checked at :class:`~mltpy.basis.InteractionBasis`
        construction time, so this branch is a safety net); if
        ``nonneg_lower=True`` without ``X``, with ``q_s > 0``, or with an
        ``offset`` whose length differs from the number of rows of ``X``.

    Notes
    -----
    **Support rows (ADR 0005).**  Every column of ``Θ`` is non-decreasing
    and ``b(x)`` is non-negative, so ``h(·|x)`` is non-decreasing in ``y``
    and ``min_y h(y|x_i) = h(a|x_i)``.  The rule ``h(a|x_i) ≥ 0`` is the
    linear row

        (a(a) ⊗ b(x_i))ᵀ vec(Θ) ≥ −offset_i,

    which for a Bernstein y-basis (``a(a) = e_0``) reads
    ``Θ[0, :] · b(x_i) ≥ −offset_i``.  Because ``b(x)`` is non-linear in
    ``x``, these rows do not imply ``h(a|x) ≥ 0`` between training points;
    ``predict`` checks new rows instead.

    The rule is not available with ``q_s > 0``: under scaling the row is
    non-linear in ``γ`` (ADR 0003 Decision 5).

    Examples
    --------
    >>> import numpy as np
    >>> from mltpy.basis import BernsteinBasis, InteractionBasis
    >>> ib = InteractionBasis(
    ...     BernsteinBasis(order=2, support=(0.0, 1.0)),
    ...     BernsteinBasis(order=1, support=(0.0, 1.0)),
    ... )
    >>> cm = build_constraint_matrices_interaction(
    ...     ib, nonneg_lower=True, X=np.array([0.25, 0.75])
    ... )
    >>> cm.A_ineq[-2:]
    array([[0.75, 0.25, 0.  , 0.  , 0.  , 0.  ],
           [0.25, 0.75, 0.  , 0.  , 0.  , 0.  ]])
    """
    from mltpy.basis import _SUPPORTED_X_BASIS_TYPES

    if not isinstance(basis.x_basis, _SUPPORTED_X_BASIS_TYPES):
        raise ValueError(
            f"InteractionBasis requires an x-basis that is non-negative and "
            f"a partition of unity (BernsteinBasis, OrdinalBasis, "
            f"InterceptBasis, or OneHotBasis). Got "
            f"{type(basis.x_basis).__name__}. "
            f"See docs/adr/0001-tensor-product-interaction-basis.md, Decision 3."
        )
    p = basis.n_y_params
    q = basis.n_x_params
    total = p * q + q_s

    if p >= 2:
        D = _difference_matrix(p)  # (p-1, p)
        A_kron = np.kron(D, np.eye(q)).astype(np.float64)  # ((p-1)*q, p*q)
        if q_s > 0:
            # γ is unconstrained: pad with q_s zero columns to match the
            # [vec_C(Θ) | γ] layout (ADR 0003 Decision 3).
            A_ineq = np.hstack(
                [A_kron, np.zeros((A_kron.shape[0], q_s), dtype=np.float64)]
            )
        else:
            A_ineq = A_kron
    else:
        A_ineq = np.zeros((0, total), dtype=np.float64)
    b_ineq = np.zeros(A_ineq.shape[0], dtype=np.float64)

    if nonneg_lower:
        support_rows, support_rhs = _interaction_support_rows(basis, q_s, X, offset)
        A_ineq = np.vstack([A_ineq, support_rows])
        b_ineq = np.concatenate([b_ineq, support_rhs])

    return ConstraintMatrices(
        A_ineq=A_ineq,
        b_ineq=b_ineq,
        C_eq=np.zeros((0, total), dtype=np.float64),
        d_eq=np.zeros(0, dtype=np.float64),
    )


def _scaled_support_nonlinear_constraint(
    g: ScaledSupportConstraint,
) -> NonlinearConstraint:
    """The scaled support rows as a trust-constr ``NonlinearConstraint``.

    ``0 ≤ g(θ) < ∞`` with the analytic Jacobian and the analytic Hessian
    term ``Σ_i v_i ∇²g_i`` of :class:`ScaledSupportConstraint` (issue #116).
    scipy's default quasi-Newton update would see no change in ``J`` along
    every step in ``θ_b[1:]`` or ``β`` (``g`` is linear there) and warn
    ``delta_grad == 0.0``.
    """
    return NonlinearConstraint(
        lambda theta: g(theta)[0],
        0.0,
        np.inf,
        jac=lambda theta: g(theta)[1],
        hess=g.hessian,
    )


# ADR 0010 Decision 10: the gate's normalised primal tolerance
# (``_convergence.verify``), against which rows made constant by a forced
# coefficient are checked.
_FORCED_ROW_TOL = 1e-8


def fixed_only_rows(
    A: NDArray[np.float64], fixed: Mapping[int, float]
) -> NDArray[np.bool_]:
    """Rows of ``A`` whose non-zeros all fall on the ``fixed`` columns.

    Such a row is constant wherever the fixed coefficients hold (ADR 0010,
    Decision 7). A fit's rows are reduced by checking and dropping exactly
    these rows (``_rows.FitRows.shift``); callers that need to map their own
    row bookkeeping onto the reduced set use the same test.

    Parameters
    ----------
    A:
        Constraint rows, shape ``(m, total)``.
    fixed:
        ``{index: value}`` of the fixed coordinates; only the keys are used.

    Returns
    -------
    NDArray of bool, shape ``(m,)``
    """
    free = np.ones(A.shape[1], dtype=bool)
    free[list(fixed)] = False
    return np.asarray(~np.any(A[:, free] != 0.0, axis=1), dtype=np.bool_)


def _fixed_only_support_rows(
    g: ScaledSupportConstraint, fixed: Mapping[int, float]
) -> NDArray[np.bool_]:
    """Scaled support rows that are constant wherever ``fixed`` holds.

    On ``{θ_F = c_F}`` the Jacobian row of ``g_i`` is
    ``[f_i, 0, …, 0 | x_d,i | 0.5·c_0·f_i·x_s,i]`` with ``f_i > 0``
    (:class:`ScaledSupportConstraint`). It vanishes on every free coordinate
    exactly when θ_b[0] is fixed, every β_k with ``x_d,ik ≠ 0`` is fixed, and
    either ``c_0 = 0`` or every γ_k with ``x_s,ik ≠ 0`` is fixed.
    """
    if 0 not in fixed:
        return np.zeros(g.n_rows, dtype=np.bool_)
    beta = [k for k in range(g.q_d) if g.n_params + k not in fixed]
    depends = np.any(g.X[:, beta] != 0.0, axis=1)
    if fixed[0] != 0.0:
        gamma = [k for k in range(g.q_s) if g.n_params + g.q_d + k not in fixed]
        depends |= np.any(g.X_scale[:, gamma] != 0.0, axis=1)
    return np.asarray(~depends, dtype=np.bool_)


def _linear_row_text(row: NDArray[np.float64], rhs: float) -> str:
    """``row @ θ ≥ rhs`` written out over its non-zeros."""
    terms = " + ".join(
        f"{float(row[j])!r}*theta[{int(j)}]" for j in np.flatnonzero(row)
    )
    return f"{terms or '0'} >= {float(rhs)!r}"


def _constant_row_error(
    kind: str, i: int, text: str, value: float, rhs: float
) -> ConstantRowError:
    """The error for violated constant row ``i`` of the ``kind`` block."""
    return ConstantRowError(
        f"lower, upper and fixed_params fix every coefficient in {kind} row {i} "
        f"({text}), so the row is constant and must hold at the fixed values: "
        f"expected at least {float(rhs)!r}, got {float(value)!r}."
    )


def _drop_fixed_rows(
    D: NDArray[np.float64],
    support_rows: NDArray[np.float64] | None,
    support_rhs: NDArray[np.float64] | None,
    nonlinear: ScaledSupportConstraint | None,
    fixed: dict[int, float],
    total: int,
    *,
    forced: frozenset[int] = frozenset(),
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    ScaledSupportConstraint | None,
]:
    """Validate, then drop, every row that touches only fixed coefficients.

    Takes and returns the blocks of :class:`_ConstraintParts`. A block left
    with no rows becomes ``None`` (the monotonicity block an empty matrix).
    Without ``fixed``, or when no row is constant, the blocks are returned
    unchanged.

    Raises
    ------
    ConstantRowError
        If a constant row is violated at the fixed values.

    Notes
    -----
    Let ``F`` be the fixed coordinates with values ``c_F``, and ``θ_c`` the
    point with ``θ_F = c_F`` and every free entry zero. A linear row
    ``a_rᵀθ ≥ b_r`` whose non-zeros lie in ``F`` equals ``a_rᵀθ_c`` on the
    whole set ``{θ : θ_F = c_F}``. If ``a_rᵀθ_c ≥ b_r`` the row is implied
    by the pins and dropping it leaves the feasible set unchanged, an exact
    presolve (R's ``.mlt_setup`` drops the same rows); otherwise no feasible
    point exists. A scaled support row that is constant on that set
    (:func:`_fixed_only_support_rows`) equals ``g_i(θ_c)``: with ``c_0 = 0``
    its free γ entries multiply ``c_0``. The comparison is exact, as for the
    monotonicity check among the pins, except on a row with a non-zero on a
    ``forced`` coefficient (ADR 0010, Decisions 10 and 12). Such a value
    comes from a feasible-range LP, so the row is checked against the gate's
    normalised feasibility tolerance: a linear row holds when
    ``(a_rᵀθ_c − b_r) / max(1, |b_r|, ‖a_r‖₁) ≥ −1e-8``, a scaled one when
    ``g_i(θ_c) / max(1, |offset_i|, ‖∇g_i(θ_c)‖₁) ≥ −1e-8``.
    """
    if not fixed:
        return D, support_rows, support_rhs, nonlinear
    theta_c = np.zeros(total, dtype=np.float64)
    theta_c[list(fixed)] = list(fixed.values())

    def keep_linear(
        A: NDArray[np.float64], b: NDArray[np.float64], kind: str
    ) -> NDArray[np.bool_]:
        constant = fixed_only_rows(A, fixed)
        tolerant = np.any(A[:, sorted(forced)] != 0.0, axis=1)
        for r in np.flatnonzero(constant):
            value = float(A[r] @ theta_c)
            if tolerant[r]:
                # ADR 0010 Decision 10: a forced value is exact only up to the
                # gate's normalised feasibility tolerance.
                scale = max(1.0, abs(float(b[r])), float(np.abs(A[r]).sum()))
                violated = (value - b[r]) / scale < -_FORCED_ROW_TOL
            else:
                violated = value < b[r]
            if violated:
                raise _constant_row_error(
                    kind, int(r), _linear_row_text(A[r], b[r]), value, b[r]
                )
        return np.asarray(~constant, dtype=np.bool_)

    keep = keep_linear(D, np.zeros(D.shape[0]), "monotonicity")
    if not keep.all():
        D = D[keep]
    if support_rows is not None and support_rhs is not None:
        keep = keep_linear(support_rows, support_rhs, "exponential support")
        if not keep.any():
            support_rows = support_rhs = None
        elif not keep.all():
            support_rows, support_rhs = support_rows[keep], support_rhs[keep]
    if nonlinear is not None:
        constant = _fixed_only_support_rows(nonlinear, fixed)
        if constant.any():
            values, jac = nonlinear(theta_c)
            # ADR 0010 Decision 12: a row whose Jacobian at the fixed values
            # has a non-zero on a forced coefficient is checked against the
            # gate's normalised tolerance, its scale max(1, |offset_i|,
            # ‖∇g_i‖₁) mirroring the linear rows' max(1, |b|, ‖a‖₁).
            tolerant = np.any(jac[:, sorted(forced)] != 0.0, axis=1)
            scale = np.maximum.reduce(
                [
                    np.ones(nonlinear.n_rows),
                    np.abs(nonlinear.offset),
                    np.abs(jac).sum(axis=1),
                ]
            )
            for i in np.flatnonzero(constant):
                if (
                    values[i] / scale[i] < -_FORCED_ROW_TOL
                    if tolerant[i]
                    else values[i] < 0.0
                ):
                    raise _constant_row_error(
                        "exponential support",
                        int(i),
                        f"theta[0]*exp(0.5*x_s[{i}]·gamma) + x_d[{i}]·beta "
                        f"+ offset[{i}] >= 0.0",
                        values[i],
                        0.0,
                    )
            keep = ~constant
            nonlinear = (
                ScaledSupportConstraint(
                    nonlinear.n_params,
                    nonlinear.X[keep],
                    nonlinear.X_scale[keep],
                    nonlinear.offset[keep],
                )
                if keep.any()
                else None
            )
    return D, support_rows, support_rhs, nonlinear


def _scaled_support_block(
    n_params: int,
    total: int,
    q_s: int,
    X: NDArray[np.float64] | None,
    X_scale: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
) -> ScaledSupportConstraint:
    """Validate the layout and build the nonlinear scaled support block.

    ``g_i(θ) = θ_b[0]·exp(0.5·x_s,i·γ) + x_d,i·β + offset_i``: ADR 0005
    Decision 2's exact nonlinear constraint, offset included as in the #160
    amendment. The design is copied.

    Raises
    ------
    ValueError
        If ``X_scale`` is not a 2-D design with ``q_s`` columns; if ``X``
        is not 2-D, its columns do not match ``total − n_params − q_s`` or
        its rows differ from ``X_scale``'s; if ``X`` is missing while
        ``total > n_params + q_s``; if ``offset`` does not have one entry
        per row; or if ``X``, ``X_scale`` or ``offset`` contain NaN or
        infinite entries; or if ``q_s`` exceeds ``total − n_params``.
    """
    if q_s > total - n_params:
        raise ValueError(
            f"q_s must lie in [0, total_params - n_params] = "
            f"[0, {total - n_params}]; got q_s={q_s}."
        )
    xs = np.array(X_scale, dtype=np.float64, copy=True)
    if xs.ndim != 2 or xs.shape[1] != q_s:
        raise ValueError(
            f"X_scale must have shape (n, q_s) with q_s={q_s}; got shape {xs.shape}."
        )
    n = xs.shape[0]
    q_d = total - n_params - q_s
    if X is None:
        if q_d > 0:
            raise ValueError(
                "X must be provided when nonneg_lower=True and total_params > "
                "n_params + q_s so the support rows can include the shift block."
            )
        xd = np.zeros((n, 0), dtype=np.float64)
    else:
        xd = np.array(X, dtype=np.float64, copy=True)
        if xd.ndim != 2:
            raise ValueError(
                f"X must be a 2-D shift design of shape (n, q_d); got shape {xd.shape}."
            )
        if xd.shape[1] != q_d:
            raise ValueError(
                f"X must have q_d = total_params - n_params - q_s = {q_d} "
                f"column(s); got {xd.shape[1]}."
            )
        if xd.shape[0] != n:
            raise ValueError(
                f"X and X_scale must have the same number of rows; got "
                f"{xd.shape[0]} and {n}."
            )
    if offset is None:
        off = np.zeros(n, dtype=np.float64)
    else:
        off = np.array(offset, dtype=np.float64, copy=True).ravel()
        if off.shape[0] != n:
            raise ValueError(
                f"offset must have one entry per row of X_scale ({n}); got "
                f"{off.shape[0]}."
            )
    for name, arr in (("X", xd), ("X_scale", xs), ("offset", off)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"{name} must be finite to define the exponential support rows "
                "h(a|x_i) >= 0; got NaN or infinite entries."
            )
    return ScaledSupportConstraint(n_params=n_params, X=xd, X_scale=xs, offset=off)


# ---------------------------------------------------------------------------
# Row parts of ``_rows.FitRows``
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _ConstraintParts:
    """The validated row blocks of a shift fit, before assembly.

    :func:`_constraint_parts` builds them once per fit, unreduced;
    :meth:`reduced` checks and drops the rows on fixed coefficients only and
    adds the boundary rows. ``_rows.FitRows.shift`` reads its feasible-range
    rows from the unreduced parts and assembles the reduced ones as
    :meth:`matrices` and :meth:`scipy`, so the gate and every solver path
    read one row set.

    Attributes
    ----------
    n_params, total:
        Basis and full parameter counts.
    D:
        Padded monotonicity rows ``D θ ≥ 0`` that remain, shape
        ``(m, total)``; ``m`` may be zero.
    support_rows, support_rhs:
        Linear exponential support rows ``support_rows @ θ ≥ support_rhs``
        that remain, or ``None``.
    nonlinear:
        The scaled support block that remains, or ``None``.
    lower, upper:
        Boundary equality rows ``θ[0] = lower`` and
        ``θ[n_params − 1] = upper``, each ``None`` when absent.
    """

    n_params: int
    total: int
    D: NDArray[np.float64]
    support_rows: NDArray[np.float64] | None
    support_rhs: NDArray[np.float64] | None
    nonlinear: ScaledSupportConstraint | None
    lower: float | None = None
    upper: float | None = None

    def reduced(
        self,
        fixed: dict[int, float],
        *,
        forced: Collection[int] = (),
        lower: float | None = None,
        upper: float | None = None,
    ) -> _ConstraintParts:
        """The parts with every row on ``fixed`` coefficients only dropped.

        Parameters
        ----------
        fixed:
            ``{index: value}`` of the fixed coefficients (ADR 0010), into
            ``[0, total)``.
        forced:
            Indices of ``fixed`` whose values a feasible-range LP determined
            (ADR 0010, Decision 10). A constant row with a non-zero on one of
            them is checked against the gate's normalised feasibility
            tolerance ``1e-8`` instead of exactly (:func:`_drop_fixed_rows`).
        lower, upper:
            The boundary equality rows ``θ[0] = lower`` and
            ``θ[n_params − 1] = upper`` to hold, each ``None`` for none.

        Returns
        -------
        _ConstraintParts
            The remaining rows, in their order; a support block left with no
            rows is ``None``.

        Raises
        ------
        ConstantRowError
            A :class:`ValueError`: a row that touches only ``fixed``
            coefficients is violated at their values, so no feasible point
            exists.

        Notes
        -----
        Let ``F`` be the ``fixed`` indices and ``c_F`` their values. A row
        ``a_rᵀθ ≥ b_r`` with all its non-zeros in ``F`` equals
        ``a_r,Fᵀ c_F`` wherever ``θ_F = c_F``, so it holds there everywhere or
        nowhere. Holding, it is implied by the pins and dropping it leaves
        the feasible set unchanged: an exact presolve, as R ``mlt``'s
        ``.mlt_setup`` drops the same rows (it does not check them). Kept, an
        active constant row is linearly dependent on the pin rows, which no
        rank-based first-order check can certify. A scaled support row
        ``g_i`` is constant there when θ_b[0] and the β_k with
        ``x_d,ik ≠ 0`` are fixed, and γ_k with ``x_s,ik ≠ 0`` are fixed
        unless ``c_0 = 0`` (:class:`ScaledSupportConstraint`).
        """
        D, support_rows, support_rhs, nonlinear = _drop_fixed_rows(
            self.D,
            self.support_rows,
            self.support_rhs,
            self.nonlinear,
            fixed,
            self.total,
            forced=frozenset(forced),
        )
        return _ConstraintParts(
            n_params=self.n_params,
            total=self.total,
            D=D,
            support_rows=support_rows,
            support_rhs=support_rhs,
            nonlinear=nonlinear,
            lower=lower,
            upper=upper,
        )

    def _boundary(self) -> list[tuple[int, float]]:
        """``(index, value)`` of each boundary row, ``lower`` first."""
        rows: list[tuple[int, float]] = []
        if self.lower is not None:
            rows.append((0, float(self.lower)))
        if self.upper is not None:
            rows.append((self.n_params - 1, float(self.upper)))
        return rows

    def _boundary_matrix(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(C, d)`` of the boundary rows ``C θ = d``: row ``e_i`` per pin."""
        boundary = self._boundary()
        C = np.zeros((len(boundary), self.total), dtype=np.float64)
        for r, (index, _) in enumerate(boundary):
            C[r, index] = 1.0
        return C, np.array([value for _, value in boundary], dtype=np.float64)

    def matrices(self) -> ConstraintMatrices:
        """The rows in auglag's canonical form (:class:`ConstraintMatrices`).

        ``A_ineq = [D; support_rows]``, ``b_ineq = [0; support_rhs]``,
        ``C_eq`` the boundary rows (``lower`` first), ``nonlinear_ineq`` the
        scaled block.
        """
        D = self.D
        b_ineq = np.zeros(D.shape[0], dtype=np.float64)
        if self.support_rows is not None and self.support_rhs is not None:
            A_ineq = np.vstack([D, self.support_rows])
            b_ineq = np.concatenate([b_ineq, self.support_rhs])
        else:
            A_ineq = D
        C_eq, d_eq = self._boundary_matrix()
        return ConstraintMatrices(
            A_ineq=A_ineq,
            b_ineq=b_ineq,
            C_eq=C_eq,
            d_eq=d_eq,
            nonlinear_ineq=self.nonlinear,
        )

    @overload
    def scipy(self, solver: Literal["slsqp"]) -> list[dict[str, Any]]: ...

    @overload
    def scipy(
        self, solver: Literal["trust-constr"]
    ) -> list[LinearConstraint | NonlinearConstraint]: ...

    def scipy(
        self, solver: Literal["slsqp", "trust-constr"]
    ) -> list[dict[str, Any]] | list[LinearConstraint | NonlinearConstraint]:
        """The rows as SciPy constraints, one entry per non-empty block.

        In order: ``D``, the linear support rows, the scaled block, the
        boundary rows. SLSQP gets ``{"type", "fun", "jac"}`` dicts, one
        ``"eq"`` dict per boundary row; trust-constr
        :class:`~scipy.optimize.LinearConstraint` objects (the boundary rows
        as one, ``lb = ub``) and a :class:`~scipy.optimize.NonlinearConstraint`
        for the scaled block.
        """
        D, support_rows, support_rhs = self.D, self.support_rows, self.support_rhs
        nonlinear = self.nonlinear
        if solver == "slsqp":
            result: list[dict[str, Any]] = []
            if D.shape[0]:
                result.append(
                    {
                        "type": "ineq",
                        "fun": lambda theta, _D=D: _D @ theta,
                        "jac": lambda theta, _D=D: _D,
                    }
                )
            if support_rows is not None and support_rhs is not None:
                result.append(
                    {
                        "type": "ineq",
                        "fun": lambda theta, _S=support_rows, _b=support_rhs: (
                            _S @ theta - _b
                        ),
                        "jac": lambda theta, _S=support_rows: _S,
                    }
                )
            if nonlinear is not None:
                # Issue #116: the scaled support rows g(θ) ≥ 0 with their
                # analytic Jacobian (ADR 0005 Decision 2).
                result.append(
                    {
                        "type": "ineq",
                        "fun": lambda theta, _g=nonlinear: _g(theta)[0],
                        "jac": lambda theta, _g=nonlinear: _g(theta)[1],
                    }
                )
            C, _ = self._boundary_matrix()
            for row, (index, value) in zip(C, self._boundary(), strict=True):
                result.append(
                    {
                        "type": "eq",
                        "fun": lambda theta, _i=index, _v=value: theta[_i] - _v,
                        "jac": lambda theta, _e=row: _e,
                    }
                )
            return result

        lcs: list[LinearConstraint | NonlinearConstraint] = []
        if D.shape[0]:
            lcs.append(LinearConstraint(D, lb=0.0, ub=np.inf))
        if support_rows is not None and support_rhs is not None:
            lcs.append(LinearConstraint(support_rows, lb=support_rhs, ub=np.inf))
        if nonlinear is not None:
            lcs.append(_scaled_support_nonlinear_constraint(nonlinear))
        if self.lower is not None or self.upper is not None:
            C, d = self._boundary_matrix()
            lcs.append(LinearConstraint(C, lb=d, ub=d))
        return lcs


def _constraint_parts(
    n_params: int,
    total: int,
    *,
    nonneg_lower: bool = False,
    X: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    q_s: int = 0,
    X_scale: NDArray[np.float64] | None = None,
) -> _ConstraintParts:
    """Build and validate the unreduced row blocks of a shift fit.

    Built once per fit by ``_rows.FitRows.shift``, which reads its range
    rows from them and then reduces them (:meth:`_ConstraintParts.reduced`).

    Parameters
    ----------
    n_params:
        Number of Bernstein coefficients (= ``BernsteinBasis.order + 1``).
    total:
        Full parameter-vector length ``n_params + q_d + q_s``.
    nonneg_lower:
        If ``True``, add the exponential support rows ``h(a|x_i) ≥ 0``
        (ADR 0005).
    X:
        Shift design, shape ``(n, q_d)``; consulted only with
        ``nonneg_lower``.
    offset:
        Per-observation offset, shape ``(n,)``, or ``None``; consulted only
        with ``nonneg_lower``. It moves the support right-hand side to
        ``−offset_i`` (issue #160).
    q_s:
        Number of scaling columns, the trailing ``γ`` block, which no linear
        row touches.
    X_scale:
        Scaling design, shape ``(n, q_s)``; consulted only with
        ``nonneg_lower`` where the support rows are nonlinear.

    Returns
    -------
    _ConstraintParts
        ``D``, padded to ``total`` columns; with ``nonneg_lower`` either the
        linear support rows or, when they are non-linear in ``γ``
        (``q_s > 0`` with a shift block or a non-zero offset; ADR 0005
        Decision 2, issues #115 and #116), the nonlinear block
        :class:`ScaledSupportConstraint`. No boundary row.

    Raises
    ------
    ValueError
        As :func:`_assemble_constraint_arrays` and
        :func:`_scaled_support_block`.

    Notes
    -----
    Without a shift block and with a zero offset the scaled support rule
    ``θ_b[0]·exp(0.5·x_s,i·γ) ≥ 0`` collapses to the linear row
    ``θ_b[0] ≥ 0`` (ADR 0005 Decision 2, simplification 1; issue #114).
    """
    if (
        nonneg_lower
        and q_s > 0
        and _scaled_support_is_nonlinear(n_params, total, q_s, X, offset)
    ):
        # Issues #115 / #116: θ_b[0]·f_i + X_i·β ≥ −offset_i is non-linear in
        # γ; the linear block keeps monotonicity only and the support rows
        # become the nonlinear block (ADR 0005 Decision 3).
        nonlinear = _scaled_support_block(n_params, total, q_s, X, X_scale, offset)
        return _ConstraintParts(
            n_params=n_params,
            total=total,
            D=_difference_matrix(n_params, total),
            support_rows=None,
            support_rhs=None,
            nonlinear=nonlinear,
        )
    D, support_rows, support_rhs = _assemble_constraint_arrays(
        n_params,
        total,
        nonneg_lower=nonneg_lower,
        X=X,
        offset=offset,
        q_s=q_s,
    )
    return _ConstraintParts(
        n_params=n_params,
        total=total,
        D=D,
        support_rows=support_rows,
        support_rhs=support_rhs,
        nonlinear=None,
    )
