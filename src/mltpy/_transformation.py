"""The fitted transformation h(y|x) at given parameters, on new data (#317).

The single place where a fitted parameter vector is split into its
parameter layout (CLAUDE.md, Numerical invariants).  On the shift layout,
``theta = [θ_b | β | γ]`` with ``p = order + 1`` basis coefficients, ``q_d``
shift and ``q_s`` scaling coefficients, the transformation is

.. math::

    h(y \\mid x_d, x_s) = g(y)\\, s(x_s) + x_d^\\top β + \\text{offset},
    \\qquad g(y) = a(y)^\\top θ_b,
    \\qquad s(x_s) = \\exp(0.5\\, x_s^\\top γ),

with the baseline transformation ``g = h_0`` and its y-derivative
``h'(y \\mid x) = a'(y)^\\top θ_b\\, s(x_s)``.  Quantile inversion (#318)
solves ``g(q) = (F^{-1}(p) − m)/s`` from :meth:`ShiftTransformation.row_terms`
``(s, m)`` and the value-only :meth:`ShiftTransformation.baseline`.

On the interaction layout ``theta = [vec_C(Θ) | γ]`` (#320, ADRs 0001 and
0003), with ``Θ`` of shape ``(p, q)`` flattened row-major and ``q_s`` scaling
coefficients, the baseline depends on ``x`` and there is no shift block:

.. math::

    h(y \\mid x, x_s) = g(y \\mid x)\\, s(x_s) + \\text{offset},
    \\qquad g(y \\mid x) = a(y)^\\top Θ\\, b(x).

Quantile inversion brackets ``g(· | x_i)`` per row by its values at the
support ends, from :meth:`InteractionTransformation.row_baseline`.

The module never warns: callers such as
:meth:`~mltpy.model.ConditionalTransformationModel.predict` derive their
warnings from its output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from mltpy.basis import BasisLike, InteractionBasis

# ---------------------------------------------------------------------------
# The θ splitters (moved here from likelihood.py, #317)
# ---------------------------------------------------------------------------


def _shift_blocks(
    theta: NDArray[np.float64], p: int, q_d: int, q_s: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Split ``theta = [θ_b | β | γ]`` into three blocks, absent ones empty."""
    return theta[:p], theta[p : p + q_d], theta[p + q_d : p + q_d + q_s]


def _split_theta(
    theta: NDArray[np.float64], p: int, X: NDArray[np.float64] | None
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Split the full parameter vector `theta` into basis coefficients and
    regression shifts.

    Parameters
    ----------
    theta : NDArray[np.float64]
        Fitted parameter vector of shape `(p + q,)` where `p` is the order of the
        Bernstein basis + 1, and `q` is the number of covariates (if any).
    p : int
        Number of Bernstein basis coefficients (`order + 1`).
    X : NDArray[np.float64] | None
        Covariate matrix of shape `(n, q)`, or None if no covariates are used.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64] | None]
        A tuple `(theta_b, beta)` where `theta_b` is the vector of basis coefficients
        and `beta` is the vector of regression coefficients (if `X` is provided).
    """
    theta_b = theta[:p]
    beta = theta[p:] if X is not None else None
    return theta_b, beta


def _split_theta_scaled(
    theta: NDArray[np.float64],
    p: int,
    q_d: int,
    q_s: int,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    """Split ``theta = [theta_b | beta | gamma]`` (ADR 0002, Decision 2).

    The likelihood's three-way split, over the same slices as
    :class:`ShiftTransformation`'s blocks, with ``None`` for an absent block.

    Parameters
    ----------
    theta:
        Parameter vector of length ``p + q_d + q_s``.
    p:
        Number of Bernstein basis coefficients (``basis.order + 1``).
    q_d:
        Number of shift-design columns (``X.shape[1]``; ``0`` if no ``X``).
    q_s:
        Number of scaling-design columns (``scaling.shape[1]``; ``0`` if
        ``scaling is None``).

    Returns
    -------
    tuple
        ``(theta_b, beta, gamma)``; ``beta`` is ``None`` when ``q_d == 0``
        and ``gamma`` is ``None`` when ``q_s == 0``.
    """
    theta_b, beta, gamma = _shift_blocks(theta, p, q_d, q_s)
    return theta_b, beta if q_d > 0 else None, gamma if q_s > 0 else None


def _split_interaction_theta(
    theta: NDArray[np.float64], pq: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Split ``theta = [vec_C(Θ) | γ]`` (ADR 0003, Decision 1).

    Parameters
    ----------
    theta:
        Parameter vector of length ``pq + q_s``.
    pq:
        ``p·q``, the number of entries of ``Θ``
        (:attr:`~mltpy.basis.InteractionBasis.n_params`).

    Returns
    -------
    tuple
        ``(vec_C(Θ), γ)``; ``γ`` has length zero without scaling.
    """
    return theta[:pq], theta[pq:]


# ---------------------------------------------------------------------------
# Results and the protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArgNames:
    """The caller's public parameter names, used in ``ValueError`` messages.

    :meth:`~mltpy.model.ConditionalTransformationModel.predict` passes
    ``ArgNames(y="y_new", X="X_new", X_scale="X_scale_new",
    offset="offset_new")`` so that an error names the argument its caller
    actually received.
    """

    y: str = "y"
    X: str = "X"
    X_scale: str = "X_scale"
    offset: str = "offset"


_DEFAULT_NAMES = ArgNames()


@dataclass(frozen=True, slots=True)
class Evaluation:
    """The transformation and its y-derivative at ``m`` points.

    Attributes
    ----------
    h:
        ``h(y_i | x_i)``, shape ``(m,)``, offset included.
    h_prime:
        ``∂h/∂y`` at ``(y_i, x_i)``, shape ``(m,)``.
    dh_dtheta:
        ``∂h/∂θ``, shape ``(m, n_θ)`` in ``theta`` column order, or ``None``
        unless requested with ``jacobian=True``.  A fixed coefficient's
        column is filled in like any other.
    dhprime_dtheta:
        ``∂h'/∂θ``, shape ``(m, n_θ)``, or ``None`` as for ``dh_dtheta``.
    """

    h: NDArray[np.float64]
    h_prime: NDArray[np.float64]
    dh_dtheta: NDArray[np.float64] | None = None
    dhprime_dtheta: NDArray[np.float64] | None = None


class FittedTransformation(Protocol):
    """A transformation ``h(y|x)`` at fixed parameters ``theta``.

    Implemented by :class:`ShiftTransformation` (``[θ_b | β | γ]``) and
    :class:`InteractionTransformation` (``[vec_C(Θ) | γ]``).  Build one with
    :func:`fitted_transformation`.
    """

    @property
    def theta(self) -> NDArray[np.float64]:
        """The full parameter vector, read-only."""
        ...

    @property
    def gamma(self) -> NDArray[np.float64]:
        """The scaling block ``γ``; length zero without scaling."""
        ...

    @property
    def n_params(self) -> int:
        """``len(theta)``."""
        ...

    def evaluate(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None,
        X_s: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        *,
        jacobian: bool = False,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> Evaluation:
        """``h``, ``h'`` and, with ``jacobian=True``, their θ-gradients."""
        ...

    def row_terms(
        self,
        X: NDArray[np.float64] | None,
        X_s: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        *,
        n_rows: int | None = None,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(s, m)`` per row, so that ``h = g·s + m``."""
        ...

    def baseline(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None,
        *,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> NDArray[np.float64]:
        """The baseline transformation ``g`` at ``y``, value only."""
        ...

    def baseline_derivative(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None,
        *,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> NDArray[np.float64]:
        """The baseline's y-derivative ``g'`` at ``y``."""
        ...


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _as_design(
    A: NDArray[np.float64] | None, q: int, name: str, what: str
) -> NDArray[np.float64] | None:
    """Validate a design matrix against its block size ``q``.

    ``None`` is required when ``q == 0`` and refused otherwise.  A 1-D array
    is one column, as at fit time.
    """
    if q == 0:
        if A is not None:
            raise ValueError(
                f"{name} must be None: the model has no {what} coefficients, "
                f"but {name} was given with shape {np.shape(A)}."
            )
        return None
    if A is None:
        raise ValueError(
            f"{name} must be provided: expected an array of shape (m, {q}) for "
            f"the model's {q} {what} coefficient(s), got None."
        )
    arr = np.asarray(A, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] != q:
        raise ValueError(
            f"{name} must have shape (m, {q}) for the model's {q} {what} "
            f"coefficient(s), got shape {np.shape(A)}."
        )
    return arr


def _as_offset(
    offset: NDArray[np.float64] | None, name: str
) -> NDArray[np.float64] | None:
    """Validate an offset: 1-D and finite, or ``None``."""
    if offset is None:
        return None
    arr = np.asarray(offset, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D of shape (m,), got shape {arr.shape}.")
    bad = np.flatnonzero(~np.isfinite(arr))
    if bad.size > 0:
        raise ValueError(
            f"{name} must be finite (no NaN or inf), got {bad.size} non-finite "
            f"value(s), first at index {int(bad[0])} ({arr[bad[0]]})."
        )
    return arr


def _common_rows(
    arrays: tuple[tuple[NDArray[np.float64] | None, str], ...],
    m: int | None,
    y_name: str,
) -> int:
    """The row count every given array broadcasts to.

    A single row broadcasts against any count; any other mismatch raises.
    ``m`` is the number of response values ``y_name``, when there are any;
    without it the count is that of the longest array, or 1.
    """
    rows = [(a.shape[0], name) for a, name in arrays if a is not None]
    if m is None:
        target = max((r for r, _ in rows), default=1)
        against = "the other row inputs"
    else:
        target = m
        against = f"the {m} values of {y_name}"
    for r, name in rows:
        if r not in (1, target):
            raise ValueError(
                f"{name} has {r} rows, expected 1 or {target} to match {against}."
            )
    return target


# ---------------------------------------------------------------------------
# The shift layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Rows:
    """Validated per-row terms of the shift layout, broadcast to ``m`` rows."""

    X: NDArray[np.float64] | None
    X_s: NDArray[np.float64] | None
    s: NDArray[np.float64] | None
    xbeta: NDArray[np.float64] | None
    offset: NDArray[np.float64] | None

    def add_terms(self, h: NDArray[np.float64]) -> NDArray[np.float64]:
        """``h + x_dᵀβ + offset``, adding the present terms in that order."""
        if self.xbeta is not None:
            h = h + self.xbeta
        if self.offset is not None:
            h = h + self.offset
        return h


@dataclass(frozen=True, slots=True)
class ShiftTransformation:
    """``h(y|x) = a(y)ᵀθ_b · exp(0.5·x_sᵀγ) + x_dᵀβ + offset``.

    The shift layout ``theta = [θ_b | β | γ]`` with ``p`` basis, ``q_d``
    shift and ``q_s`` scaling coefficients (ADR 0002).  Build it with
    :func:`fitted_transformation`; absent blocks are arrays of length zero.

    Parameters
    ----------
    basis:
        The response basis ``a(y)`` (any shift-path basis).
    theta:
        Parameters of length ``p + q_d + q_s``; stored as a read-only copy.
    p, q_d, q_s:
        Block sizes.
    """

    basis: BasisLike
    theta: NDArray[np.float64]
    p: int
    q_d: int
    q_s: int

    def __post_init__(self) -> None:
        theta = np.array(self.theta, dtype=np.float64)
        if theta.ndim != 1 or theta.size != self.p + self.q_d + self.q_s:
            raise ValueError(
                f"theta must be 1-D of length p + q_d + q_s = "
                f"{self.p + self.q_d + self.q_s}, got shape {theta.shape}."
            )
        theta.flags.writeable = False
        object.__setattr__(self, "theta", theta)

    @property
    def theta_b(self) -> NDArray[np.float64]:
        """Basis coefficients ``θ_b``, length ``p``."""
        return _shift_blocks(self.theta, self.p, self.q_d, self.q_s)[0]

    @property
    def beta(self) -> NDArray[np.float64]:
        """Shift coefficients ``β``, length ``q_d`` (zero without shift)."""
        return _shift_blocks(self.theta, self.p, self.q_d, self.q_s)[1]

    @property
    def gamma(self) -> NDArray[np.float64]:
        """Scaling coefficients ``γ``, length ``q_s`` (zero without scaling)."""
        return _shift_blocks(self.theta, self.p, self.q_d, self.q_s)[2]

    @property
    def n_params(self) -> int:
        """``p + q_d + q_s``."""
        return int(self.theta.size)

    def _rows(
        self,
        X: NDArray[np.float64] | None,
        X_s: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        m: int | None,
        names: ArgNames,
    ) -> tuple[_Rows, int]:
        """Validate the row inputs and broadcast them to a common count."""
        X_arr = _as_design(X, self.q_d, names.X, "shift")
        S_arr = _as_design(X_s, self.q_s, names.X_scale, "scaling")
        off = _as_offset(offset, names.offset)
        n = _common_rows(
            ((X_arr, names.X), (S_arr, names.X_scale), (off, names.offset)),
            m,
            names.y,
        )
        if X_arr is not None:
            X_arr = np.broadcast_to(X_arr, (n, self.q_d))
        if S_arr is not None:
            S_arr = np.broadcast_to(S_arr, (n, self.q_s))
        if off is not None:
            off = np.broadcast_to(off, (n,))
        # s_i = exp(0.5·x_s,i·γ), as in likelihood._ll_none and R mlt:::tmlt.
        s = None if S_arr is None else np.exp(0.5 * (S_arr @ self.gamma))
        xbeta = None if X_arr is None else X_arr @ self.beta
        return _Rows(X=X_arr, X_s=S_arr, s=s, xbeta=xbeta, offset=off), n

    def row_terms(
        self,
        X: NDArray[np.float64] | None,
        X_s: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        *,
        n_rows: int | None = None,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Per-row scale ``s`` and additive term ``m``, so ``h = g·s + m``.

        Parameters
        ----------
        X:
            Shift design, shape ``(n, q_d)``; ``None`` exactly when
            ``q_d == 0``.  A 1-D array is one column.
        X_s:
            Scaling design, shape ``(n, q_s)``; ``None`` exactly when
            ``q_s == 0``.
        offset:
            Offset, shape ``(n,)``, or ``None``.
        n_rows:
            The number of response values the rows belong to, such as the
            probabilities a quantile is sought for, or ``None``.  Each input
            then has ``n_rows`` rows or a single row, broadcast to
            ``n_rows``, as in :meth:`evaluate`; ``names.y`` names the
            responses in errors.
        names:
            The caller's parameter names for error messages.

        Returns
        -------
        tuple
            ``(s, m)``, each of shape ``(n,)``: ``s = exp(0.5·x_sᵀγ)`` (ones
            without scaling) and ``m = x_dᵀβ + offset`` (zeros when both
            are absent).  ``n`` is ``n_rows`` when given; otherwise
            the common row count of the inputs, one row broadcasting
            against the others, and with no input ``n = 1``.

        Raises
        ------
        ValueError
            If a design is given for an absent block or missing for a present
            one, has the wrong column count, the row counts disagree, or the
            offset is not 1-D and finite.
        """
        rows, n = self._rows(X, X_s, offset, n_rows, names)
        s = np.ones(n) if rows.s is None else rows.s
        return s, rows.add_terms(np.zeros(n))

    def baseline(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None = None,
        *,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> NDArray[np.float64]:
        """The baseline transformation ``g(y) = h_0(y) = a(y)ᵀθ_b``.

        A value-only evaluation for one-use points, such as quantile
        bisection midpoints and the ``qmlt`` grid: it uses the basis's
        uncached ``_evaluate_uncached`` where the basis has one (Bernstein
        and log-Bernstein), so those points neither build derivatives nor
        enter the shared Bernstein caches, and ``evaluate`` otherwise.  The
        values equal ``basis.evaluate(y) @ θ_b`` bit for bit.

        Parameters
        ----------
        y:
            Response values in the basis support, shape ``(m,)``.
        X:
            Not used on the shift layout, where ``g`` does not depend on
            ``x``; validated against ``q_d`` when given.
        names:
            The caller's parameter names for error messages.

        Returns
        -------
        NDArray of shape ``(m,)``.

        Raises
        ------
        ValueError
            If ``y`` leaves the basis support, or ``X`` is given with the
            wrong shape or on a model without shift coefficients.
        """
        if X is not None:
            _as_design(X, self.q_d, names.X, "shift")
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        evaluate = getattr(self.basis, "_evaluate_uncached", self.basis.evaluate)
        return cast(NDArray[np.float64], evaluate(y_arr) @ self.theta_b)

    def baseline_derivative(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None = None,
        *,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> NDArray[np.float64]:
        """The baseline's y-derivative ``g'(y) = a'(y)ᵀθ_b``.

        Parameters
        ----------
        y:
            Response values in the basis support, shape ``(m,)``.
        X:
            Not used on the shift layout; validated against ``q_d`` when
            given, as in :meth:`baseline`.
        names:
            The caller's parameter names for error messages.

        Returns
        -------
        NDArray of shape ``(m,)``; ``h'(y|x) = g'(y)·s(x_s)``.

        Raises
        ------
        ValueError
            If ``y`` leaves the basis support, or ``X`` is given with the
            wrong shape or on a model without shift coefficients.
        """
        if X is not None:
            _as_design(X, self.q_d, names.X, "shift")
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        dh: NDArray[np.float64] = self.basis.derivative(y_arr, order=1) @ self.theta_b
        return dh

    def evaluate(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None,
        X_s: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        *,
        jacobian: bool = False,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> Evaluation:
        """Evaluate ``h``, ``h'`` and optionally their θ-gradients.

        Parameters
        ----------
        y:
            Response values in the basis support, shape ``(m,)`` (raveled).
            NaN propagates to the rows it occupies.
        X, X_s, offset:
            As in :meth:`row_terms`.  Each has ``m`` rows or a single row,
            which is broadcast against the ``m`` values of ``y``.
        jacobian:
            Also return ``∂h/∂θ`` and ``∂h'/∂θ``.
        names:
            The caller's parameter names for error messages.

        Returns
        -------
        Evaluation
            ``h``, ``h_prime`` of shape ``(m,)``; with ``jacobian=True``,
            ``dh_dtheta`` and ``dhprime_dtheta`` of shape ``(m, n_params)``.

        Raises
        ------
        ValueError
            As :meth:`row_terms`, or if ``y`` leaves the basis support.

        Notes
        -----
        With ``g = a(y)ᵀθ_b``, ``g' = a'(y)ᵀθ_b`` and ``s = exp(0.5·x_sᵀγ)``:

        .. math::

            h = g s + x_d^\\top β + o, \\qquad h' = g' s,

            ∂h/∂θ = [a(y) s \\mid x_d \\mid 0.5\\, g s\\, x_s], \\qquad
            ∂h'/∂θ = [a'(y) s \\mid 0 \\mid 0.5\\, g' s\\, x_s].
        """
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        m = y_arr.shape[0]
        rows, _ = self._rows(X, X_s, offset, m, names)
        B = self.basis.evaluate(y_arr)  # (m, p)
        D = self.basis.derivative(y_arr, order=1)  # (m, p)
        g = B @ self.theta_b
        gp = D @ self.theta_b
        h = g
        hp = gp
        if rows.s is not None:
            h = h * rows.s
            hp = hp * rows.s
        h = rows.add_terms(h)
        if not jacobian:
            return Evaluation(h=h, h_prime=hp)

        s = np.ones(m) if rows.s is None else rows.s
        dh = np.zeros((m, self.n_params))
        dhp = np.zeros((m, self.n_params))
        p, q_d = self.p, self.q_d
        dh[:, :p] = B * s[:, None]
        dhp[:, :p] = D * s[:, None]
        if rows.X is not None:
            dh[:, p : p + q_d] = rows.X
        if rows.X_s is not None:
            dh[:, p + q_d :] = (0.5 * g * s)[:, None] * rows.X_s
            dhp[:, p + q_d :] = (0.5 * gp * s)[:, None] * rows.X_s
        return Evaluation(h=h, h_prime=hp, dh_dtheta=dh, dhprime_dtheta=dhp)


# ---------------------------------------------------------------------------
# The interaction layout
# ---------------------------------------------------------------------------


def _as_covariate(X: NDArray[np.float64] | None, name: str) -> NDArray[np.float64]:
    """Validate the x-basis covariate: required, shape ``(m,)`` or ``(m, 1)``.

    Returns it 1-D, as :meth:`~mltpy.basis.InteractionBasis._coerce_x` does.
    """
    if X is None:
        raise ValueError(
            f"{name} must be provided: expected the x-basis covariate of an "
            "InteractionBasis model, an array of shape (m,) or (m, 1), got None."
        )
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must have shape (m,) or (m, 1): an InteractionBasis model "
            f"has one x-basis covariate, got shape {np.shape(X)}."
        )
    return arr


@dataclass(frozen=True, slots=True)
class RowBaseline:
    """The baseline ``g(y | x_i) = a(y)ᵀΘ b(x_i)`` at fixed rows ``x_i``.

    Built by :meth:`InteractionTransformation.row_baseline`, which contracts
    ``x`` once, so that repeated evaluations in ``y`` (quantile bisection)
    touch only the y-basis.

    Attributes
    ----------
    y_basis:
        The response basis ``a``.
    coef:
        ``Θ b(x_i)`` per row, shape ``(m, p)``.
    """

    y_basis: BasisLike
    coef: NDArray[np.float64]

    def __call__(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """``g(y_i | x_i)``, row ``i`` at ``y[i]``, value only.

        Uses the y-basis's uncached ``_evaluate_uncached`` where it has one,
        as :meth:`ShiftTransformation.baseline` does, so one-use points
        neither build derivatives nor enter the shared Bernstein caches.
        """
        evaluate = getattr(self.y_basis, "_evaluate_uncached", self.y_basis.evaluate)
        A = evaluate(np.asarray(y, dtype=np.float64).ravel())  # (m, p)
        return cast(NDArray[np.float64], np.einsum("ij,ij->i", A, self.coef))

    def at(self, y0: float) -> NDArray[np.float64]:
        """``g(y0 | x_i)`` for every row at the one point ``y0``, shape ``(m,)``.

        At the support ends of a Bernstein y-basis these are ``Θ[0, :] b(x_i)``
        and ``Θ[-1, :] b(x_i)``, the per-row quantile bracket.
        """
        a0 = self.y_basis.evaluate(np.full(1, y0, dtype=np.float64))[0]  # (p,)
        return cast(NDArray[np.float64], self.coef @ a0)


@dataclass(frozen=True, slots=True)
class _InteractionRows:
    """Validated per-row terms of the interaction layout, broadcast to ``m``."""

    x: NDArray[np.float64]
    X_s: NDArray[np.float64] | None
    s: NDArray[np.float64] | None
    offset: NDArray[np.float64] | None


@dataclass(frozen=True, slots=True)
class InteractionTransformation:
    """``h(y|x) = a(y)ᵀΘ b(x) · exp(0.5·x_sᵀγ) + offset``.

    The interaction layout ``theta = [vec_C(Θ) | γ]``: ``Θ`` of shape
    ``(p, q)``, ``p`` y-basis and ``q`` x-basis functions, flattened
    row-major (``theta[i·q + j] = Θ[i, j]``), then ``q_s`` scaling
    coefficients (ADRs 0001 and 0003).  There is no shift block.  Build it
    with :func:`fitted_transformation`; ``γ`` has length zero without
    scaling.

    Parameters
    ----------
    basis:
        The model's :class:`~mltpy.basis.InteractionBasis`.
    theta:
        Parameters of length ``p·q + q_s``; stored as a read-only copy.
    q_s:
        Number of scaling coefficients.
    """

    basis: InteractionBasis
    theta: NDArray[np.float64]
    q_s: int

    def __post_init__(self) -> None:
        theta = np.array(self.theta, dtype=np.float64)
        n = self.basis.n_params + self.q_s
        if theta.ndim != 1 or theta.size != n:
            raise ValueError(
                f"theta must be 1-D of length p·q + q_s = {n} for the "
                f"InteractionBasis (p = {self.basis.n_y_params}, q = "
                f"{self.basis.n_x_params}) and q_s = {self.q_s}, got shape "
                f"{theta.shape}."
            )
        theta.flags.writeable = False
        object.__setattr__(self, "theta", theta)

    @property
    def Theta(self) -> NDArray[np.float64]:
        """The coefficient matrix ``Θ``, shape ``(p, q)``, read-only."""
        vec, _ = _split_interaction_theta(self.theta, self.basis.n_params)
        return vec.reshape(self.basis.n_y_params, self.basis.n_x_params)

    @property
    def gamma(self) -> NDArray[np.float64]:
        """Scaling coefficients ``γ``, length ``q_s`` (zero without scaling)."""
        return _split_interaction_theta(self.theta, self.basis.n_params)[1]

    @property
    def n_params(self) -> int:
        """``p·q + q_s``."""
        return int(self.theta.size)

    def _rows(
        self,
        X: NDArray[np.float64] | None,
        X_s: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        m: int | None,
        names: ArgNames,
    ) -> tuple[_InteractionRows, int]:
        """Validate the row inputs and broadcast them to a common count."""
        x = _as_covariate(X, names.X)
        S_arr = _as_design(X_s, self.q_s, names.X_scale, "scaling")
        off = _as_offset(offset, names.offset)
        n = _common_rows(
            ((x, names.X), (S_arr, names.X_scale), (off, names.offset)),
            m,
            names.y,
        )
        x = np.broadcast_to(x, (n,))
        if S_arr is not None:
            S_arr = np.broadcast_to(S_arr, (n, self.q_s))
        if off is not None:
            off = np.broadcast_to(off, (n,))
        # f_i = exp(0.5·x_s,i·γ), as in likelihood._interaction_baseline_factor.
        s = None if S_arr is None else np.exp(0.5 * (S_arr @ self.gamma))
        return _InteractionRows(x=x, X_s=S_arr, s=s, offset=off), n

    def row_terms(
        self,
        X: NDArray[np.float64] | None,
        X_s: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        *,
        n_rows: int | None = None,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Per-row scale ``s`` and additive term ``m``, so ``h = g·s + m``.

        Parameters
        ----------
        X:
            The x-basis covariate, shape ``(n,)`` or ``(n, 1)``; required,
            since it fixes the row count (``g`` itself depends on it, see
            :meth:`row_baseline`).
        X_s:
            Scaling design, shape ``(n, q_s)``; ``None`` exactly when
            ``q_s == 0``.
        offset:
            Offset, shape ``(n,)``, or ``None``.
        n_rows:
            As in :meth:`ShiftTransformation.row_terms`.
        names:
            The caller's parameter names for error messages.

        Returns
        -------
        tuple
            ``(s, m)``, each of shape ``(n,)``: ``s = exp(0.5·x_sᵀγ)`` (ones
            without scaling) and ``m = offset`` (zeros without one).

        Raises
        ------
        ValueError
            If ``X`` is missing or not one covariate column, a scaling design
            is given for an absent block or missing for a present one, the
            row counts disagree, or the offset is not 1-D and finite.
        """
        rows, n = self._rows(X, X_s, offset, n_rows, names)
        s = np.ones(n) if rows.s is None else rows.s
        m = np.zeros(n) if rows.offset is None else np.array(rows.offset)
        return s, m

    def row_baseline(
        self,
        X: NDArray[np.float64] | None,
        *,
        n_rows: int | None = None,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> RowBaseline:
        """The baseline ``g(· | x_i)`` at fixed rows, for repeated evaluation.

        Parameters
        ----------
        X:
            The x-basis covariate, shape ``(n,)`` or ``(n, 1)``.
        n_rows:
            The number of response values the rows belong to, or ``None``;
            a single row then broadcasts to ``n_rows``.
        names:
            The caller's parameter names for error messages.

        Returns
        -------
        RowBaseline
            With ``coef = b(x_i)ᵀΘᵀ`` of shape ``(n, p)``.

        Raises
        ------
        ValueError
            If ``X`` is missing, not one covariate column, has a row count
            other than 1 or ``n_rows``, or leaves the x-basis support.
        """
        x = _as_covariate(X, names.X)
        n = _common_rows(((x, names.X),), n_rows, names.y)
        x = np.broadcast_to(x, (n,))
        return RowBaseline(
            y_basis=self.basis.y_basis,
            coef=self.basis.x_basis.evaluate(x) @ self.Theta.T,
        )

    def baseline(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None,
        *,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> NDArray[np.float64]:
        """The baseline transformation ``g(y_i | x_i) = a(y_i)ᵀΘ b(x_i)``.

        Value only, through :class:`RowBaseline`.

        Parameters
        ----------
        y:
            Response values in the y-basis support, shape ``(m,)``.
        X:
            The x-basis covariate, ``m`` rows or a single row.
        names:
            The caller's parameter names for error messages.

        Returns
        -------
        NDArray of shape ``(m,)``.

        Raises
        ------
        ValueError
            As :meth:`row_baseline`, or if ``y`` leaves the support.
        """
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        return self.row_baseline(X, n_rows=y_arr.size, names=names)(y_arr)

    def baseline_derivative(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None,
        *,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> NDArray[np.float64]:
        """The baseline's y-derivative ``g'(y_i | x_i) = a'(y_i)ᵀΘ b(x_i)``.

        Parameters
        ----------
        y, X, names:
            As in :meth:`baseline`.

        Returns
        -------
        NDArray of shape ``(m,)``; ``h'(y|x) = g'(y|x)·s(x_s)``.

        Raises
        ------
        ValueError
            As :meth:`baseline`.
        """
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        coef = self.row_baseline(X, n_rows=y_arr.size, names=names).coef
        dA = self.basis.y_basis.derivative(y_arr, order=1)
        return cast(NDArray[np.float64], np.einsum("ij,ij->i", dA, coef))

    def evaluate(
        self,
        y: NDArray[np.float64],
        X: NDArray[np.float64] | None,
        X_s: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        *,
        jacobian: bool = False,
        names: ArgNames = _DEFAULT_NAMES,
    ) -> Evaluation:
        """Evaluate ``h``, ``h'`` and optionally their θ-gradients.

        Parameters
        ----------
        y:
            Response values in the y-basis support, shape ``(m,)``
            (raveled).  NaN propagates to the rows it occupies.
        X:
            The x-basis covariate, shape ``(m,)`` or ``(m, 1)``, or a single
            row broadcast against the ``m`` values of ``y``.
        X_s, offset:
            As in :meth:`row_terms`.
        jacobian:
            Also return ``∂h/∂θ`` and ``∂h'/∂θ``.
        names:
            The caller's parameter names for error messages.

        Returns
        -------
        Evaluation
            ``h``, ``h_prime`` of shape ``(m,)``; with ``jacobian=True``,
            ``dh_dtheta`` and ``dhprime_dtheta`` of shape ``(m, n_params)``
            in ``theta`` column order.

        Raises
        ------
        ValueError
            As :meth:`row_terms`, or if ``y`` or ``X`` leaves its basis's
            support.

        Notes
        -----
        ``x`` is contracted first, ``c_i = Θ b(x_i)``, so no ``(m, p·q)``
        design is built unless the Jacobian is requested.  With
        ``g = a(y)ᵀc``, ``g' = a'(y)ᵀc`` and ``s = exp(0.5·x_sᵀγ)``:

        .. math::

            h = g s + o, \\qquad h' = g' s,

            ∂h/∂θ = [s\\,(a(y) ⊗ b(x)) \\mid 0.5\\, g s\\, x_s], \\qquad
            ∂h'/∂θ = [s\\,(a'(y) ⊗ b(x)) \\mid 0.5\\, g' s\\, x_s],

        the Kronecker products in the row-major order of ``vec_C(Θ)``.
        """
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        m = y_arr.shape[0]
        rows, _ = self._rows(X, X_s, offset, m, names)
        A, dA = self.basis.y_basis.evaluate_with_derivative(y_arr)  # (m, p)
        Bx = self.basis.x_basis.evaluate(rows.x)  # (m, q)
        coef = Bx @ self.Theta.T  # (m, p)
        g = np.einsum("ij,ij->i", A, coef)
        gp = np.einsum("ij,ij->i", dA, coef)
        h = g
        hp = gp
        if rows.s is not None:
            h = h * rows.s
            hp = hp * rows.s
        if rows.offset is not None:
            h = h + rows.offset
        if not jacobian:
            return Evaluation(h=h, h_prime=hp)

        s = np.ones(m) if rows.s is None else rows.s
        pq = self.basis.n_params
        dh = np.zeros((m, self.n_params))
        dhp = np.zeros((m, self.n_params))
        dh[:, :pq] = (A[:, :, None] * Bx[:, None, :]).reshape(m, pq) * s[:, None]
        dhp[:, :pq] = (dA[:, :, None] * Bx[:, None, :]).reshape(m, pq) * s[:, None]
        if rows.X_s is not None:
            dh[:, pq:] = (0.5 * g * s)[:, None] * rows.X_s
            dhp[:, pq:] = (0.5 * gp * s)[:, None] * rows.X_s
        return Evaluation(h=h, h_prime=hp, dh_dtheta=dh, dhprime_dtheta=dhp)


# ---------------------------------------------------------------------------
# The factory
# ---------------------------------------------------------------------------


def fitted_transformation(
    basis: BasisLike | InteractionBasis,
    theta: NDArray[np.float64],
    scaling: NDArray[np.float64] | None,
) -> FittedTransformation:
    """Build the transformation for ``theta`` on the basis's parameter layout.

    The only place that dispatches on the layout.  On the shift layout it
    takes ``p = basis.order + 1``, ``q_s`` from ``scaling.shape[1]`` (0
    without scaling) and ``q_d = len(theta) − p − q_s``.  On an
    :class:`~mltpy.basis.InteractionBasis` it takes ``q_s`` likewise and
    requires ``len(theta) = p·q + q_s``.

    Parameters
    ----------
    basis:
        The model's basis.
    theta:
        The parameter vector, 1-D.
    scaling:
        The model's scaling design (only its column count is read), or
        ``None``.

    Returns
    -------
    FittedTransformation
        An :class:`InteractionTransformation` on an
        :class:`~mltpy.basis.InteractionBasis`, else a
        :class:`ShiftTransformation`.

    Raises
    ------
    ValueError
        If ``theta`` is too short for the basis and scaling blocks (a
        negative ``q_d``), or on an ``InteractionBasis`` not of length
        ``p·q + q_s``.
    """
    theta_arr = np.asarray(theta, dtype=np.float64)
    q_s = 0 if scaling is None else int(np.shape(scaling)[1])
    if isinstance(basis, InteractionBasis):
        return InteractionTransformation(basis=basis, theta=theta_arr, q_s=q_s)
    p = basis.order + 1
    q_d = int(theta_arr.size) - p - q_s
    if q_d < 0:
        raise ValueError(
            f"theta has {theta_arr.size} entries, fewer than the p + q_s = "
            f"{p + q_s} that the basis (p = {p}) and the scaling design "
            f"(q_s = {q_s}) need; q_d = {q_d} would be negative."
        )
    return ShiftTransformation(basis=basis, theta=theta_arr, p=p, q_d=q_d, q_s=q_s)
