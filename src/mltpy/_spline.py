"""R's monotone Hyman spline and linear ``approx``, for the ``qmlt`` inversion.

R's ``qmlt`` inverts a right-censored CDF grid through ``mlt:::.invf``::

    s <- spline(x = qq, y = pr, method = "hyman")
    approx(x = s$y, y = s$x, xout = p, yleft = -Inf, yright = Inf)

This module ports both calls (R 4.6.1: ``stats::spline``,
``stats:::regularize.values``, ``stats:::hyman_filter``,
``stats:::spl_coef_conv``, ``stats::approx`` and the C routines
``SplineCoef``, ``SplineEval`` and ``approx1``), with numpy only, for
``model._qmlt_inverse_curve`` (issue #303).  R's ``"collapsing to unique 'x'
values"`` warning is not reproduced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SplineCoefficients:
    """A cubic spline in R's ``SplineCoef`` form.

    On ``[x_i, x_{i+1})``, ``s(u) = y_i + dx·(b_i + dx·(c_i + dx·d_i))`` with
    ``dx = u − x_i``; the last node's coefficients extend the spline past it.
    """

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    b: NDArray[np.float64]
    c: NDArray[np.float64]
    d: NDArray[np.float64]


def _as_pair(x: ArrayLike, y: ArrayLike) -> tuple[NDArray[np.float64], ...]:
    """Validated float64 copies of ``x`` and ``y``: 1-D, equal length, finite."""
    xa = np.array(x, dtype=np.float64)
    ya = np.array(y, dtype=np.float64)
    for name, arr in (("x", xa), ("y", ya)):
        if arr.ndim != 1:
            raise ValueError(
                f"'{name}' must be one-dimensional; got an array of shape {arr.shape}."
            )
    if xa.size != ya.size:
        raise ValueError(
            f"'x' and 'y' must have the same length; got {xa.size} and {ya.size}."
        )
    for name, arr in (("x", xa), ("y", ya)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        if bad:
            raise ValueError(f"'{name}' must be finite; got {bad} non-finite value(s).")
    return xa, ya


def regularize_values(
    x: ArrayLike, y: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """R's ``regularize.values(x, y, ties = mean)``.

    Parameters
    ----------
    x, y:
        Finite 1-D arrays of equal length.

    Returns
    -------
    The distinct values of ``x`` in increasing order, and for each the mean
    of its ``y`` values.

    Raises
    ------
    ValueError
        If ``x`` or ``y`` is not 1-D, not finite, or their lengths differ.
    """
    xa, ya = _as_pair(x, y)
    order = np.argsort(xa, kind="stable")
    xs = xa[order]
    ys = ya[order]
    if xs.size == 0:
        return xs, ys
    ux, start, counts = np.unique(xs, return_index=True, return_counts=True)
    if ux.size == xs.size:
        return xs, ys
    uy = np.add.reduceat(ys, start) / counts
    return ux, uy


def r_seq(start: float, stop: float, length_out: int) -> NDArray[np.float64]:
    """R's ``seq.int(start, stop, length.out = length_out)``.

    ``start + i·by`` for ``i < length_out − 1``, with
    ``by = (stop − start)/(length_out − 1)``, and ``stop`` as the last
    point.  R's arm64 build fuses ``start + i·by`` into one multiply-add, so
    its points can differ from these in the last bit.

    Raises
    ------
    ValueError
        If ``length_out < 1``.
    """
    if length_out < 1:
        raise ValueError(f"'length_out' must be >= 1; got {length_out}.")
    out = np.empty(length_out, dtype=np.float64)
    out[0] = start
    if length_out > 1:
        by = (stop - start) / float(length_out - 1)
        out[1:-1] = start + np.arange(1, length_out - 1, dtype=np.float64) * by
        out[-1] = stop
    return out


def _fmm(
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """R's C ``fmm_spline``: Forsythe, Malcolm and Moler cubic coefficients.

    The end conditions match the third derivative of the cubic through the
    first (last) four points; with three points they are zero, with two
    the spline is the line through them.  A literal port of the 1-based C
    loops (``n`` is at most a few dozen here).
    """
    n = x.size
    b = np.zeros(n, dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)
    d = np.zeros(n, dtype=np.float64)
    if n < 3:
        t = (y[1] - y[0]) / (x[1] - x[0])
        b[:] = t
        return b, c, d

    # 1-based views as in splines.c: X[i] = x[i - 1].
    X = np.concatenate(([0.0], x))
    Y = np.concatenate(([0.0], y))
    B = np.zeros(n + 1)
    C = np.zeros(n + 1)
    D = np.zeros(n + 1)
    nm1 = n - 1

    # Tridiagonal system: B diagonal, D off-diagonal, C right-hand side.
    D[1] = X[2] - X[1]
    C[2] = (Y[2] - Y[1]) / D[1]
    for i in range(2, n):
        D[i] = X[i + 1] - X[i]
        B[i] = 2.0 * (D[i - 1] + D[i])
        C[i + 1] = (Y[i + 1] - Y[i]) / D[i]
        C[i] = C[i + 1] - C[i]

    # End conditions: third derivatives from divided differences.
    B[1] = -D[1]
    B[n] = -D[nm1]
    C[1] = 0.0
    C[n] = 0.0
    if n > 3:
        C[1] = C[3] / (X[4] - X[2]) - C[2] / (X[3] - X[1])
        C[n] = C[nm1] / (X[n] - X[n - 2]) - C[n - 2] / (X[nm1] - X[n - 3])
        C[1] = C[1] * D[1] * D[1] / (X[4] - X[1])
        C[n] = -C[n] * D[nm1] * D[nm1] / (X[n] - X[n - 3])

    # Gaussian elimination.
    for i in range(2, n + 1):
        t = D[i - 1] / B[i - 1]
        B[i] = B[i] - t * D[i - 1]
        C[i] = C[i] - t * C[i - 1]

    # Backward substitution.
    C[n] = C[n] / B[n]
    for i in range(nm1, 0, -1):
        C[i] = (C[i] - D[i] * C[i + 1]) / B[i]

    # Polynomial coefficients.
    B[n] = (Y[n] - Y[n - 1]) / D[nm1] + D[nm1] * (C[nm1] + 2.0 * C[n])
    for i in range(1, nm1 + 1):
        B[i] = (Y[i + 1] - Y[i]) / D[i] - D[i] * (C[i + 1] + 2.0 * C[i])
        D[i] = (C[i + 1] - C[i]) / D[i]
        C[i] = 3.0 * C[i]
    C[n] = 3.0 * C[n]
    D[n] = D[nm1]
    return B[1:].copy(), C[1:].copy(), D[1:].copy()


def _hyman_filter(
    x: NDArray[np.float64], y: NDArray[np.float64], b: NDArray[np.float64]
) -> NDArray[np.float64]:
    """R's ``stats:::hyman_filter``: clamp each slope to keep ``s`` monotone.

    With secants ``S_i`` and ``S_{-1} = S_0``, ``S_{n−1} = S_{n−2}``, slope
    ``b_i`` is clamped to ``[0, 3·min(|S_{i−1}|, |S_i|)]``, or its mirror
    where the direction (``S_i`` if both secants share a sign, else ``b_i``)
    is negative.
    """
    ss = np.diff(y) / np.diff(x)
    s0 = np.concatenate((ss[:1], ss))
    s1 = np.concatenate((ss, ss[-1:]))
    t1 = np.minimum(np.abs(s0), np.abs(s1))
    sig = b.copy()
    same = s0 * s1 > 0.0
    sig[same] = s1[same]
    up = sig >= 0.0
    out = b.copy()
    out[up] = np.minimum(np.maximum(0.0, b[up]), 3.0 * t1[up])
    out[~up] = np.maximum(np.minimum(0.0, b[~up]), -3.0 * t1[~up])
    return out


def _spl_coef_conv(
    x: NDArray[np.float64], y: NDArray[np.float64], b: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """R's ``stats:::spl_coef_conv``: ``c, d`` of the Hermite cubic on ``b``."""
    h = np.diff(x)
    dy = -np.diff(y)
    b0 = b[:-1]
    b1 = b[1:]
    cc = -(3.0 * dy + (2.0 * b0 + b1) * h) / h**2
    c1 = (3.0 * dy[-1] + (b0[-1] + 2.0 * b1[-1]) * h[-1]) / h[-1] ** 2
    dd = (2.0 * dy / h + b0 + b1) / h**2
    return np.concatenate((cc, [c1])), np.concatenate((dd, dd[-1:]))


def hyman_coefficients(
    x: ArrayLike, y: ArrayLike, *, filter_slopes: bool = True
) -> SplineCoefficients:
    """The spline of R's ``spline(x, y, method = "hyman")``, as coefficients.

    Parameters
    ----------
    x, y:
        Finite 1-D arrays of equal length.  Regularised first: sorted by
        ``x``, tied ``x`` merged by the mean of their ``y``.
    filter_slopes:
        ``False`` skips ``hyman_filter`` and returns R's FMM spline
        (``method = "fmm"``); a test reference for which slopes were clamped.

    Returns
    -------
    SplineCoefficients
        On the regularised nodes.

    Raises
    ------
    ValueError
        If ``x`` or ``y`` is not 1-D or not finite, their lengths differ,
        fewer than two distinct ``x`` remain, or (with ``filter_slopes``)
        the regularised ``y`` is neither non-decreasing nor non-increasing.

    Notes
    -----
    R fits FMM coefficients (``SplineCoef``), clamps each slope ``b_i`` with
    ``hyman_filter`` and rebuilds ``c, d`` from the clamped ``b`` with
    ``spl_coef_conv``: on ``[x_i, x_{i+1}]`` with ``h = x_{i+1} − x_i``,
    ``Δ = y_{i+1} − y_i``::

        c_i = (3Δ − (2 b_i + b_{i+1}) h) / h²
        d_i = (−2Δ/h + b_i + b_{i+1}) / h²

    the Hermite cubic through both nodes with end slopes ``b_i, b_{i+1}``.
    Where no slope is clamped the result is the FMM spline.
    """
    ux, uy = regularize_values(x, y)
    if ux.size < 2:
        raise ValueError(
            f"'x' must hold at least 2 distinct values for a spline; got {ux.size}."
        )
    dy = np.diff(uy)
    if filter_slopes and not (np.all(dy >= 0.0) or np.all(dy <= 0.0)):
        raise ValueError(
            "'y' must be increasing or decreasing for method 'hyman' (after "
            "merging tied x); it rises and falls."
        )
    b, c, d = _fmm(ux, uy)
    if filter_slopes:
        b = _hyman_filter(ux, uy, b)
        c, d = _spl_coef_conv(ux, uy, b)
    return SplineCoefficients(x=ux, y=uy, b=b, c=c, d=d)


def spline_eval(coef: SplineCoefficients, u: ArrayLike) -> NDArray[np.float64]:
    """R's C ``spline_eval`` (non-periodic) at the points ``u``.

    R walks the points in order from segment ``i = 0``.  It keeps the current
    segment while ``x_i ≤ u ≤ x_{i+1}`` (any ``u ≥ x_i`` on the last), and
    otherwise binary-searches the segment with ``x_i ≤ u < x_{i+1}`` (the
    first left of ``x_0``, the last from ``x_{n−1}`` on).  So a point exactly
    on a node ``x_k`` reached from segment ``k − 1`` stays in it; the value
    agrees with segment ``k``'s to rounding, and is reproduced exactly here.

    Notes
    -----
    For non-decreasing ``u`` the search result ``k`` differs from R's
    segment only at such node hits, so only those are walked in order;
    other ``u`` are walked point by point.
    """
    ua = np.asarray(u, dtype=np.float64)
    x = coef.x
    n = x.size
    seg = np.clip(np.searchsorted(x, ua, side="right") - 1, 0, n - 1)
    if ua.ndim == 1 and np.all(np.diff(ua) >= 0.0):
        hits = np.flatnonzero((seg >= 1) & (ua == x[seg]))
        for idx in hits:
            prev = int(seg[idx - 1]) if idx > 0 else 0
            if prev == seg[idx] - 1:
                seg[idx] = prev
    else:
        flat = ua.reshape(-1)
        walk = seg.reshape(-1)
        i = 0
        for k, ul in enumerate(flat):
            if ul < x[i] or (i < n - 1 and x[i + 1] < ul):
                i = int(walk[k])
            walk[k] = i
        seg = walk.reshape(ua.shape)
    dx = ua - x[seg]
    return coef.y[seg] + dx * (coef.b[seg] + dx * (coef.c[seg] + dx * coef.d[seg]))


def hyman_spline(
    x: ArrayLike, y: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """R's ``spline(x, y, method = "hyman")`` with its default output grid.

    Parameters
    ----------
    x, y:
        Finite 1-D arrays of equal length; ``y`` monotone once tied ``x``
        are merged by the mean of their ``y``.

    Returns
    -------
    xout:
        ``seq.int(min x, max x, length.out = 3·n)``, ``n`` the number of
        distinct ``x``.
    yout:
        The monotone Hyman spline at ``xout``.

    Raises
    ------
    ValueError
        As :func:`hyman_coefficients`.

    Notes
    -----
    Hyman (1983), "Accurate monotonicity preserving cubic interpolation",
    SIAM J. Sci. Stat. Comput. 4(4), 645–654; R's implementation clamps the
    FMM slopes (see :func:`hyman_coefficients`).

    Examples
    --------
    >>> import numpy as np
    >>> xout, yout = hyman_spline(np.array([0.0, 1.0]), np.array([0.0, 2.0]))
    >>> xout.size, float(yout[-1])
    (6, 2.0)
    """
    coef = hyman_coefficients(x, y)
    xout = r_seq(float(coef.x[0]), float(coef.x[-1]), 3 * coef.x.size)
    return xout, spline_eval(coef, xout)


def approx_sorted(
    x: NDArray[np.float64], y: NDArray[np.float64], xout: ArrayLike
) -> NDArray[np.float64]:
    """R's C ``approx1`` (linear, ``yleft = −Inf``, ``yright = Inf``).

    ``x`` must be strictly increasing with at least one point, as
    :func:`regularize_values` returns it; an empty ``x`` raises
    ``ValueError``.  A point outside ``[x_0, x_{n−1}]``
    gets ``∓inf``, a node its ``y``, ``NaN`` stays ``NaN``; otherwise
    ``y_i + (y_j − y_i)·((v − x_i)/(x_j − x_i))``.
    """
    n = x.size
    if n == 0:
        raise ValueError("'x' must hold at least 1 value; got 0.")
    v = np.asarray(xout, dtype=np.float64)
    out = np.full(v.shape, np.nan, dtype=np.float64)
    out[v < x[0]] = -np.inf
    out[v > x[-1]] = np.inf
    inside = (v >= x[0]) & (v <= x[-1])
    if n == 1:
        out[inside] = y[0]
        return out
    vi = v[inside]
    i = np.clip(np.searchsorted(x, vi, side="right") - 1, 0, n - 2)
    j = i + 1
    val = y[i] + (y[j] - y[i]) * ((vi - x[i]) / (x[j] - x[i]))
    val = np.where(vi == x[i], y[i], val)
    val = np.where(vi == x[j], y[j], val)
    out[inside] = val
    return out


def approx(x: ArrayLike, y: ArrayLike, xout: ArrayLike) -> NDArray[np.float64]:
    """R's ``approx(x, y, xout, yleft = -Inf, yright = Inf)$y``.

    Parameters
    ----------
    x, y:
        Finite 1-D arrays of equal length; sorted by ``x`` and tied ``x``
        merged by the mean of their ``y`` (``ties = mean``).
    xout:
        Points to interpolate at.

    Returns
    -------
    NDArray[np.float64]
        Linear interpolation at ``xout``; ``−inf`` left of ``min x``,
        ``inf`` right of ``max x``, ``NaN`` at ``NaN``.

    Raises
    ------
    ValueError
        If ``x`` or ``y`` is not 1-D or not finite, their lengths differ, or
        fewer than two distinct ``x`` remain (R: "need at least two non-NA
        values to interpolate").

    Examples
    --------
    >>> import numpy as np
    >>> approx(np.array([0.0, 1.0, 1.0, 2.0]), np.array([0.0, 1.0, 3.0, 4.0]), [1.0])
    array([2.])
    """
    ux, uy = regularize_values(x, y)
    if ux.size < 2:
        raise ValueError(
            f"'x' must hold at least 2 distinct values to interpolate; got {ux.size}."
        )
    return approx_sorted(ux, uy, xout)
