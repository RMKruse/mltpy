"""Test-only likelihood oracle ported from the mathematics audits (issues 173/183).

Nothing here imports ``mltpy``.  The Bernstein basis is the textbook formula,
calibrated against exact rational arithmetic (``fractions.Fraction``); the row
likelihoods are written out from the model definition

    h(y|x)  = h0(y) * exp(0.5 * x_s @ gamma) + x_d @ beta + offset
    h'(y|x) = h0'(y) * exp(0.5 * x_s @ gamma)

with no clipping.  Every primitive accepts complex input so that complex-step
differentiation gives gradients free of subtractive cancellation (analytic
links only: normal, logistic, min/max extreme value, Cauchy).  Interval
probabilities pick the survival route in the upper half-line and the CDF route
in the lower one, so neither tail suffers cancellation.

Exponential follows R ``pexp``/``dexp`` (F = 0 below the support) for
censored contributions and the documented full-line extension
``log f = -h`` for exact rows (the library convention, ADR 0005). An interval's
lower endpoint or a survival term with ``-KINK_BAND <= Re h <= 0`` keeps its
``pexp`` value, but its complex-step derivative is the feasible side's: that
of ``log(exp(-h_lo) - exp(-h_hi))`` or ``-h`` (ADR 0011, Decision 1). On the
feasible set h(a|x_i) >= 0 the likelihood equals that smooth extension, so its
KKT conditions are the extension's. Truncation corrections use the same terms.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy import special

type Arr = NDArray[np.float64]
# NumPy ufunc typing loses precision for mixed real/complex operations.
type CArr = NDArray[np.inexact[Any]]
type Scalar = float | complex
type Objective = Callable[[CArr], Scalar]

LINKS = (
    "normal",
    "logistic",
    "min_extreme_value",
    "max_extreme_value",
    "exponential",
    "laplace",
    "cauchy",
)
ANALYTIC = {"normal", "logistic", "min_extreme_value", "max_extreme_value", "cauchy"}
# ADR 0011, Decision 1: a censored exponential endpoint with -KINK_BAND <= Re h
# <= 0 keeps its pexp value but is differentiated from the feasible side.  The
# band is the checker's primal-feasibility tolerance, not the library's
# _EXPON_SUPPORT_TOL; it is written out because the oracle imports neither.
KINK_BAND = 1e-8


# ---------------------------------------------------------------------------
# Bernstein basis
# ---------------------------------------------------------------------------


def bernstein(y: Arr, order: int, support: tuple[float, float]) -> tuple[Arr, Arr]:
    """Values and y-derivatives of the Bernstein basis, ascending degree."""
    a, b = support
    t = (np.asarray(y, dtype=np.float64) - a) / (b - a)
    k = np.arange(order + 1)
    binom = np.array([comb(order, j) for j in k], dtype=np.float64)
    B = binom * t[:, None] ** k * (1.0 - t[:, None]) ** (order - k)
    if order == 0:
        return B, np.zeros_like(B)
    km = np.arange(order)
    bm = np.array([comb(order - 1, j) for j in km], dtype=np.float64)
    Bm = bm * t[:, None] ** km * (1.0 - t[:, None]) ** (order - 1 - km)
    pad = np.zeros((len(t), 1))
    D = order / (b - a) * (np.hstack([pad, Bm]) - np.hstack([Bm, pad]))
    return B, D


def bernstein_exact(
    y: Fraction, order: int, support: tuple[Fraction, Fraction]
) -> tuple[list[Fraction], list[Fraction]]:
    """Exact rational Bernstein values and derivatives (calibration oracle)."""
    a, b = support
    t = (y - a) / (b - a)
    vals = [comb(order, j) * t**j * (1 - t) ** (order - j) for j in range(order + 1)]
    if order == 0:
        return vals, [Fraction(0)]
    low = [comb(order - 1, j) * t**j * (1 - t) ** (order - 1 - j) for j in range(order)]
    der = []
    for j in range(order + 1):
        left = low[j - 1] if j >= 1 else Fraction(0)
        right = low[j] if j < order else Fraction(0)
        der.append(Fraction(order) / (b - a) * (left - right))
    return vals, der


# ---------------------------------------------------------------------------
# Distribution primitives (complex-capable where analytic)
# ---------------------------------------------------------------------------


def _log1mexp(r: CArr) -> CArr:
    """log(1 - exp(r)) for Re r < 0 (Maechler 2012 split at -log 2)."""
    r = np.asarray(r)
    out = np.empty_like(r, dtype=np.result_type(r, np.float64))
    small = np.real(r) > -np.log(2.0)
    out[small] = np.log(-np.expm1(r[small]))
    out[~small] = np.log1p(-np.exp(r[~small]))
    return out


def _in_kink_band(h: CArr) -> NDArray[np.bool_]:
    hr = np.real(h)
    return (hr >= -KINK_BAND) & (hr <= 0)


def _feasible_side(value: CArr, extension: CArr) -> CArr:
    """The real part of ``value`` with the complex-step part of ``extension``.

    Real input returns ``value``. Under a complex step the imaginary part, and
    so the derivative, is the smooth extension's.
    """
    return cast(CArr, np.real(value) + (extension - np.real(extension)))


def logpdf(h: CArr, link: str) -> CArr:
    if link == "normal":
        return cast(CArr, -0.5 * h * h - 0.5 * np.log(2 * np.pi))
    if link == "logistic":
        return _logistic_logcdf(h) + _logistic_logcdf(-h)
    if link == "min_extreme_value":
        return h - np.exp(h)
    if link == "max_extreme_value":
        return -h - np.exp(-h)
    if link == "exponential":
        return -h  # full-line extension (library convention for exact rows)
    if link == "laplace":
        return cast(CArr, -np.abs(h) - np.log(2.0))
    if link == "cauchy":
        return cast(CArr, -np.log(np.pi) - np.log1p(h * h))
    raise ValueError(link)


def _logistic_logcdf(h: CArr) -> CArr:
    # log F(h) = -log1p(exp(-h)); stable on both sides.
    re = np.real(h)
    return np.where(re >= 0, -np.log1p(np.exp(-h)), h - np.log1p(np.exp(h)))


def logcdf(h: CArr, link: str) -> CArr:
    if link == "normal":
        return cast(CArr, special.log_ndtr(h))
    if link == "logistic":
        return _logistic_logcdf(h)
    if link == "min_extreme_value":
        return _log1mexp(-np.exp(h))
    if link == "max_extreme_value":
        return -np.exp(-h)
    if link == "exponential":
        hr = np.real(h)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(hr > 0, _log1mexp(-np.where(hr > 0, h, 1.0)), -np.inf)
    if link == "laplace":
        return np.where(
            np.real(h) <= 0, h - np.log(2.0), np.log1p(-0.5 * np.exp(-np.abs(h)))
        )
    if link == "cauchy":
        return np.log(0.5 + np.arctan(h) / np.pi)
    raise ValueError(link)


def logsf(h: CArr, link: str) -> CArr:
    if link == "normal":
        return cast(CArr, special.log_ndtr(-h))
    if link == "logistic":
        return _logistic_logcdf(-h)
    if link == "min_extreme_value":
        return -np.exp(h)
    if link == "max_extreme_value":
        return _log1mexp(-np.exp(-h))
    if link == "exponential":
        value = np.where(np.real(h) > 0, -h, 0.0 * h)  # pexp: S = 1 below 0
        # log S = -h is the smooth extension to h <= 0.
        return np.where(_in_kink_band(h), _feasible_side(value, -h), value)
    if link == "laplace":
        return np.where(
            np.real(h) >= 0, -h - np.log(2.0), np.log1p(-0.5 * np.exp(-np.abs(h)))
        )
    if link == "cauchy":
        return np.log(0.5 - np.arctan(h) / np.pi)
    raise ValueError(link)


def log_interval(lo: CArr, hi: CArr, link: str) -> CArr:
    """log P(lo < Z <= hi), lo <= hi, choosing the cancellation-free tail."""
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    upper = np.real(lo) >= 0  # whole interval in the upper half-line
    with np.errstate(divide="ignore", invalid="ignore"):
        s_lo, s_hi = logsf(lo, link), logsf(hi, link)
        c_lo, c_hi = logcdf(lo, link), logcdf(hi, link)
        up = s_lo + _log1mexp(s_hi - s_lo)
        dn = c_hi + _log1mexp(c_lo - c_hi)
        # straddling zero: P = 1 - F(lo) - S(hi), both small terms exact
        mid = np.log1p(-np.exp(c_lo) - np.exp(s_hi))
    straddle = (np.real(lo) < 0) & (np.real(hi) > 0)
    out = np.where(upper, up, np.where(straddle, mid, dn))
    if link == "exponential":
        with np.errstate(divide="ignore", invalid="ignore"):
            # log(e^{-lo} - e^{-hi}), the smooth extension to lo <= 0.
            extension = -lo + _log1mexp(lo - hi)
            kink = _feasible_side(c_hi, extension)
        out = np.where(np.real(lo) <= 0, c_hi, out)  # pexp: F(lo) = 0
        out = np.where(_in_kink_band(lo), kink, out)
        out = np.where(np.real(hi) <= 0, -np.inf, out)
    return out


# ---------------------------------------------------------------------------
# Independent row likelihood
# ---------------------------------------------------------------------------


@dataclass
class Design:
    """A shift-basis problem encoded without library types."""

    link: str
    order: int
    support: tuple[float, float]
    exact: Arr  # NaN for censored
    lower: Arr
    upper: Arr
    X: Arr | None = None
    Xs: Arr | None = None
    offset: Arr | None = None
    weights: Arr | None = None
    tl: Arr | None = None  # truncation lower (or -inf)
    tu: Arr | None = None  # truncation upper (or +inf)

    @property
    def n(self) -> int:
        return len(self.exact)

    @property
    def p(self) -> int:
        return self.order + 1

    @property
    def n_theta(self) -> int:
        qd = 0 if self.X is None else self.X.shape[1]
        qs = 0 if self.Xs is None else self.Xs.shape[1]
        return self.p + qd + qs

    @property
    def W(self) -> float:
        return float(self.n if self.weights is None else np.sum(self.weights))


def _parts(d: Design, theta: CArr) -> tuple[CArr, CArr, CArr]:
    p = d.p
    qd = 0 if d.X is None else d.X.shape[1]
    tb = theta[:p]
    beta = theta[p : p + qd]
    gam = theta[p + qd :]
    n = d.n
    fac = np.exp(0.5 * (d.Xs @ gam)) if d.Xs is not None else np.ones(n) + 0 * tb[0]
    shift = (d.X @ beta) if d.X is not None else np.zeros(n) + 0 * tb[0]
    if d.offset is not None:
        shift = shift + d.offset
    return tb, fac, shift


def _h_at(d: Design, y: Arr, rows: NDArray[np.bool_], theta: CArr) -> CArr:
    tb, fac, shift = _parts(d, theta)
    yy = np.where(np.isfinite(y), y, d.support[0])
    B, _ = bernstein(np.clip(yy, *d.support), d.order, d.support)
    return ((B @ tb) * fac + shift)[rows]


def row_loglik(d: Design, theta: CArr) -> CArr:
    """Per-row log-likelihood contributions l_i (unweighted, unclipped)."""
    theta = np.asarray(theta)
    tb, fac, shift = _parts(d, theta)
    n = d.n
    ll = np.zeros(n, dtype=np.result_type(theta, np.float64))
    ex = np.isfinite(d.exact)
    if ex.any():
        B, D = bernstein(d.exact[ex], d.order, d.support)
        h = (B @ tb) * fac[ex] + shift[ex]
        hp = (D @ tb) * fac[ex]
        ll[ex] = logpdf(h, d.link) + np.log(hp)
    ce = ~ex
    lo_f = np.isfinite(d.lower) & ce
    hi_f = np.isfinite(d.upper) & ce
    both = lo_f & hi_f
    rgt = lo_f & ~hi_f
    lft = ~lo_f & hi_f
    if both.any():
        ll[both] = log_interval(
            _h_at(d, d.lower, both, theta), _h_at(d, d.upper, both, theta), d.link
        )
    if rgt.any():
        ll[rgt] = logsf(_h_at(d, d.lower, rgt, theta), d.link)
    if lft.any():
        ll[lft] = logcdf(_h_at(d, d.upper, lft, theta), d.link)
    if d.tl is not None or d.tu is not None:
        tl = d.tl if d.tl is not None else np.full(n, -np.inf)
        tu = d.tu if d.tu is not None else np.full(n, np.inf)
        fl, fu = np.isfinite(tl), np.isfinite(tu)
        corr = np.zeros(n, dtype=ll.dtype)
        b2 = fl & fu
        if b2.any():
            corr[b2] = log_interval(
                _h_at(d, tl, b2, theta), _h_at(d, tu, b2, theta), d.link
            )
        if (fl & ~fu).any():
            m = fl & ~fu
            corr[m] = logsf(_h_at(d, tl, m, theta), d.link)
        if (~fl & fu).any():
            m = ~fl & fu
            corr[m] = logcdf(_h_at(d, tu, m, theta), d.link)
        ll = ll - corr
    return ll


def mean_nll(d: Design, theta: CArr) -> Scalar:
    """F = -sum w_i l_i / W; zero-weight rows are excluded, never 0*inf."""
    ll = row_loglik(d, theta)
    if d.weights is None:
        return cast(Scalar, -np.sum(ll) / d.W)
    keep = d.weights != 0
    return cast(Scalar, -np.sum(d.weights[keep] * ll[keep]) / d.W)


def grad_complex_step(fun: Objective, theta: Arr, step: float = 1e-30) -> Arr:
    g = np.empty_like(theta)
    for j in range(len(theta)):
        t = theta.astype(np.complex128)
        t[j] += 1j * step
        g[j] = np.imag(fun(t)) / step
    return g


def grad_richardson(fun: Objective, theta: Arr, h: float = 1e-3) -> Arr:
    def cd(s: float) -> Arr:
        out = np.empty_like(theta)
        for j in range(len(theta)):
            e = np.zeros_like(theta)
            e[j] = s
            out[j] = (np.real(fun(theta + e)) - np.real(fun(theta - e))) / (2 * s)
        return out

    return (4.0 * cd(h / 2) - cd(h)) / 3.0


def hess_cs_richardson(fun: Objective, theta: Arr, h: float = 1e-3) -> Arr:
    """Hessian by Richardson central differences of the complex-step gradient."""
    m = len(theta)

    def col(s: float) -> Arr:
        H = np.empty((m, m))
        for j in range(m):
            e = np.zeros(m)
            e[j] = s
            H[:, j] = (
                grad_complex_step(fun, theta + e) - grad_complex_step(fun, theta - e)
            ) / (2 * s)
        return H

    H = (4.0 * col(h / 2) - col(h)) / 3.0
    return 0.5 * (H + H.T)


def hess_richardson_of_grad(
    gfun: Callable[[Arr], Arr], theta: Arr, h: float = 1e-3
) -> Arr:
    m = len(theta)

    def col(s: float) -> Arr:
        H = np.empty((m, m))
        for j in range(m):
            e = np.zeros(m)
            e[j] = s
            H[:, j] = (gfun(theta + e) - gfun(theta - e)) / (2 * s)
        return H

    H = (4.0 * col(h / 2) - col(h)) / 3.0
    return 0.5 * (H + H.T)


# The corpus extension calibrates this fallback for almost-collapsed cutpoints.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(5)


def interval_reference(a: Arr, b: Arr, link: str) -> Arr:
    """Tail difference, or log-space quadrature for widths near machine epsilon.

    As in the corpus audit, the quadrature selector requires
    width * (1 + abs(d logpdf / dh)) < 1e-2. Laplace must stay on one smooth
    branch; its kink is outside the derivative oracle's calibrated domain.
    """
    mid, half = 0.5 * (a + b), 0.5 * (b - a)
    with np.errstate(all="ignore"):
        tail = np.real(log_interval(a, b, link))
        step = 1e-30
        psi = np.abs(np.imag(logpdf(mid + 1j * step, link)) / step)
        nodes = mid[:, None] + half[:, None] * _GL_X[None, :]
        lp = np.real(logpdf(nodes, link)) + np.log(_GL_W)[None, :]
        m = np.max(lp, axis=1)
        gl = m + np.log(np.sum(np.exp(lp - m[:, None]), axis=1)) + np.log(half)
    use_gl = (b - a) * (1.0 + psi) < 1e-2
    if link == "exponential":
        # The full-line exact-row extension is not a density below support.
        use_gl &= a >= 0
    if link == "laplace":
        use_gl &= ~((a < 0) & (b > 0))
    out = np.where(use_gl, gl, tail)
    if link in ("min_extreme_value", "max_extreme_value"):
        # Tail subtraction in float64 ceases to be an absolute 1e-9 oracle
        # once the log-survivals themselves are enormous (audit trajectories).
        # Compute the textbook exponential difference at 80 decimal digits,
        # independently of the production expm1 factorisation.
        extreme = (
            np.isfinite(a)
            & np.isfinite(b)
            & (b > a)
            & ((np.abs(out) > 1e6) | (a < -30) | (b > 30))
        )
        for i in np.flatnonzero(extreme):
            out[i] = decimal_ev_interval(float(a[i]), float(b[i]), link)
    return out


def decimal_ev_interval(a: float, b: float, link: str) -> float:
    """High-precision extreme-value log interval for oracle calibration."""
    if link == "max_extreme_value":
        a, b = -b, -a
    if b < -40:
        # F(h) ~ exp(h); the correction is below float64 precision here.
        return float(b + np.log(-np.expm1(a - b)))
    if a > np.log(np.finfo(float).max):
        return -np.inf  # The log-probability itself exceeds float64's range.
    with localcontext() as ctx:
        ctx.prec = 80
        ea = Decimal.from_float(a).exp() if a > -10000 else Decimal(0)
        if b > 50:
            # At any representable positive width here, exp(b)-exp(a) > 200.
            return float(-ea)
        eb = Decimal.from_float(b).exp()
        delta = eb - ea
        # exp(-200) is below the precision needed for a float64 log result.
        correction = Decimal(0) if delta > 200 else (1 - (-delta).exp()).ln()
        return float(-ea + correction)


@dataclass
class InteractionDesign:
    """Exact interaction rows, in plain arrays with row-major Theta then gamma.

    Port of InterDesign's oracle only; no library objects or fit machinery.
    For Laplace complex steps, freeze branch = sign(h(theta0)) away from zero.
    """

    link: str
    a: Arr
    ad: Arr
    bx: Arr
    Xs: Arr | None = None
    offset: Arr | None = None
    weights: Arr | None = None
    branch: Arr | None = None

    @property
    def pq(self) -> int:
        return cast(int, self.a.shape[1] * self.bx.shape[1])

    @property
    def W(self) -> float:
        return float(len(self.a) if self.weights is None else np.sum(self.weights))

    def rows(self, theta: CArr) -> CArr:
        Th = theta[: self.pq].reshape(self.a.shape[1], self.bx.shape[1])
        g = np.einsum("ij,jk,ik->i", self.a, Th, self.bx)
        gp = np.einsum("ij,jk,ik->i", self.ad, Th, self.bx)
        if self.Xs is not None:
            f = np.exp(0.5 * (self.Xs @ theta[self.pq :]))
            g, gp = g * f, gp * f
        h = g if self.offset is None else g + self.offset
        if self.link == "laplace" and self.branch is not None:
            return cast(CArr, -self.branch * h - np.log(2.0) + np.log(gp))
        return cast(CArr, logpdf(h, self.link) + np.log(gp))

    def F(self, theta: CArr) -> Scalar:
        ll = self.rows(theta)
        if self.weights is None:
            return cast(Scalar, -np.sum(ll) / self.W)
        keep = self.weights != 0
        return cast(Scalar, -np.sum(self.weights[keep] * ll[keep]) / self.W)


@dataclass
class OrdinalDesign:
    """Ordinal rows from level codes 1..K, independent of censoring encodings.

    Exponential cutpoints are outside the calibrated domain: ``Polr`` has no
    exponential link, and no support row justifies the kink rule there.
    """

    link: str
    K: int
    level: NDArray[np.int64]
    X: Arr | None = None
    offset: Arr | None = None
    weights: Arr | None = None

    @property
    def W(self) -> float:
        return float(len(self.level) if self.weights is None else np.sum(self.weights))

    def ends(self, theta: CArr) -> tuple[CArr, CArr]:
        m = self.K - 1
        eta = np.zeros(len(self.level), dtype=theta.dtype)
        if self.X is not None:
            eta = eta + self.X @ theta[m:]
        if self.offset is not None:
            eta = eta + self.offset
        cutp = np.concatenate([[-np.inf], theta[:m], [np.inf]])
        return cutp[self.level - 1] + eta, cutp[self.level] + eta

    def rows(self, theta: CArr) -> CArr:
        lo, hi = self.ends(theta)
        flo, fhi = np.isfinite(np.real(lo)), np.isfinite(np.real(hi))
        ll = np.zeros(len(self.level), dtype=np.result_type(theta, np.float64))
        both = flo & fhi
        ll[both] = log_interval(lo[both], hi[both], self.link)
        left, right = fhi & ~flo, flo & ~fhi
        ll[left] = logcdf(hi[left], self.link)
        ll[right] = logsf(lo[right], self.link)
        return ll

    def F(self, theta: CArr) -> Scalar:
        ll = self.rows(theta)
        if self.weights is None:
            return cast(Scalar, -np.sum(ll) / self.W)
        keep = self.weights != 0
        return cast(Scalar, -np.sum(self.weights[keep] * ll[keep]) / self.W)
