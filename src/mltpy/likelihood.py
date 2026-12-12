"""Log-likelihood functions for conditional transformation models.

All censoring types (exact, left, right, interval) are supported.
Optional linear regression shift via covariate matrix X.
Optional per-observation weights and fixed offset are supported.

Mathematical convention
-----------------------
Given a Bernstein basis B_k and coefficient vector theta_b (length p = order+1)::

    h(y)  = B_k(y) @ theta_b  [+ X @ beta  if covariates are present]
              [+ offset         if offset is provided]
    h'(y) = B_k'(y) @ theta_b  (first derivative; beta and offset do not appear)

The target distribution Z follows one of:

* ``"normal"``             — N(0, 1)
* ``"logistic"``           — Logistic(0, 1)
* ``"min_extreme_value"``  — standard minimum extreme value (reversed Gumbel),
                             the link that gives the Cox proportional hazards
                             model, since ``log[-log S(t)] = h(t)``.
* ``"max_extreme_value"``  — standard (right) Gumbel, the link that realises
                             the Lehmann / reverse-time proportional-hazards
                             model: ``-log F(t) = h(t) + x'β``.
* ``"exponential"``        — standard exponential with rate 1.  Support is
                             ``[0, ∞)``, enforced during optimisation by
                             requiring ``h(y|x) >= 0``.  Without covariates
                             this reduces to ``theta_b[0] >= 0``; with
                             covariates a per-row inequality
                             ``theta_b[0] + X_i · β >= 0`` is added for each
                             training observation (see
                             :func:`mltpy.constraints.build_constraints`).
                             This is the lower-support-end rule
                             ``h(a|x_i) >= 0`` of ADR 0005.  Where
                             ``h(a|x) > 0`` the model has a support atom at
                             the lower end ``y = a`` with mass
                             ``F(a|x) = 1 − e^{−h(a|x)}``.  An exact
                             observation with ``y_i = a`` is still scored
                             with the density, not the atom mass (a
                             probability-zero event under a continuous
                             design).
* ``"laplace"``            — standard Laplace (double exponential); the link
                             realises a median regression model.
* ``"cauchy"``             — standard Cauchy.  Not log-concave, so the
                             Hessian of the negative log-likelihood may not
                             be positive semi-definite.

Weighted log-likelihood
-----------------------
With per-observation weights ``w_i ≥ 0`` and offset ``o_i ∈ ℝ``:

    h_i   = B_i · θ_b + x_i · β + o_i     (offset enters as a constant)
    ℓ(θ)  = Σ_i w_i ℓ_i(θ)
    ∇ℓ    = Σ_i w_i s_i
    ∇²ℓ   = Σ_i w_i H_i

The score matrix (estfun) convention follows R ``sandwich``: row i = ``w_i · s_i``,
so column sums equal the full gradient.  ``weights=None`` ≡ unit weights;
``offset=None`` ≡ zero offset.

Log-likelihood formulae
-----------------------
NONE (exact):
    ℓ = Σ_i [log f(h_i) + log h'_i]

RIGHT (exact + right-censored):
    ℓ = Σ_{exact}    [log f(h_i) + log h'_i]
      + Σ_{censored}  log F̄(h_i)

LEFT (exact + left-censored):
    ℓ = Σ_{exact}    [log f(h_i) + log h'_i]
      + Σ_{censored}  log F(h_i)

INTERVAL (interval-censored [l_i, u_i]):
    ℓ = Σ_i log(F(h(u_i)) − F(h(l_i)))  [+ exact terms if present]

Numerical stability
-------------------
- Evaluate h without clipping; nonfinite likelihoods raise explicitly.
- log CDF for normal is computed via scipy.special.log_ndtr, not log(cdf(...)).
- log(1 − F) is computed via dist.logsf, not log(1 − cdf(...)).
- log(F(b) − F(a)) uses a logsumexp trick with a Taylor fallback for
  very narrow intervals (see _log_diff_ndtr).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.special import (
    erfcx,
    expit,
    expm1,
    log1p,
    log_expit,
    log_ndtr,
    ndtr,
    ndtri_exp,
)
from scipy.stats import cauchy as _cauchy
from scipy.stats import expon as _expon
from scipy.stats import gumbel_l as _mev
from scipy.stats import gumbel_r as _maxev
from scipy.stats import laplace as _laplace
from scipy.stats import logistic as _logistic
from scipy.stats import norm

from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.variables import CensoredData, CensoringType

BaseDistribution = Literal[
    "normal",
    "logistic",
    "min_extreme_value",
    "max_extreme_value",
    "exponential",
    "laplace",
    "cauchy",
]
_VALID_BASE_DISTRIBUTIONS = (
    "normal",
    "logistic",
    "min_extreme_value",
    "max_extreme_value",
    "exponential",
    "laplace",
    "cauchy",
)

# Logarithmic constants used by the closed-form DistOps fast paths.
_LOG2: float = float(np.log(2.0))
_LOG_PI: float = float(np.log(np.pi))
_HALF_LOG_2PI: float = float(0.5 * np.log(2.0 * np.pi))


def _cauchy_logsf(h: NDArray[np.float64]) -> NDArray[np.float64]:
    """Use the reciprocal-angle identity on the small-probability side."""
    h = np.asarray(h, dtype=np.float64)
    out = np.empty_like(h)
    upper = h >= 0
    out[upper] = np.log(np.arctan2(1.0, h[upper])) - _LOG_PI
    out[~upper] = np.log1p(-np.arctan2(1.0, -h[~upper]) / np.pi)
    return out


def _log1mexp_negexp(log_x: NDArray[np.float64]) -> NDArray[np.float64]:
    """log(1-exp(-exp(log_x))), preserving log probabilities below exp's range."""
    log_x = np.asarray(log_x, dtype=np.float64)
    out = np.empty_like(log_x)
    small = log_x < -36.0  # The omitted correction is below float64 precision.
    out[small] = log_x[small]
    with np.errstate(over="ignore"):
        out[~small] = _log1mexp(-np.exp(log_x[~small]))
    return out


@dataclass(frozen=True)
class DistOps:
    """Typed wrapper around a scipy.stats distribution used by the likelihood.

    Dispatch in the hot paths (analytical score, second derivative, log-CDF
    fast path) goes through :attr:`kind` — a plain string comparison against
    the :data:`BaseDistribution` Literal — rather than ``dist is norm`` style
    identity checks.  Identity-based dispatch is fragile: anything that
    reimports scipy, pickles the distribution, or wraps it for instrumentation
    can silently break the identity while leaving attribute access intact,
    which would previously fall through to the logistic branch in
    :func:`_neg_score` and :func:`_d2_logpdf` and produce wrong gradients.

    The five methods :meth:`logpdf`, :meth:`logcdf`, :meth:`logsf`,
    :meth:`cdf`, and :meth:`pdf` are defined as closed forms built on
    :mod:`scipy.special` ufuncs (``log_ndtr``, ``ndtr``, ``expit``,
    ``log_expit``, ``expm1``, ``log1p``), dispatching on :attr:`kind`.  This
    avoids the ~20× ``rv_continuous`` wrapper tax of the corresponding
    ``scipy.stats`` methods in the optimiser's hot loop (issue #94).  Inputs
    are evaluated without transformation clipping; results match scipy to
    ``rtol≈1e-10`` (the one intentional divergence is exponential
    :meth:`logpdf`, which returns ``-h`` on the whole line rather than scipy's
    ``-inf`` for ``h < 0`` — see :func:`_ll_none`).

    :meth:`ppf_log_p`, the quantile of a log probability (R's
    ``q(p, log.p = TRUE)``), is a closed form too; scipy has no such method.

    Every *other* method (``ppf``, ``sf``, ``isf``, ...) is exposed unchanged
    through the ``__getattr__`` forwarder to the underlying scipy distribution.
    Because methods defined on the class take priority over ``__getattr__``,
    only those five names are intercepted; existing call sites that read e.g.
    ``dist.logpdf(h)`` get the fast path for free.
    """

    kind: BaseDistribution
    scipy: Any
    # Laplace only: exact rows drop the ``|h|`` of ``log f``, so the
    # likelihood is the smooth part ``F_smooth`` of ADR 0017, Decision 5,
    # over every positive-weight exact row (the kink-aware active-set polish,
    # ADR 0008, amendment of 2026-12-08). Read only by the exact-row value,
    # gradient and Hessian kernels (``_exact_logpdf``, ``_exact_neg_score``);
    # censored, interval and truncation terms keep the full Laplace forms.
    smooth_part: bool = False

    def __getattr__(self, name: str) -> Any:
        # Dataclass attributes (``kind``, ``scipy``) are resolved normally;
        # this method only runs for missing names, so recursion is impossible.
        return getattr(self.scipy, name)

    # -- closed-form fast paths (issue #94) --------------------------------
    # The naive ``log1p(-exp(-exp(±h)))`` form for gumbel_l logcdf / gumbel_r
    # logsf loses ~6 digits at h=-30 and returns -inf at h=-40; the
    # ``log(-expm1(...))`` form below is load-bearing — do not "simplify" it.

    def logpdf(self, h: NDArray[np.float64]) -> NDArray[np.float64]:
        """Closed-form log density, dispatched on :attr:`kind`."""
        kind = self.kind
        if kind == "normal":
            return -0.5 * h * h - _HALF_LOG_2PI
        if kind == "logistic":
            return cast(NDArray[np.float64], log_expit(h) + log_expit(-h))
        if kind == "min_extreme_value":
            return h - np.exp(h)
        if kind == "max_extreme_value":
            return -h - np.exp(-h)
        if kind == "exponential":
            # Full-domain extension log f = -h (scipy returns -inf for h<0).
            return -h
        if kind == "laplace":
            return -np.abs(h) - _LOG2
        if kind == "cauchy":
            return -_LOG_PI - 2 * np.log(np.hypot(1.0, h))
        raise AssertionError(f"unhandled dist.kind={kind!r}")

    def logcdf(self, h: NDArray[np.float64]) -> NDArray[np.float64]:
        """Closed-form log CDF, dispatched on :attr:`kind`."""
        kind = self.kind
        if kind == "normal":
            return cast(NDArray[np.float64], log_ndtr(h))
        if kind == "logistic":
            return cast(NDArray[np.float64], log_expit(h))
        if kind == "min_extreme_value":
            return _log1mexp_negexp(h)
        if kind == "max_extreme_value":
            return cast(NDArray[np.float64], -np.exp(-h))
        if kind == "exponential":
            # h = 0 gives the exact log F(0) = −inf (an interval (0, t] once
            # the support row θ_b[0] ≥ 0 is active); h < 0 lies outside the
            # support and gives NaN.  On a left-censored or (−∞, t] row the
            # NaN reaches ℓ and is raised as InfeasibleParameterError; on a
            # both-finite interval row _log_diff_ndtr applies R's pexp value
            # instead (#164).  predict() flags h(a|x) < 0 with its own
            # warning.  numpy's notices for both are noise (#163).
            with np.errstate(divide="ignore", invalid="ignore"):
                return cast(NDArray[np.float64], np.log(-expm1(-h)))
        if kind == "laplace":
            with np.errstate(divide="ignore", invalid="ignore"):
                return cast(
                    NDArray[np.float64],
                    np.where(h <= 0.0, h - _LOG2, log1p(-0.5 * np.exp(-np.abs(h)))),
                )
        if kind == "cauchy":
            return _cauchy_logsf(-h)
        raise AssertionError(f"unhandled dist.kind={kind!r}")

    def logsf(self, h: NDArray[np.float64]) -> NDArray[np.float64]:
        """Closed-form log survival function, dispatched on :attr:`kind`."""
        kind = self.kind
        if kind == "normal":
            return cast(NDArray[np.float64], log_ndtr(-h))
        if kind == "logistic":
            return cast(NDArray[np.float64], log_expit(-h))
        if kind == "min_extreme_value":
            return cast(NDArray[np.float64], -np.exp(h))
        if kind == "max_extreme_value":
            return _log1mexp_negexp(-h)
        if kind == "exponential":
            return -h
        if kind == "laplace":
            with np.errstate(divide="ignore", invalid="ignore"):
                return cast(
                    NDArray[np.float64],
                    np.where(h >= 0.0, -h - _LOG2, log1p(-0.5 * np.exp(-np.abs(h)))),
                )
        if kind == "cauchy":
            return _cauchy_logsf(h)
        raise AssertionError(f"unhandled dist.kind={kind!r}")

    def cdf(self, h: NDArray[np.float64]) -> NDArray[np.float64]:
        """Closed-form CDF, dispatched on :attr:`kind`."""
        kind = self.kind
        if kind == "normal":
            return cast(NDArray[np.float64], ndtr(h))
        if kind == "logistic":
            return cast(NDArray[np.float64], expit(h))
        if kind == "min_extreme_value":
            return cast(NDArray[np.float64], -expm1(-np.exp(h)))
        if kind == "max_extreme_value":
            return cast(NDArray[np.float64], np.exp(-np.exp(-h)))
        if kind == "exponential":
            return cast(NDArray[np.float64], -expm1(-h))
        if kind == "laplace":
            return cast(NDArray[np.float64], np.exp(self.logcdf(h)))
        if kind == "cauchy":
            return np.exp(self.logcdf(h))
        raise AssertionError(f"unhandled dist.kind={kind!r}")

    def pdf(self, h: NDArray[np.float64]) -> NDArray[np.float64]:
        """Closed-form density, ``exp(logpdf(h))`` for every :attr:`kind`."""
        return cast(NDArray[np.float64], np.exp(self.logpdf(h)))

    def ppf_log_p(self, log_p: NDArray[np.float64]) -> NDArray[np.float64]:
        """Quantile ``F⁻¹(exp(log_p))`` from a log probability ``log_p ≤ 0``.

        R's ``q(p, log.p = TRUE)``, used by the data-driven start
        (``mlt:::.mlt_start``). ``log_p = 0`` gives ``+inf`` and
        ``log_p = −inf`` the lower support end (``−inf``, or ``0`` for the
        exponential); ``log_p > 0`` and NaN give NaN.

        Notes
        -----
        With ``L(x) = log(1 − eˣ)`` evaluated by :func:`_log1mexp`:

        * normal: ``ndtri_exp(log_p)``;
        * logistic: ``log_p − L(log_p)``;
        * minimum extreme value: ``log(−L(log_p))``, which is ``log_p`` to
          float64 precision below ``−36``;
        * maximum extreme value: ``−log(−log_p)``;
        * exponential: ``−L(log_p)``;
        * Laplace: ``log 2 + log_p`` for ``p < ½``, else
          ``−(log 2 + L(log_p))``;
        * Cauchy: ``−1/tan(πp)`` for ``p ≤ ½``, else ``1/tan(π(1 − p))``
          with ``1 − p = −expm1(log_p)``.
        """
        lp = np.asarray(log_p, dtype=np.float64)
        bad = ~(lp <= 0.0)
        lp = np.where(bad, -1.0, lp)
        kind = self.kind
        with np.errstate(divide="ignore", invalid="ignore"):
            if kind == "normal":
                q = ndtri_exp(lp)
            elif kind == "logistic":
                q = lp - _log1mexp(lp)
            elif kind == "min_extreme_value":
                q = np.where(lp < -36.0, lp, np.log(-_log1mexp(lp)))
            elif kind == "max_extreme_value":
                q = -np.log(-lp)
            elif kind == "exponential":
                q = -_log1mexp(lp)
            elif kind == "laplace":
                q = np.where(lp < -_LOG2, _LOG2 + lp, -(_LOG2 + _log1mexp(lp)))
            elif kind == "cauchy":
                p = np.exp(lp)
                # |expm1| = 1 − p, without the signed zero −expm1(0) = −0.0.
                q = np.where(
                    p <= 0.5,
                    -1.0 / np.tan(np.pi * p),
                    1.0 / np.tan(np.pi * np.abs(expm1(lp))),
                )
            else:
                raise AssertionError(f"unhandled dist.kind={kind!r}")
        return cast(NDArray[np.float64], np.where(bad, np.nan, q))


_NORM_OPS = DistOps("normal", norm)
_LOGIS_OPS = DistOps("logistic", _logistic)
_MEV_OPS = DistOps("min_extreme_value", _mev)
_MAXEV_OPS = DistOps("max_extreme_value", _maxev)
_EXPON_OPS = DistOps("exponential", _expon)
_LAPLACE_OPS = DistOps("laplace", _laplace)
# The Laplace smooth part on exact rows (see :attr:`DistOps.smooth_part`).
_LAPLACE_SMOOTH_OPS = DistOps("laplace", _laplace, smooth_part=True)
_CAUCHY_OPS = DistOps("cauchy", _cauchy)


def _get_dist(base_distribution: str) -> DistOps:
    """Return the :class:`DistOps` wrapper for *base_distribution*.

    The supported choices are:

    * ``"normal"``             — :data:`scipy.stats.norm`
    * ``"logistic"``           — :data:`scipy.stats.logistic`
    * ``"min_extreme_value"``  — :data:`scipy.stats.gumbel_l`, the standard
      minimum extreme value (reversed Gumbel) distribution.  This is the
      inverse link that realises the Cox proportional hazards model:
      if ``h(T) ~ MinExtrVal`` then ``log[-log S(t)] = h(t) + x'beta``.
    * ``"max_extreme_value"``  — :data:`scipy.stats.gumbel_r`, the standard
      (right) Gumbel distribution.  The link that realises the Lehmann /
      reverse-time proportional-hazards model:
      if ``h(T) ~ MaxExtrVal`` then ``-log F(t) = h(t) + x'beta``.
    * ``"exponential"``        — :data:`scipy.stats.expon`, the standard
      exponential (rate 1).  Support is ``[0, ∞)``; the optimiser enforces
      ``h(y|x) >= 0`` via :func:`mltpy.constraints.build_constraints`.  With
      no covariates this collapses to ``theta_b[0] >= 0``; with covariates,
      one inequality ``theta_b[0] + X_i · β >= 0`` is added per training row
      (the lower-support-end rule of ADR 0005).  ``h(a|x) > 0`` gives a
      support atom ``F(a|x) = 1 − e^{−h(a|x)}`` at the lower end ``y = a``;
      an exact ``y_i = a`` is scored with the density, not the atom mass.
    * ``"laplace"``            — :data:`scipy.stats.laplace`, the standard
      Laplace (double exponential) distribution.  Score function is
      ``sign(h)``; the link realises a median regression model.
    * ``"cauchy"``             — :data:`scipy.stats.cauchy`, the standard
      Cauchy distribution.  Score function is ``2h/(1+h²)``.  Note that
      Cauchy is **not** log-concave, so the Hessian of the negative
      log-likelihood may not be positive semi-definite.

    The returned :class:`DistOps` forwards attribute access to the underlying
    scipy distribution, so ``_get_dist("normal").logpdf(h)`` is equivalent to
    ``scipy.stats.norm.logpdf(h)``.

    Raises
    ------
    ValueError
        For any value not in ``_VALID_BASE_DISTRIBUTIONS``, so misconfiguration
        is never silently swallowed.
    """
    if base_distribution == "normal":
        return _NORM_OPS
    if base_distribution == "logistic":
        return _LOGIS_OPS
    if base_distribution == "min_extreme_value":
        return _MEV_OPS
    if base_distribution == "max_extreme_value":
        return _MAXEV_OPS
    if base_distribution == "exponential":
        return _EXPON_OPS
    if base_distribution == "laplace":
        return _LAPLACE_OPS
    if base_distribution == "cauchy":
        return _CAUCHY_OPS
    raise ValueError(
        f"base_distribution={base_distribution!r} is not supported. "
        f"Choose one of {_VALID_BASE_DISTRIBUTIONS}."
    )


class InfeasibleParameterError(ValueError):
    """Raised when the log-likelihood is non-finite at the given ``theta``.

    Subclass of :class:`ValueError` so callers that pre-date this class keep
    working.  The optimiser catches this specific subclass to distinguish
    "this parameter point is infeasible, retreat" from "something is
    genuinely wrong" (e.g. a shape bug or an unsupported ``base_distribution``,
    which should propagate).
    """


_INFEASIBLE_CAUSES = (
    "Possible causes: theta violates monotonicity (h'(y) ≤ 0), observations "
    "outside basis support, zero-probability observations, or numerical overflow."
)


def _check_finite_ll(value: float | np.float64) -> None:
    """Raise :class:`InfeasibleParameterError` if a log-likelihood is non-finite.

    Shared guard for the scalar log-likelihood entry points; ``value`` is
    interpolated into the message so the caller sees the offending ``nan`` /
    ``inf``.
    """
    if not np.isfinite(value):
        raise InfeasibleParameterError(
            f"log_likelihood returned {value}.  {_INFEASIBLE_CAUSES}"
        )


def _check_finite_result(result: NDArray[np.float64], what: str) -> None:
    """Raise :class:`InfeasibleParameterError` if any entry of ``result`` is
    non-finite.

    Shared guard for the matrix-valued entry points (``hessian``,
    ``score_matrix``, ``intercept_score``); ``what`` names the producing
    function for the message (e.g. ``"hessian()"``).
    """
    if not np.all(np.isfinite(result)):
        raise InfeasibleParameterError(
            f"{what} produced non-finite entries.  {_INFEASIBLE_CAUSES}"
        )


# Exponential link (ADR 0005): the support rows h(a|x_i) ≥ 0 hold only to the
# solvers' feasibility tolerance (AugLagOptions.feas_tol = 1e-7; SLSQP and
# trust-constr end within ~1e-9 of an active row, on either side).  Points with
# h ≥ −tol count as on the support: predict() flags only h(a|x) < −tol, and
# _pair_density_weights gives an interval endpoint there the feasible-side
# density f(h) = e^{−h} rather than dexp's 0 below the support (#164).
_EXPON_SUPPORT_TOL = 1e-7

# Maximum exponent that np.exp can handle without overflow.
_LOG_FLOAT_MAX: float = float(np.log(np.finfo(np.float64).max))

# Bound density variation, not tail mass, for the midpoint rule (F1/F8).
_LOG_DIFF_NDTR_NARROW_THRESHOLD = 1e-4


def _narrow_interval(
    a: NDArray[np.float64], b: NDArray[np.float64], dist: DistOps
) -> NDArray[np.bool_]:
    if dist.kind in ("min_extreme_value", "max_extreme_value"):
        # The exact expm1 identity stays accurate at ulp widths, without
        # amplifying midpoint rounding by exp(mid) on extreme trajectories.
        return np.zeros_like(a, dtype=np.bool_)
    width = b - a
    variation = 1.0 + np.maximum(
        np.abs(_neg_score(a, dist)), np.abs(_neg_score(b, dist))
    )
    narrow = (
        np.isfinite(width)
        & (width > 0)
        & (width * variation <= _LOG_DIFF_NDTR_NARROW_THRESHOLD)
    )
    if dist.kind == "laplace":
        narrow &= ~((a < 0) & (b > 0))
    if dist.kind == "exponential":
        narrow &= a >= 0
    return narrow


def _log1mexp(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """log(1-exp(x)), x <= 0, including the exact log-zero limit."""
    out = np.empty_like(x)
    near = (x > -_LOG2) & (x <= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[near] = np.log(-np.expm1(x[near]))
        far = x <= -_LOG2
        out[far] = np.log1p(-np.exp(x[far]))
    out[~(near | far)] = np.nan
    return out


def _log_diff_ndtr(
    a: NDArray[np.float64], b: NDArray[np.float64], dist: DistOps = _NORM_OPS
) -> NDArray[np.float64]:
    """Log probability of (a,b], using survival differences in the upper tail.

    Requires b >= a. Smooth intervals with density variation at most 1e-4
    use log f(mid) + log(b-a). The relative midpoint error starts at
    (psi**2 + psi')*(b-a)**2/24; a small survival probability alone is never
    a reason to approximate a wide interval. Derivatives use the same rule.
    Min/max-EV use exact expm1 identities at every width; a value is -inf only
    for a zero width or below float64's range. Exponential support
    semantics follow ADR 0005; Laplace kink crossings use their exact
    probability. Infinite endpoints give the one-sided limits.
    """
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    out = np.full_like(a, np.nan)
    zero = a == b
    out[zero] = -np.inf
    left = np.isneginf(a) & ~zero
    right = np.isposinf(b) & ~zero & ~left
    out[left] = dist.logcdf(b[left])
    out[right] = dist.logsf(a[right])
    out[left & np.isposinf(b)] = 0.0
    finite = np.isfinite(a) & np.isfinite(b) & ~zero
    aa, bb = a[finite], b[finite]
    width = bb - aa
    narrow = _narrow_interval(aa, bb, dist)
    vals = np.empty_like(aa)
    vals[narrow] = dist.logpdf(aa[narrow] + width[narrow] / 2) + np.log(width[narrow])
    wide = ~narrow
    lo, hi, w = aa[wide], bb[wide], width[wide]
    if dist.kind in ("min_extreme_value", "max_extreme_value"):
        # exp(hi)-exp(lo) must itself avoid cancellation at the width split.
        anchor = lo if dist.kind == "min_extreme_value" else -hi
        log_delta = (hi if dist.kind == "min_extreme_value" else -lo) + _log1mexp(-w)
        with np.errstate(over="ignore"):
            vals[wide] = -np.exp(anchor) + _log1mexp_negexp(log_delta)
        # At |log P| > 1e6, rounding exp(anchor) before adding the log-width
        # correction can lose more than 1e-9. Keep the intermediate precision
        # only for these rare extreme trial points (the output stays float64).
        # With anchor <= 0 the magnitude is log_delta's own: log P = log_delta
        # to float64, and 1-exp(-delta) would round to 0 at 50 digits (#283).
        v = vals[wide]
        extreme = np.isfinite(v) & (np.abs(v) > 1e6) & (anchor > 0)
        for i in np.flatnonzero(extreme & (w > 0)):
            with localcontext() as ctx:
                ctx.prec = 50
                t = Decimal.from_float(float(anchor[i])).exp()
                corr = Decimal(0)
                # delta = t*(exp(width)-1). Above 200 corr is below float64
                # precision, and log_delta > 6 (delta > 403) settles that
                # without exp(width), which leaves decimal's exponent range at
                # widths above about 2.3e6.
                if log_delta[i] <= 6:
                    width_d = Decimal.from_float(float(hi[i])) - Decimal.from_float(
                        float(lo[i])
                    )
                    delta = t * (width_d.exp() - 1)
                    if delta <= 200:
                        corr = (1 - (-delta).exp()).ln()
                v[i] = float(-t + corr)
        vals[wide] = v
    else:
        upper = lo >= 0
        v = np.empty_like(lo)
        v[upper] = dist.logsf(lo[upper]) + _log1mexp(
            dist.logsf(hi[upper]) - dist.logsf(lo[upper])
        )
        v[~upper] = dist.logcdf(hi[~upper]) + _log1mexp(
            dist.logcdf(lo[~upper]) - dist.logcdf(hi[~upper])
        )
        if dist.kind == "laplace":
            cross = (lo < 0) & (hi > 0)
            v[cross] = np.log(-np.expm1(lo[cross]) - np.expm1(-hi[cross])) - _LOG2
        vals[wide] = v
    if dist.kind == "exponential":
        vals = np.where(aa < 0, dist.logcdf(bb), vals)
        vals = np.where(bb <= 0, -np.inf, vals)
    out[finite] = vals
    if dist.kind == "exponential":
        out = np.where(b <= 0, -np.inf, out)
        out = np.where((a < 0) & np.isposinf(b), 0.0, out)
    out[b < a] = np.nan
    return out


def _pair_density_weights(
    h_lo: NDArray[np.float64],
    h_hi: NDArray[np.float64],
    log_p: NDArray[np.float64],
    dist: DistOps,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mills-style density weights ``(f(h_hi)/P, f(h_lo)/P)`` shared by the
    both-finite branch of every interval-style block (interval-censored
    likelihood / gradient / Hessian / scores / intercept score, plus the
    truncation correction).

    In a very narrow window ``log_p`` is strongly negative, so
    ``logpdf - log_p`` can exceed ``log(float64.max) ≈ 709`` and a bare
    ``np.exp`` would overflow to ``+inf``.  Mapping ``+inf`` to ``0`` (as a
    plain ``nan_to_num(posinf=0.0)`` would) silently zeroes a genuinely
    large derivative weight, biasing gradient and Hessian *toward* the
    cases where the correction matters most.  We instead clip the log-arg
    at :data:`_LOG_FLOAT_MAX`, preserving the (large but finite) magnitude;
    the only remaining NaN source is ``-inf - -inf`` from a degenerate
    point-mass interval, where zero is the correct contribution.

    Exponential: the weights use R's ``dexp``, which is 0 below the support,
    matching the ``pexp`` value of :func:`_log_diff_ndtr` (ADR 0005, #164
    amendment).  An endpoint with ``h < −tol`` gets weight 0, so a row with
    ``h_l < −tol`` and ``h_u > 0`` has the score of ``log F(h_u)``.  For
    ``h ≥ −tol`` (``tol =`` :data:`_EXPON_SUPPORT_TOL`) the weight keeps
    ``f(h) = e^{−h}``, the derivative from the feasible side
    (``dexp(0) = 1`` at the boundary itself).  ``log P`` has a kink at
    ``h_l = 0``, exactly where an active support row holds a fit, and fits
    meet that row only to the feasibility tolerance.  The band keeps the
    gradient seen by the solvers, and the score / Hessian at a fitted θ,
    on the feasible side.  Inside it the weight is the one-sided derivative
    at ``h_l = 0``, not the derivative of the (flat) value.  The exact-row
    ``logpdf`` keeps ``log f = −h`` on the whole line (#114).
    """
    with np.errstate(invalid="ignore"):
        log_w_hi = dist.logpdf(h_hi) - log_p
        log_w_lo = dist.logpdf(h_lo) - log_p
    w_hi = np.exp(np.minimum(log_w_hi, _LOG_FLOAT_MAX))
    w_lo = np.exp(np.minimum(log_w_lo, _LOG_FLOAT_MAX))
    if dist.kind == "exponential":
        w_hi = np.where(h_hi < -_EXPON_SUPPORT_TOL, 0.0, w_hi)
        w_lo = np.where(h_lo < -_EXPON_SUPPORT_TOL, 0.0, w_lo)
    return (
        np.nan_to_num(w_hi, nan=0.0),
        np.nan_to_num(w_lo, nan=0.0),
    )


def _interval_location(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    log_p: NDArray[np.float64],
    dist: DistOps,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """First/second log-probability partials in midpoint/width coordinates.

    Contract in these coordinates: endpoint Hessians contain O(width**-2)
    terms which cancel in a common-shift direction, losing its curvature.
    """
    narrow = _narrow_interval(a, b, dist)
    generic = ~narrow
    if dist.kind in ("min_extreme_value", "max_extreme_value"):
        generic &= False
    elif dist.kind == "normal":
        generic &= ~((a >= 30) | (b <= -30))
    dm, dw, mm, mw, ww = (np.full_like(a, np.nan) for _ in range(5))
    if generic.any():
        aa, bb, lp = a[generic], b[generic], log_p[generic]
        hi, lo = _pair_density_weights(aa, bb, lp, dist)
        d = hi - lo
        # Retain a common-shift score when density weights nearly coincide.
        log_hi, log_lo = dist.logpdf(bb) - lp, dist.logpdf(aa) - lp
        regular = np.isfinite(log_hi) & np.isfinite(log_lo)
        if dist.kind == "exponential":
            regular &= aa >= -_EXPON_SUPPORT_TOL
        delta = log_hi[regular] - log_lo[regular]
        d[regular] = np.where(
            delta >= 0,
            -hi[regular] * np.expm1(-np.maximum(delta, 0)),
            lo[regular] * np.expm1(np.minimum(delta, 0)),
        )
        w = (hi + lo) / 2
        psi_a, psi_b = -_neg_score(aa, dist), -_neg_score(bb, dist)
        dm[generic], dw[generic] = d, w
        mm[generic] = psi_b * hi - psi_a * lo - d * d
        mw[generic] = (psi_b * hi + psi_a * lo) / 2 - d * w
        ww[generic] = (psi_b * hi - psi_a * lo) / 4 - w * w
    if dist.kind in ("min_extreme_value", "max_extreme_value"):
        use = ~narrow & (b > a)
        width = b[use] - a[use]
        anchor = a[use] if dist.kind == "min_extreme_value" else -b[use]
        t = np.exp(anchor)
        log_z = (b[use] if dist.kind == "min_extreme_value" else -a[use]) + _log1mexp(
            -width
        )
        with np.errstate(over="ignore"):
            z = np.exp(log_z)
        q, k = np.zeros_like(z), np.zeros_like(z)
        regular = (z >= 1e-3) & np.isfinite(z)
        zr = z[regular]
        e, den = np.exp(-zr), -np.expm1(-zr)
        q[regular] = zr * e / den
        k[regular] = (zr * e) * zr / (den * den)
        q_minus_k = q - k
        small = z < 1e-3
        zs = z[small]
        # Bernoulli series for z/(exp(z)-1) and its log-scale derivative;
        # q-k must retain its O(z) term even when q and k both round to 1.
        q[small] = 1 - zs / 2 + zs**2 / 12 - zs**4 / 720
        k[small] = 1 - zs**2 / 12 + zs**4 / 240
        q_minus_k[small] = -zs / 2 + zs**2 / 6 - zs**4 / 180
        c = 1 / (-np.expm1(-width))
        # Differentiate -t + log(1-exp(-z)) in (anchor,width), then
        # anchor=mid-width/2 (reflect the midpoint for max-EV).
        da, daa = -t + q, -t + q_minus_k
        daw = q_minus_k * c
        sign = 1 if dist.kind == "min_extreme_value" else -1
        dm[use] = sign * da
        dw[use] = q * c - da / 2
        mm[use] = daa
        mw[use] = sign * (daw - daa / 2)
        ww[use] = q * c - k * c * c - daw + daa / 4
    if dist.kind == "normal":
        for upper in (True, False):
            use = ~narrow & ((a >= 30) if upper else (b <= -30)) & (b > a)
            if not use.any():
                continue
            aa, bb = (a[use], b[use]) if upper else (-b[use], -a[use])
            nm, nw, nmm, nmw, nww = _normal_interval_location(aa, bb)
            sign = 1 if upper else -1
            dm[use], dw[use] = sign * nm, nw
            mm[use], mw[use], ww[use] = nmm, sign * nmw, nww
    width = b[narrow] - a[narrow]
    mid = a[narrow] + width / 2
    dm[narrow] = -_neg_score(mid, dist)
    dw[narrow] = 1 / width
    mm[narrow] = _d2_logpdf(mid, dist)
    mw[narrow] = 0
    ww[narrow] = -((1 / width) ** 2)
    return dm, dw, mm, mw, ww


def _interval_derivatives(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    B_lo: NDArray[np.float64],
    B_hi: NDArray[np.float64],
    X: NDArray[np.float64] | None,
    dist: DistOps,
    weights: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None = None,
    factor: NDArray[np.float64] | None = None,
    h0_lo: NDArray[np.float64] | None = None,
    h0_hi: NDArray[np.float64] | None = None,
    *,
    log_p: NDArray[np.float64] | None = None,
    want_hessian: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Weighted log-probability scores and optionally its aggregate Hessian.

    Shared by observed intervals and truncation windows. Assemble the width
    design before multiplying by 1/width, so shared shifts cancel exactly.
    """
    if log_p is None:
        log_p = _log_diff_ndtr(a, b, dist)
    dm, dw, mm, mw, ww = _interval_location(a, b, log_p, dist)
    if weights is not None:
        dm, dw, mm, mw, ww = (v * weights for v in (dm, dw, mm, mw, ww))
    Bm, Bw = (B_hi + B_lo) / 2, B_hi - B_lo
    p = B_lo.shape[1]
    q = 0 if X is None else X.shape[1]
    qs = 0 if scaling is None else scaling.shape[1]
    jm = np.zeros((len(a), p + q + qs), dtype=np.float64)
    jw = np.zeros_like(jm)
    f = 1.0 if factor is None else factor[:, None]
    jm[:, :p], jw[:, :p] = Bm * f, Bw * f
    if X is not None:
        jm[:, p : p + q] = X
    if (
        scaling is not None
        and factor is not None
        and h0_lo is not None
        and h0_hi is not None
    ):
        hm, hw = (h0_hi + h0_lo) / 2, h0_hi - h0_lo
        jm[:, p + q :] = scaling * (0.5 * factor * hm)[:, None]
        jw[:, p + q :] = scaling * (0.5 * factor * hw)[:, None]
    scores = jm * dm[:, None] + jw * dw[:, None]
    H = None
    if want_hessian:
        H = jm.T @ (mm[:, None] * jm) + jw.T @ (ww[:, None] * jw)
        cross = jm.T @ (mw[:, None] * jw)
        H += cross + cross.T
        if (
            scaling is not None
            and factor is not None
            and h0_lo is not None
            and h0_hi is not None
        ):
            # Nonlinear endpoint chain: d²h/d(theta_b,gamma), d²h/dgamma².
            bg = (
                0.5 * factor[:, None] * (dm[:, None] * Bm + dw[:, None] * Bw)
            ).T @ scaling
            H[:p, p + q :] += bg
            H[p + q :, :p] += bg.T
            gg = 0.25 * factor * (dm * hm + dw * hw)
            H[p + q :, p + q :] += scaling.T @ (gg[:, None] * scaling)
    return scores, H


# ---------------------------------------------------------------------------
# Helpers: split theta, apply shift, compute score
# ---------------------------------------------------------------------------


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

    Generalised three-way split used by the scaled-likelihood path.  Reduces
    to the existing shift split when ``q_s = 0`` (``gamma is None``), so the
    new branch is dead code for every non-scaling call site.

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
    """
    theta_b = theta[:p]
    beta = theta[p : p + q_d] if q_d > 0 else None
    gamma = theta[p + q_d : p + q_d + q_s] if q_s > 0 else None
    return theta_b, beta, gamma


def _weighted_mask(
    mask: NDArray[np.bool_], weights: NDArray[np.float64] | None
) -> NDArray[np.bool_]:
    """Exclude zero-weight rows before evaluating a likelihood contribution."""
    return mask if weights is None else mask & (weights > 0)


def _slice_optional(
    mask: NDArray[np.bool_],
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    fourth: NDArray[np.float64] | None,
) -> tuple[
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    """Slice the optional per-row design arrays by a boolean row ``mask``.

    Returns ``(X[mask], weights[mask], offset[mask], fourth[mask])``, leaving
    any entry as ``None`` when its input is ``None``.  ``fourth`` is the
    scaling design (``scaling``) for the likelihood / score / Hessian families
    or the pre-computed ``scale_factor`` for the intercept-score family — both
    are row-sliced identically.
    """
    return (
        X[mask] if X is not None else None,
        weights[mask] if weights is not None else None,
        offset[mask] if offset is not None else None,
        fourth[mask] if fourth is not None else None,
    )


# ---------------------------------------------------------------------------
# θ-independent row groups (#220).
#
# Which rows a censoring group holds, and their slices of X, offset, scaling
# and one weight vector, do not depend on θ. The likelihood, gradient and
# Hessian helpers below read them from a ``_Groups``; called without one they
# build it on the spot, with the same masks and slicing expressions as
# before. A fit builds them once instead, in a :class:`_CensoredDesign` that
# only its closures hold, as ``_InteractionDesign`` does for interaction fits.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Rows:
    """One censoring group's slices of the per-row arrays.

    ``index`` holds the group's rows in the full data, or ``None`` when the
    group is every row, unsliced. ``weights`` is the slice of one weight
    vector; :meth:`reweighted` slices another vector at the same rows.
    """

    index: NDArray[np.intp] | None
    X: NDArray[np.float64] | None
    weights: NDArray[np.float64] | None
    offset: NDArray[np.float64] | None
    scaling: NDArray[np.float64] | None

    @classmethod
    def take(
        cls,
        mask: NDArray[np.bool_],
        X: NDArray[np.float64] | None,
        weights: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        scaling: NDArray[np.float64] | None,
    ) -> _Rows:
        """The rows of the full data that ``mask`` selects."""
        return cls(
            np.flatnonzero(mask), *_slice_optional(mask, X, weights, offset, scaling)
        )

    def sub(self, mask: NDArray[np.bool_]) -> _Rows:
        """The rows of this group that ``mask`` selects."""
        index = np.flatnonzero(mask) if self.index is None else self.index[mask]
        return _Rows(
            index,
            *_slice_optional(mask, self.X, self.weights, self.offset, self.scaling),
        )

    def arrays(
        self,
    ) -> tuple[
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
    ]:
        """``(X, weights, offset, scaling)``, the order of :func:`_slice_optional`."""
        return self.X, self.weights, self.offset, self.scaling

    def reweighted(self, weights: NDArray[np.float64] | None) -> _Rows:
        """These rows with their slice of ``weights`` (same positive rows)."""
        if weights is None:
            sliced = None
        elif self.index is None:
            sliced = weights
        else:
            sliced = weights[self.index]
        return _Rows(self.index, self.X, sliced, self.offset, self.scaling)


@dataclass(frozen=True)
class _Point:
    """A group evaluated at one response value per row: ``y`` and its rows."""

    y: NDArray[np.float64]
    rows: _Rows

    def reweighted(self, weights: NDArray[np.float64] | None) -> _Point:
        return _Point(self.y, self.rows.reweighted(weights))


@dataclass(frozen=True)
class _Pair:
    """Interval-censored rows with both bounds finite."""

    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    rows: _Rows

    def reweighted(self, weights: NDArray[np.float64] | None) -> _Pair:
        return _Pair(self.lower, self.upper, self.rows.reweighted(weights))


@dataclass(frozen=True)
class _IntervalRows:
    """The non-exact rows of an interval fit, split by which bounds are finite.

    ``only_hi`` are left-open rows (evaluated at the upper bound), ``only_lo``
    right-open rows (at the lower bound). An empty subset is ``None``.
    """

    both: _Pair | None
    only_hi: _Point | None
    only_lo: _Point | None

    def reweighted(self, weights: NDArray[np.float64] | None) -> _IntervalRows:
        return _IntervalRows(
            None if self.both is None else self.both.reweighted(weights),
            None if self.only_hi is None else self.only_hi.reweighted(weights),
            None if self.only_lo is None else self.only_lo.reweighted(weights),
        )


@dataclass(frozen=True)
class _Groups:
    """The censoring groups whose likelihood contributions are evaluated.

    ``exact`` holds the positive-weight exact rows (on the exact path, every
    row when no weight is zero); ``point`` the right- or left-censored rows,
    at ``lower`` or ``upper``; ``interval`` the non-exact rows of an interval
    fit. A group with no positive-weight row is ``None``.
    """

    exact: _Point | None
    point: _Point | None
    interval: _IntervalRows | None

    def exact_rows(self) -> _Point:
        """The exact group, which the exact path always has."""
        if self.exact is None:
            raise RuntimeError(
                "internal error: expected the exact group of an exact-path "
                "design, got None."
            )
        return self.exact

    def reweighted(self, weights: NDArray[np.float64] | None) -> _Groups:
        return _Groups(
            None if self.exact is None else self.exact.reweighted(weights),
            None if self.point is None else self.point.reweighted(weights),
            None if self.interval is None else self.interval.reweighted(weights),
        )


def _exact_point(
    y: NDArray[np.float64],
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
) -> _Point:
    """The rows the exact kernels evaluate: zero-weight rows dropped, if any."""
    if weights is not None and np.any(weights == 0):
        active = weights > 0
        return _Point(y[active], _Rows.take(active, X, weights, offset, scaling))
    return _Point(y, _Rows(None, X, weights, offset, scaling))


def _masked_point(
    values: NDArray[np.float64],
    mask: NDArray[np.bool_],
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
) -> _Point | None:
    """``values`` and the per-row slices at ``mask``; ``None`` if it is empty."""
    if not mask.any():
        return None
    return _Point(values[mask], _Rows.take(mask, X, weights, offset, scaling))


def _censored_groups(
    cd: CensoredData,
    censoring: CensoringType,
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
) -> _Groups:
    """The groups of a right-, left- or interval-censored likelihood.

    Each group's mask is its censoring mask with the zero-weight rows removed
    (``_weighted_mask``).
    """
    exact = _masked_point(
        cd.exact,
        _weighted_mask(cd.is_exact_mask, weights),
        X,
        weights,
        offset,
        scaling,
    )
    if censoring is CensoringType.RIGHT:
        mask = _weighted_mask(cd.is_right_censored_mask, weights)
        return _Groups(
            exact, _masked_point(cd.lower, mask, X, weights, offset, scaling), None
        )
    if censoring is CensoringType.LEFT:
        mask = _weighted_mask(cd.is_left_censored_mask, weights)
        return _Groups(
            exact, _masked_point(cd.upper, mask, X, weights, offset, scaling), None
        )
    if censoring is not CensoringType.INTERVAL:
        raise ValueError(
            "_censored_groups expected censoring RIGHT, LEFT or INTERVAL; got "
            f"{censoring!r}."
        )
    mask_c = _weighted_mask(~cd.is_exact_mask, weights)
    if not mask_c.any():
        return _Groups(exact, None, None)
    lo = cd.lower[mask_c]
    hi = cd.upper[mask_c]
    rows_c = _Rows.take(mask_c, X, weights, offset, scaling)
    fin_lo = np.isfinite(lo)
    fin_hi = np.isfinite(hi)
    both = fin_lo & fin_hi
    only_hi = ~fin_lo & fin_hi
    only_lo = fin_lo & ~fin_hi
    return _Groups(
        exact,
        None,
        _IntervalRows(
            _Pair(lo[both], hi[both], rows_c.sub(both)) if both.any() else None,
            _Point(hi[only_hi], rows_c.sub(only_hi)) if only_hi.any() else None,
            _Point(lo[only_lo], rows_c.sub(only_lo)) if only_lo.any() else None,
        ),
    )


def _groups(
    y: NDArray[np.float64] | CensoredData,
    censoring: CensoringType,
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
) -> _Groups:
    """The groups the likelihood dispatch evaluates for ``(y, censoring)``.

    An array ``y``, or ``CensoringType.NONE``, is the exact path on every row.
    """
    if isinstance(y, np.ndarray):
        y_arr = np.asarray(y, dtype=float).ravel()
        return _Groups(_exact_point(y_arr, X, weights, offset, scaling), None, None)
    if censoring is CensoringType.NONE:
        return _Groups(_exact_point(y.exact, X, weights, offset, scaling), None, None)
    return _censored_groups(y, censoring, X, weights, offset, scaling)


def _eval_h_censored(
    y_c: NDArray[np.float64],
    basis: BernsteinBasis,
    theta_b: NDArray[np.float64],
    X_c: NDArray[np.float64] | None,
    beta: NDArray[np.float64] | None,
    scaling_c: NDArray[np.float64] | None,
    gamma: NDArray[np.float64] | None,
    offset_c: NDArray[np.float64] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
]:
    """Evaluate ``h`` at censored rows, supporting the scaled-baseline form.

    For each row ``i``::

        h_0(y_i)  := B_basis(y_i) · θ_b
        f_i       := exp(0.5 · x_s,i · γ)             if scaling_c is given
        h_i       := h_0(y_i) · f_i + X_d,i · β       (+ offset_i)

    Returns ``(h, B_c, h0, f)`` at the stated parameter values, where
    ``B_c`` is the Bernstein evaluation matrix, ``h0`` is the unscaled / unshifted
    baseline transformation (``B_c · θ_b``), and ``f`` is the scaling factor
    vector (``None`` on the shift-only path).
    """
    B_c = basis.evaluate(y_c)
    h0 = B_c @ theta_b
    if scaling_c is not None and gamma is not None:
        f: NDArray[np.float64] | None = np.exp(0.5 * (scaling_c @ gamma))
        h_raw = h0 * cast(NDArray[np.float64], f)
    else:
        f = None
        h_raw = h0
    if X_c is not None and beta is not None:
        h_raw = h_raw + X_c @ beta
    if offset_c is not None:
        h_raw = h_raw + offset_c
    h = h_raw
    _check_finite_result(h, "transformation h")
    return h, B_c, h0, f


def _add_scaled_gamma_blocks_h(
    H: NDArray[np.float64],
    B_c: NDArray[np.float64],
    X_c: NDArray[np.float64] | None,
    S_c: NDArray[np.float64],
    f_c: NDArray[np.float64],
    h0_c: NDArray[np.float64],
    w_chain: NDArray[np.float64],
    b_grad: NDArray[np.float64],
    p: int,
    q_d: int,
    q_s: int,
) -> None:
    """In-place add (θ_b, γ), (β, γ), (γ, γ) NLL Hessian blocks for one sub-group.

    For a single-endpoint group sharing
    ``h_i = h_0(y_i)·f_i + X_d,i·β`` (right/left censored or exact), the
    per-row Hessian decomposes as
    ``w_chain · (∂h/∂θ)(∂h/∂θ)' + b_grad · ∂²h/∂θ∂θ'`` where ``w_chain``
    is the diagonal chain kernel (``-ψ'`` exact, ``λ(ψ+λ)`` right,
    ``µ(µ-ψ)`` left), ``b_grad = ∂NLL/∂h`` is the per-row gradient
    coefficient (``-ψ`` exact, ``+λ`` right, ``-µ`` left), and both are
    already row-weighted.  Writing ``m := w_chain · h_0 · f + b_grad``::

        (θ_b, γ): 0.5 · f · m · B X_s'
        (β,   γ): 0.5 · w_chain · h_0 · f · X_d X_s'   (chain only; bias = 0)
        (γ,   γ): 0.25 · h_0 · f · m · X_s X_s'

    The (θ_b, θ_b), (θ_b, β), (β, β) sub-blocks are handled by the caller
    via :func:`_assemble_hessian` with ``B̃ = f · B`` and ``w_chain``.
    """
    m_i = w_chain * h0_c * f_c + b_grad
    c_b = 0.5 * f_c * m_i
    H_bg = (B_c * c_b[:, None]).T @ S_c
    H[:p, p + q_d : p + q_d + q_s] += H_bg
    H[p + q_d : p + q_d + q_s, :p] += H_bg.T
    if X_c is not None and q_d > 0:
        c_d = 0.5 * w_chain * h0_c * f_c
        H_dg = (X_c * c_d[:, None]).T @ S_c
        H[p : p + q_d, p + q_d : p + q_d + q_s] += H_dg
        H[p + q_d : p + q_d + q_s, p : p + q_d] += H_dg.T
    c_g = 0.25 * h0_c * f_c * m_i
    H[p + q_d : p + q_d + q_s, p + q_d : p + q_d + q_s] += (S_c * c_g[:, None]).T @ S_c


def _add_grad_censored(
    grad: NDArray[np.float64],
    B_c: NDArray[np.float64],
    X_c: NDArray[np.float64] | None,
    scaling_c: NDArray[np.float64] | None,
    f_c: NDArray[np.float64] | None,
    h0_c: NDArray[np.float64],
    weight: NDArray[np.float64],
    p: int,
    q_d: int,
) -> None:
    """Accumulate ``weight · ∂h/∂θ`` into ``grad`` for one censored sub-group.

    The signed ``weight`` (already multiplied by any row weights) is the
    per-row coefficient that multiplies ``∂h/∂θ`` in the gradient of the
    NLL contribution.  With the scaled-baseline form
    ``h_i = h_0(y_i)·f_i + X_d,i·β`` and ``f_i = exp(0.5 · x_s,i · γ)``::

        ∂h_i/∂θ_b = B_c,i · f_i           (or B_c,i when f_c is None)
        ∂h_i/∂β   = x_d,i
        ∂h_i/∂γ   = 0.5 · h_0(y_i) · f_i · x_s,i

    Modifies ``grad`` in place.
    """
    if f_c is not None:
        grad[:p] += B_c.T @ (weight * f_c)
    else:
        grad[:p] += B_c.T @ weight
    if X_c is not None and q_d > 0:
        grad[p : p + q_d] += X_c.T @ weight
    if scaling_c is not None and f_c is not None:
        grad[p + q_d :] += 0.5 * (scaling_c.T @ (weight * h0_c * f_c))


def _finish_censored_grad(
    ll: np.float64, grad: NDArray[np.float64] | None
) -> NDArray[np.float64] | None:
    """Return a censored kernel's ``grad``, all-NaN when ``ll`` is non-finite.

    The censored kernels accumulate a sub-group's gradient block only while
    the running log-likelihood ``ll`` is finite (``grad is not None and
    np.isfinite(ll)``).  A non-finite ℓ comes from a zero-probability
    censored row (``log P = −inf``) or an ``h`` outside the base
    distribution's support (``NaN``).  The gradient is undefined there, and
    :func:`_negative_log_likelihood_from_dist` raises
    :class:`InfeasibleParameterError` instead of returning it.  Skipping the
    block also avoids evaluating it: with ``P = 0`` the Mills weight
    ``f(h)/P`` is capped at ``float64.max``, and multiplying it by a scaling
    factor ``f_i > 1`` overflows (issue #163).  Overflow at a finite ℓ is not
    skipped and still warns.

    Once a block was skipped the partial sum is not a gradient, so it is
    filled with NaN: no caller can read it as one.
    """
    if grad is not None and not np.isfinite(ll):
        grad.fill(np.nan)
    return grad


def _shift(
    h: NDArray[np.float64],
    X: NDArray[np.float64] | None,
    beta: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Add regression shift X @ beta to the baseline transformation h.

    Parameters
    ----------
    h : NDArray[np.float64]
        Transformation function evaluated at observations.
    X : NDArray[np.float64] | None
        Covariates of shape `(n, q)`. If None, `h` is returned unchanged.
    beta : NDArray[np.float64] | None
        Regression coefficients for the linear shift `X @ beta`.

    Returns
    -------
    NDArray[np.float64]
        Shifted transformation vector: `h + X @ beta`.
    """
    if X is not None and beta is not None:
        return h + X @ beta
    return h


def _exact_logpdf(h: NDArray[np.float64], dist: DistOps) -> NDArray[np.float64]:
    """``log f(h)`` on exact rows; the Laplace smooth part keeps only ``−log 2``.

    With :attr:`DistOps.smooth_part` the ``−|h|`` of the Laplace log density
    is dropped (ADR 0017, Decision 5), so exact rows contribute
    ``w_i (log 2 − log h'_i)`` to the negative log-likelihood. Every other
    distribution object returns :meth:`DistOps.logpdf` unchanged.
    """
    if dist.smooth_part:
        return np.full_like(h, -_LOG2)
    return dist.logpdf(h)


def _exact_neg_score(h: NDArray[np.float64], dist: DistOps) -> NDArray[np.float64]:
    """``−d log f/dh`` on exact rows: zero for the Laplace smooth part.

    The companion of :func:`_exact_logpdf`; ``_d2_logpdf`` is already zero
    for Laplace, so value, gradient and Hessian describe the same function.
    """
    if dist.smooth_part:
        return np.zeros_like(h)
    return _neg_score(h, dist)


def _neg_score(h: NDArray[np.float64], dist: DistOps) -> NDArray[np.float64]:
    """Compute -(∂ log f(h) / ∂h) for the base distribution.

    Parameters
    ----------
    h : NDArray[np.float64]
        Values of the transformation function.
    dist : DistOps
        Distribution wrapper (dispatched on :attr:`DistOps.kind`).

    Returns
    -------
    NDArray[np.float64]
        The negative derivative of the log-density.

        * normal (N(0,1)):              ``h``
        * logistic:                     ``2 F(h) - 1``
        * min_extreme_value (gumbel_l): ``exp(h) - 1``
        * max_extreme_value (gumbel_r): ``1 - exp(-h)``
        * exponential:                  ``1`` (constant)
        * laplace:                      ``sign(h)``
        * cauchy:                       ``2h / (1 + h²)``
    """
    kind = dist.kind
    if kind == "normal":
        return h
    if kind == "logistic":
        return 2.0 * dist.cdf(h) - 1.0
    if kind == "min_extreme_value":
        return np.exp(h) - 1.0
    if kind == "max_extreme_value":
        return 1.0 - np.exp(-h)
    if kind == "exponential":
        return np.ones_like(h)
    if kind == "laplace":
        return cast(NDArray[np.float64], np.sign(h))
    if kind == "cauchy":
        r = np.hypot(1.0, h)
        return 2.0 * (h / r) / r
    raise AssertionError(f"unhandled dist.kind={kind!r}")


# Inverse Mills expansion x + sum c_k/x^(2k+1), used only at x >= 30.
_NORMAL_MILLS_COEFFS = (1.0, -2.0, 10.0, -74.0, 706.0, -8162.0, 110410.0)


def _normal_tail_curvature(
    h: NDArray[np.float64], weight: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Mills derivative, avoiding cancellation in lambda*(lambda-h)."""
    out = np.empty_like(h)
    large = h >= 30
    x = 1 / h[large]
    out[large] = 1.0
    for k, coeff in enumerate(_NORMAL_MILLS_COEFFS):
        out[large] -= (2 * k + 1) * coeff * x ** (2 * k + 2)
    out[~large] = weight[~large] * (weight[~large] - h[~large])
    return out


def _normal_interval_location(
    a: NDArray[np.float64], b: NDArray[np.float64]
) -> tuple[NDArray[np.float64], ...]:
    """Upper-tail midpoint/width partials without squared-Mills cancellation."""
    width = b - a
    la = _tail_weight(a, _NORM_OPS, survival=True)
    lb = _tail_weight(b, _NORM_OPS, survival=True)
    ca, cb = _normal_tail_curvature(a, la), _normal_tail_curvature(b, lb)
    # Divided differences of the Mills expansion retain lambda(b)-lambda(a)
    # even when b-a is a few ulps and subtracting two ratios would lose it.
    ia, ib = 1 / a, 1 / b
    divided = np.zeros_like(a)
    for k, coeff in enumerate(_NORMAL_MILLS_COEFFS):
        n = 2 * k + 1
        divided += coeff * sum(ia**j * ib ** (n - 1 - j) for j in range(n))
    delta = width * (1 - ia * ib * divided)
    log_r = -width * (a / 2 + b / 2) - np.log1p(delta / la)
    u = np.exp(log_r) / (-np.expm1(log_r))
    total = la + lb
    dm = -la + u * delta
    dw = la / 2 + u * total / 2
    mm = -ca + u * (cb - ca) - (u * delta) * ((1 + u) * delta)
    mw = ca / 2 + u * ((ca + cb) - delta * total * (1 + u)) / 2
    ww = -ca / 4 + u * (cb - ca) / 4 - (u * total) * ((1 + u) * total) / 4
    return dm, dw, mm, mw, ww


def _log_tail_weight(
    h: NDArray[np.float64], dist: DistOps, *, survival: bool
) -> NDArray[np.float64]:
    """log(f/S) or log(f/F), retaining EV's h term when exp(h) swamps it."""
    if dist.kind == "normal":
        x = h if survival else -h
        out = np.empty_like(x)
        upper = x >= 0
        out[upper] = np.log(np.sqrt(2 / np.pi) / erfcx(x[upper] / np.sqrt(2)))
        out[~upper] = dist.logpdf(x[~upper]) - dist.logsf(x[~upper])
        return out
    if dist.kind == "min_extreme_value" and survival:
        return h
    if dist.kind == "max_extreme_value" and not survival:
        return -h
    tail = dist.logsf(h) if survival else dist.logcdf(h)
    return dist.logpdf(h) - tail


def _tail_weight(
    h: NDArray[np.float64], dist: DistOps, *, survival: bool
) -> NDArray[np.float64]:
    """f/S or f/F on the shared log-tail route."""
    return np.exp(_log_tail_weight(h, dist, survival=survival))


def _tail_curvature(
    h: NDArray[np.float64],
    dist: DistOps,
    weight: NDArray[np.float64],
    *,
    survival: bool,
) -> NDArray[np.float64]:
    """Negative second derivative of log S / log F at a single endpoint."""
    if dist.kind == "normal":
        return _normal_tail_curvature(h if survival else -h, weight)
    if (dist.kind == "min_extreme_value" and survival) or (
        dist.kind == "max_extreme_value" and not survival
    ):
        return weight
    # Evaluate only nonzero weights: a vanishing tail derivative times an
    # overflowing density score is zero, rather than the undefined 0*inf.
    out = np.zeros_like(weight)
    use = weight != 0
    psi = -_neg_score(h[use], dist)
    out[use] = weight[use] * (weight[use] + psi if survival else weight[use] - psi)
    return out


def _d2_logpdf(h: NDArray[np.float64], dist: DistOps) -> NDArray[np.float64]:
    """Compute ``ψ'(h) = d² log f(h) / dh²`` for the base distribution.

    Parameters
    ----------
    h : NDArray[np.float64]
        Values of the transformation function.
    dist : DistOps
        Distribution wrapper (dispatched on :attr:`DistOps.kind`).

    Returns
    -------
    NDArray[np.float64]
        The second derivative of ``log f`` w.r.t. ``h``.

        * normal (N(0,1)):              ``-1``
        * logistic:                     ``-2 · f(h)`` where ``f`` is logistic pdf
        * min_extreme_value (gumbel_l): ``-exp(h)``
        * max_extreme_value (gumbel_r): ``-exp(-h)``
        * exponential:                  ``0``  (log f is linear in h)
        * laplace:                      ``0``  (log f is piecewise linear; a.e.)
        * cauchy:                       ``2(h² - 1) / (1 + h²)²``
                                        (not log-concave: positive for |h| > 1)

    Notes
    -----
    Used to assemble the analytical Hessian of the log-likelihood.  For
    log-concave base distributions, ``ψ'(h) ≤ 0`` for every h.  Note that
    Cauchy is *not* log-concave, so ``ψ'(h)`` can be positive for ``|h| > 1``,
    meaning the Hessian of the negative log-likelihood may not be PSD.
    """
    kind = dist.kind
    if kind == "normal":
        return np.full_like(h, -1.0)
    if kind == "logistic":
        return -2.0 * dist.pdf(h)
    if kind == "min_extreme_value":
        return cast(NDArray[np.float64], -np.exp(h))
    if kind == "max_extreme_value":
        return cast(NDArray[np.float64], -np.exp(-h))
    if kind == "exponential":
        return np.zeros_like(h)
    if kind == "laplace":
        return np.zeros_like(h)
    if kind == "cauchy":
        r = np.hypot(1.0, h)
        return 2.0 * ((h / r) ** 2 - (1 / r) ** 2) / r / r
    raise AssertionError(f"unhandled dist.kind={kind!r}")


def _validate_weights_offset(
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    n: int,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Validate and coerce per-observation weights and offset arrays.

    Parameters
    ----------
    weights:
        Per-observation weights. Must have shape ``(n,)``, be finite, and be
        non-negative. ``None`` is equivalent to unit weights (no array
        allocated).
    offset:
        Per-observation fixed linear predictor offset. Must have shape
        ``(n,)`` and be finite. ``None`` is equivalent to zero offset.
    n:
        Expected number of observations.

    Returns
    -------
    (weights, offset)
        Validated, float64-cast arrays or ``None``.

    Raises
    ------
    ValueError
        If ``weights`` or ``offset`` have the wrong shape, contain non-finite
        values, or ``weights`` contains negative values.
    """
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (n,):
            raise ValueError(f"weights must have shape ({n},), got {weights.shape}.")
        if not np.all(np.isfinite(weights)):
            raise ValueError(
                "weights must be finite (no NaN or inf), "
                f"got {weights[~np.isfinite(weights)][0]}."
            )
        if np.any(weights < 0.0):
            raise ValueError(
                f"weights must be non-negative, got minimum {weights.min()}."
            )
        if not np.any(weights > 0.0):
            raise ValueError(
                "weights must have at least one positive entry; "
                "got all-zero weights, which provide no information."
            )
    if offset is not None:
        offset = _validate_offset(offset, n)
    return weights, offset


def _validate_nonempty(n: int) -> None:
    """Reject a response with no observations.

    The model and optimiser layers share this check (#250): an empty ``y``
    has no likelihood to maximise, and the solver objective's mean weight
    ``1/n`` is undefined.

    Parameters
    ----------
    n:
        Number of observations in ``y``.

    Raises
    ------
    ValueError
        If ``n == 0``.
    """
    if n == 0:
        raise ValueError(
            "y must contain at least one observation (expected n ≥ 1), got n = 0."
        )


def _validate_offset(
    offset: NDArray[np.float64],
    n: int,
) -> NDArray[np.float64]:
    """Validate and coerce a per-observation offset array.

    Parameters
    ----------
    offset:
        Array to validate.  Must have shape ``(n,)`` and be finite.
    n:
        Expected length.

    Returns
    -------
    NDArray[np.float64]
        Validated, float64-cast array of shape ``(n,)``.

    Raises
    ------
    ValueError
        If ``offset`` has the wrong shape or contains non-finite values.
    """
    offset = np.asarray(offset, dtype=np.float64)
    if offset.shape != (n,):
        raise ValueError(f"offset must have shape ({n},), got {offset.shape}.")
    if not np.all(np.isfinite(offset)):
        raise ValueError("offset must be finite (no NaN or inf).")
    return offset


def _validate_likelihood_input(
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
    censoring: CensoringType,
) -> None:
    """Validate supported combinations, censoring and skipped numerical rows."""
    if isinstance(y, CensoredData):
        if _has_truncation(y):
            if isinstance(basis, InteractionBasis):
                raise NotImplementedError(
                    "InteractionBasis does not support truncation; "
                    "got CensoredData with truncation bounds."
                )
            if scaling is not None:
                raise NotImplementedError(
                    "scaling= does not support truncation; "
                    "got CensoredData with truncation bounds."
                )
        if isinstance(basis, InteractionBasis) and y.n_censored:
            raise NotImplementedError(
                "InteractionBasis supports exact data only; "
                f"got {y.n_censored} censored row(s)."
            )
        y._validate_censoring(censoring)
    if weights is None or not np.any(weights == 0):
        return
    zero = weights == 0
    values: tuple[tuple[str, NDArray[np.float64] | None], ...]
    if isinstance(y, CensoredData):
        bad = zero & y.is_exact_mask & ~np.isfinite(y.exact)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"CensoredData.exact[{i}] must be finite; got {y.exact[i]}."
            )
        values = (
            ("exact", y.exact),
            ("lower", y.lower),
            ("upper", y.upper),
            ("trunc_lower", y.trunc_lower),
            ("trunc_upper", y.trunc_upper),
        )
    else:
        if not np.all(np.isfinite(np.asarray(y).ravel()[zero])):
            i = int(np.flatnonzero(zero & ~np.isfinite(np.asarray(y).ravel()))[0])
            raise ValueError(
                f"y[{i}] must be finite for exact observations; "
                f"got {np.asarray(y).ravel()[i]}."
            )
        values = (("y", np.asarray(y).ravel()),)
    a, b = basis.support
    y_basis = basis.y_basis if isinstance(basis, InteractionBasis) else basis
    for name, column in values:
        if column is not None:
            finite = column[zero & np.isfinite(column)]
            bad_values = finite[(finite < a) | (finite > b)]
            if bad_values.size:
                raise ValueError(
                    f"{name} must lie within basis support [{a}, {b}]; "
                    f"got {bad_values[0]} on a zero-weight row."
                )
            if finite.size:
                y_basis.evaluate(finite)
    if X is not None:
        x_rows = (
            basis._coerce_x(X)[zero] if isinstance(basis, InteractionBasis) else X[zero]
        )
        bad_values = x_rows[~np.isfinite(x_rows)]
        if bad_values.size:
            raise ValueError(
                f"X must be finite; got {bad_values[0]} on a zero-weight row."
            )
        if isinstance(basis, InteractionBasis):
            basis.x_basis.evaluate(x_rows)
    if scaling is not None:
        bad_values = scaling[zero][~np.isfinite(scaling[zero])]
        if bad_values.size:
            raise ValueError(
                f"scaling must be finite; got {bad_values[0]} on a zero-weight row."
            )


def _inverse_hp(
    hp: NDArray[np.float64], weights: NDArray[np.float64] | None
) -> NDArray[np.float64]:
    """Return ``1 / hp`` (or ``weights / hp``) while silencing divide warnings."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (1.0 / hp) if weights is None else (weights / hp)
    return result


def _outer(
    U: NDArray[np.float64],
    Xu: NDArray[np.float64] | None,
    V: NDArray[np.float64],
    Xv: NDArray[np.float64] | None,
    w_vec: NDArray[np.float64],
    p: int,
    q: int,
) -> NDArray[np.float64]:
    """Compute ``[U, Xu]^T diag(w_vec) [V, Xv]`` as a ``(p+q, p+q)`` block.

    Reused by the interval-censored Hessian and the truncation Hessian to chain
    a 2x2 second-derivative kernel through the design matrices ``[B, X]``.
    """
    Uw = U * w_vec[:, None]
    out = np.zeros((p + q, p + q), dtype=np.float64)
    out[:p, :p] = Uw.T @ V
    if Xu is not None and Xv is not None and q > 0:
        out[:p, p:] = Uw.T @ Xv
        out[p:, :p] = (Xu * w_vec[:, None]).T @ V
        out[p:, p:] = (Xu * w_vec[:, None]).T @ Xv
    return out


# ---------------------------------------------------------------------------
# Truncation correction
# ---------------------------------------------------------------------------
#
# Under truncation [l_i, u_i] each observation is conditioned on being inside
# the observable window:
#
#     ℓ_i(θ) = ℓ_uncond_i(θ) − log P_i(θ),
#     P_i(θ) = F(h(u_i|x_i)) − F(h(l_i|x_i))
#
# This factorisation requires the observation event A_i = [lower_i, upper_i]
# to be contained in B_i = [trunc_lower_i, trunc_upper_i] — otherwise the
# numerator should be P(A_i ∩ B_i), not P(A_i).  CensoredData enforces
# A_i ⊆ B_i at construction (see variables.py), so the helpers below assume
# the precondition holds.
#
# The censoring branch produces ℓ_uncond; the helpers below add the
# −log P_i correction (and its derivatives) on top.  The five public
# dispatchers (log_likelihood, negative_log_likelihood, score_matrix,
# hessian, intercept_score) call into these helpers when the CensoredData
# input carries trunc_lower / trunc_upper.
#
# Per-observation cases (mirrors the fin_lo / fin_hi split used by
# _ll_interval):
#
#   trunc_lower finite, trunc_upper finite  →  log P = log[F(h_u) − F(h_l)]
#   trunc_lower = −∞,    trunc_upper finite →  log P = log F(h_u)
#   trunc_lower finite,  trunc_upper = +∞   →  log P = log S(h_l)
#   both infinite                            →  log P = 0  (no contribution)


def _has_truncation(cd: CensoredData) -> bool:
    """Whether ``cd`` carries any truncation information."""
    return cd.trunc_lower is not None or cd.trunc_upper is not None


def _trunc_bounds(
    cd: CensoredData,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(lo, hi)`` per-observation truncation arrays.

    A missing side is expanded to ``±inf`` so the rest of the helpers can
    treat both bounds uniformly via ``np.isfinite`` masks.
    """
    n = cd.n
    lo = (
        cd.trunc_lower
        if cd.trunc_lower is not None
        else np.full(n, -np.inf, dtype=np.float64)
    )
    hi = (
        cd.trunc_upper
        if cd.trunc_upper is not None
        else np.full(n, np.inf, dtype=np.float64)
    )
    return lo, hi


@dataclass(frozen=True)
class _TruncRows:
    """The θ-independent rows of the truncation correction (#220).

    The three subsets, by which truncation bounds are finite, keep only
    positive-weight rows. Each holds its bound values and its slices of
    ``X``, ``offset`` and one weight vector; :meth:`reweighted` slices
    another vector at the same rows.
    """

    n: int
    both: NDArray[np.bool_]
    only_hi: NDArray[np.bool_]
    only_lo: NDArray[np.bool_]
    lo_b: NDArray[np.float64]
    hi_b: NDArray[np.float64]
    X_b: NDArray[np.float64] | None
    offset_b: NDArray[np.float64] | None
    hi_o: NDArray[np.float64]
    X_only_hi: NDArray[np.float64] | None
    offset_only_hi: NDArray[np.float64] | None
    lo_o: NDArray[np.float64]
    X_only_lo: NDArray[np.float64] | None
    offset_only_lo: NDArray[np.float64] | None
    w_both: NDArray[np.float64] | None
    w_only_hi: NDArray[np.float64] | None
    w_only_lo: NDArray[np.float64] | None

    @classmethod
    def build(
        cls,
        cd: CensoredData,
        X: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        weights: NDArray[np.float64] | None,
    ) -> _TruncRows:
        lo, hi = _trunc_bounds(cd)
        fin_lo = np.isfinite(lo)
        fin_hi = np.isfinite(hi)
        both = _weighted_mask(fin_lo & fin_hi, weights)
        only_hi = _weighted_mask(~fin_lo & fin_hi, weights)
        only_lo = _weighted_mask(fin_lo & ~fin_hi, weights)

        def x_of(mask: NDArray[np.bool_]) -> NDArray[np.float64] | None:
            return X[mask] if X is not None else None

        def offset_of(mask: NDArray[np.bool_]) -> NDArray[np.float64] | None:
            return offset[mask] if offset is not None else None

        return cls(
            n=cd.n,
            both=both,
            only_hi=only_hi,
            only_lo=only_lo,
            lo_b=lo[both],
            hi_b=hi[both],
            X_b=x_of(both),
            offset_b=offset_of(both),
            hi_o=hi[only_hi],
            X_only_hi=x_of(only_hi),
            offset_only_hi=offset_of(only_hi),
            lo_o=lo[only_lo],
            X_only_lo=x_of(only_lo),
            offset_only_lo=offset_of(only_lo),
            w_both=weights[both] if weights is not None else None,
            w_only_hi=weights[only_hi] if weights is not None else None,
            w_only_lo=weights[only_lo] if weights is not None else None,
        )

    def reweighted(self, weights: NDArray[np.float64] | None) -> _TruncRows:
        """These rows with their slices of ``weights`` (same positive rows)."""
        return replace(
            self,
            w_both=weights[self.both] if weights is not None else None,
            w_only_hi=weights[self.only_hi] if weights is not None else None,
            w_only_lo=weights[self.only_lo] if weights is not None else None,
        )


@dataclass
class _TruncContext:
    """Pre-computed pieces shared across truncation-correction outputs.

    ``w_both``, ``w_only_hi`` and ``w_only_lo`` are each subset's slice of
    the weights the context was built with (``None`` without weights).
    """

    n: int
    both: NDArray[np.bool_]
    only_hi: NDArray[np.bool_]
    only_lo: NDArray[np.bool_]
    # "both finite" subset
    B_lo_b: NDArray[np.float64]
    B_hi_b: NDArray[np.float64]
    h_lo_b: NDArray[np.float64]
    h_hi_b: NDArray[np.float64]
    X_b: NDArray[np.float64] | None
    # "only upper finite" subset
    B_hi_o: NDArray[np.float64]
    h_hi_o: NDArray[np.float64]
    X_only_hi: NDArray[np.float64] | None
    # "only lower finite" subset
    B_lo_o: NDArray[np.float64]
    h_lo_o: NDArray[np.float64]
    X_only_lo: NDArray[np.float64] | None
    w_both: NDArray[np.float64] | None
    w_only_hi: NDArray[np.float64] | None
    w_only_lo: NDArray[np.float64] | None


def _build_truncation_context(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None = None,
    *,
    rows: _TruncRows | None = None,
) -> _TruncContext:
    """Evaluate basis matrices and unclipped ``h`` at the truncation bounds.

    Returns a :class:`_TruncContext` carrying the three sub-mask buffers.
    Empty subsets get zero-row arrays so downstream helpers can blindly
    iterate without ``mask.any()`` guards. ``rows``, a fit's prepared
    :class:`_TruncRows` for the same inputs, replaces their slicing.
    """
    p = basis.order + 1
    theta_b, beta = _split_theta(theta, p, X)
    if rows is None:
        rows = _TruncRows.build(cd, X, offset, weights)

    def _eval(
        sub_mask: NDArray[np.bool_],
        y_vals: NDArray[np.float64],
        X_sub: NDArray[np.float64] | None,
        offset_sub: NDArray[np.float64] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
        if not sub_mask.any():
            empty_B = np.zeros((0, p), dtype=np.float64)
            empty_h = np.zeros(0, dtype=np.float64)
            empty_X = None if X is None else np.zeros((0, X.shape[1]), dtype=np.float64)
            return empty_B, empty_h, empty_X
        B = basis.evaluate(y_vals)
        shift = (X_sub @ beta) if (X_sub is not None and beta is not None) else 0.0
        if offset_sub is not None:
            shift = shift + offset_sub
        h = B @ theta_b + shift
        _check_finite_result(h, "truncation transformation h")
        return B, h, X_sub

    B_lo_b, h_lo_b, X_b = _eval(rows.both, rows.lo_b, rows.X_b, rows.offset_b)
    B_hi_b, h_hi_b, _ = _eval(rows.both, rows.hi_b, rows.X_b, rows.offset_b)

    B_hi_o, h_hi_o, X_only_hi = _eval(
        rows.only_hi, rows.hi_o, rows.X_only_hi, rows.offset_only_hi
    )
    B_lo_o, h_lo_o, X_only_lo = _eval(
        rows.only_lo, rows.lo_o, rows.X_only_lo, rows.offset_only_lo
    )

    return _TruncContext(
        n=rows.n,
        both=rows.both,
        only_hi=rows.only_hi,
        only_lo=rows.only_lo,
        B_lo_b=B_lo_b,
        B_hi_b=B_hi_b,
        h_lo_b=h_lo_b,
        h_hi_b=h_hi_b,
        X_b=X_b,
        B_hi_o=B_hi_o,
        h_hi_o=h_hi_o,
        X_only_hi=X_only_hi,
        B_lo_o=B_lo_o,
        h_lo_o=h_lo_o,
        X_only_lo=X_only_lo,
        w_both=rows.w_both,
        w_only_hi=rows.w_only_hi,
        w_only_lo=rows.w_only_lo,
    )


def _truncation_log_p(ctx: _TruncContext, dist: DistOps) -> NDArray[np.float64]:
    """Per-observation ``log P_i`` (zero where neither bound is finite)."""
    log_p = np.zeros(ctx.n, dtype=np.float64)
    if ctx.both.any():
        log_p[ctx.both] = _log_diff_ndtr(ctx.h_lo_b, ctx.h_hi_b, dist=dist)
    if ctx.only_hi.any():
        _logcdf = dist.logcdf
        log_p[ctx.only_hi] = _logcdf(ctx.h_hi_o)
    if ctx.only_lo.any():
        log_p[ctx.only_lo] = dist.logsf(ctx.h_lo_o)
    return log_p


def _truncation_ll(
    ctx: _TruncContext,
    dist: DistOps,
    weights: NDArray[np.float64] | None,
) -> float:
    """Scalar correction ``-Σ w_i · log P_i`` to add to the log-likelihood."""
    log_p = _truncation_log_p(ctx, dist)
    if weights is not None:
        return float(-np.dot(weights, log_p))
    return float(-np.sum(log_p))


def _truncation_weights(
    ctx: _TruncContext,
    dist: DistOps,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Return the four (sub-mask aligned) ``f / P`` weights used by the
    derivative corrections.

    Outputs:

    * ``w_lo_b``, ``w_hi_b`` for the "both finite" subset
      (``= f(h_l) / P``, ``= f(h_u) / P`` respectively).
    * ``w_hi_only`` for the "only upper finite" subset (inverse Mills ratio
      ``f(h_u) / F(h_u)``).
    * ``w_lo_only`` for the "only lower finite" subset (hazard
      ``f(h_l) / S(h_l)``).
    """
    if ctx.both.any():
        log_p_b = _log_diff_ndtr(ctx.h_lo_b, ctx.h_hi_b, dist=dist)
        w_hi_b, w_lo_b = _pair_density_weights(ctx.h_lo_b, ctx.h_hi_b, log_p_b, dist)
    else:
        w_hi_b = np.zeros(0, dtype=np.float64)
        w_lo_b = np.zeros(0, dtype=np.float64)

    if ctx.only_hi.any():
        w_hi_only = _tail_weight(ctx.h_hi_o, dist, survival=False)
    else:
        w_hi_only = np.zeros(0, dtype=np.float64)

    if ctx.only_lo.any():
        w_lo_only = _tail_weight(ctx.h_lo_o, dist, survival=True)
    else:
        w_lo_only = np.zeros(0, dtype=np.float64)

    return w_lo_b, w_hi_b, w_hi_only, w_lo_only


def _truncation_grad_nll(
    ctx: _TruncContext,
    dist: DistOps,
    p: int,
    q: int,
) -> NDArray[np.float64]:
    """Correction added to ``∂(-ℓ)/∂θ``.

    For each observation ``ℓ_trunc = -log P``, so the contribution to the
    gradient of the *negative* log-likelihood is ``+∂log P/∂θ``:

    * **both finite**: ``+(B(u)·w_hi − B(l)·w_lo)`` for ``θ_b``
      and ``+(w_hi − w_lo)·x`` for ``β``.
    * **only upper finite**: ``+B(u)·µ`` for ``θ_b``, ``+µ·x`` for ``β``,
      where ``µ = f(h_u)/F(h_u)`` (inverse Mills ratio).
    * **only lower finite**: ``-B(l)·λ`` for ``θ_b``, ``-λ·x`` for ``β``,
      where ``λ = f(h_l)/S(h_l)`` (hazard).
    """
    grad = np.zeros(p + q, dtype=np.float64)
    _, _, w_hi_only, w_lo_only = _truncation_weights(ctx, dist)

    if ctx.both.any():
        rows, _ = _interval_derivatives(
            ctx.h_lo_b,
            ctx.h_hi_b,
            ctx.B_lo_b,
            ctx.B_hi_b,
            ctx.X_b,
            dist,
            ctx.w_both,
        )
        grad += rows.sum(axis=0)

    if ctx.only_hi.any():
        wh = w_hi_only
        if ctx.w_only_hi is not None:
            wh = ctx.w_only_hi * wh
        grad[:p] += ctx.B_hi_o.T @ wh
        if ctx.X_only_hi is not None:
            grad[p:] += ctx.X_only_hi.T @ wh

    if ctx.only_lo.any():
        wl = w_lo_only
        if ctx.w_only_lo is not None:
            wl = ctx.w_only_lo * wl
        grad[:p] -= ctx.B_lo_o.T @ wl
        if ctx.X_only_lo is not None:
            grad[p:] -= ctx.X_only_lo.T @ wl

    return grad


def _truncation_scores(
    ctx: _TruncContext,
    dist: DistOps,
    n: int,
    p: int,
    q: int,
) -> NDArray[np.float64]:
    """Per-observation correction ``∂log P_i/∂θ`` (shape ``(n, p+q)``).

    Caller subtracts this from the unconditional ``∂ℓ_i/∂θ`` matrix.  Rows
    are weighted following the R ``sandwich`` ``estfun`` convention so that
    column sums equal the full weighted gradient of ``-Σ_i log P_i``.
    """
    out = np.zeros((n, p + q), dtype=np.float64)
    _, _, w_hi_only, w_lo_only = _truncation_weights(ctx, dist)

    if ctx.both.any():
        out[ctx.both], _ = _interval_derivatives(
            ctx.h_lo_b,
            ctx.h_hi_b,
            ctx.B_lo_b,
            ctx.B_hi_b,
            ctx.X_b,
            dist,
            ctx.w_both,
        )

    if ctx.only_hi.any():
        rows = np.flatnonzero(ctx.only_hi)
        wh = w_hi_only
        if ctx.w_only_hi is not None:
            wh = ctx.w_only_hi * wh
        out[rows, :p] = ctx.B_hi_o * wh[:, None]
        if ctx.X_only_hi is not None:
            out[rows, p:] = ctx.X_only_hi * wh[:, None]

    if ctx.only_lo.any():
        rows = np.flatnonzero(ctx.only_lo)
        wl = w_lo_only
        if ctx.w_only_lo is not None:
            wl = ctx.w_only_lo * wl
        out[rows, :p] = -ctx.B_lo_o * wl[:, None]
        if ctx.X_only_lo is not None:
            out[rows, p:] = -ctx.X_only_lo * wl[:, None]

    return out


def _truncation_hess_nll(
    ctx: _TruncContext,
    dist: DistOps,
    p: int,
    q: int,
) -> NDArray[np.float64]:
    """Correction added to ``∂²(-ℓ)/∂θ²`` (the negative log-likelihood Hessian).

    Since ``ℓ_trunc = -log P``, the contribution to ``∂²(-ℓ)/∂θ²`` equals
    ``+∂²log P/∂θ²`` — the *negation* of the corresponding interval /
    left / right censoring Hessian block evaluated at the truncation
    bounds.
    """
    H = np.zeros((p + q, p + q), dtype=np.float64)
    _, _, w_hi_only, w_lo_only = _truncation_weights(ctx, dist)

    if ctx.both.any():
        _, block = _interval_derivatives(
            ctx.h_lo_b,
            ctx.h_hi_b,
            ctx.B_lo_b,
            ctx.B_hi_b,
            ctx.X_b,
            dist,
            ctx.w_both,
            want_hessian=True,
        )
        if block is not None:
            H += block

    if ctx.only_hi.any():
        # log P = log F(h_u);   ∂²log F/∂h² = -µ(µ - ψ).

        w_block = _tail_curvature(ctx.h_hi_o, dist, w_hi_only, survival=False)
        if ctx.w_only_hi is not None:
            w_block = ctx.w_only_hi * w_block
        H -= _assemble_hessian(ctx.B_hi_o, w_block, ctx.X_only_hi, p, q)

    if ctx.only_lo.any():
        # log P = log S(h_l);   ∂²log S/∂h² = -λ(ψ + λ).

        w_block = _tail_curvature(ctx.h_lo_o, dist, w_lo_only, survival=True)
        if ctx.w_only_lo is not None:
            w_block = ctx.w_only_lo * w_block
        H -= _assemble_hessian(ctx.B_lo_o, w_block, ctx.X_only_lo, p, q)

    return H


def _truncation_intercept_score(
    ctx: _TruncContext,
    dist: DistOps,
    n: int,
) -> NDArray[np.float64]:
    """Per-observation correction ``∂log P_i/∂α`` (length ``n``).

    Caller subtracts this from the unconditional intercept score.

    Closed forms:

    * **both finite**: ``w_hi − w_lo``
    * **only upper finite**: ``+µ`` (inverse Mills ratio at ``h_u``)
    * **only lower finite**: ``−λ`` (negative hazard at ``h_l``)
    """
    out = np.zeros(n, dtype=np.float64)
    _, _, w_hi_only, w_lo_only = _truncation_weights(ctx, dist)

    if ctx.both.any():
        log_p = _log_diff_ndtr(ctx.h_lo_b, ctx.h_hi_b, dist)
        vals = _interval_location(ctx.h_lo_b, ctx.h_hi_b, log_p, dist)[0]
        if ctx.w_both is not None:
            vals = ctx.w_both * vals
        out[ctx.both] = vals

    if ctx.only_hi.any():
        vals = w_hi_only
        if ctx.w_only_hi is not None:
            vals = ctx.w_only_hi * vals
        out[ctx.only_hi] = vals

    if ctx.only_lo.any():
        vals = -w_lo_only
        if ctx.w_only_lo is not None:
            vals = ctx.w_only_lo * vals
        out[ctx.only_lo] = vals

    return out


@dataclass(frozen=True)
class _CensoredDesign:
    """A shift fit's θ-independent likelihood rows, prepared once (#220).

    Holds, for one ``(y, censoring, X, weights, offset, scaling)``, the
    censoring groups (:class:`_Groups`) and, for truncated data, the
    truncation rows (:class:`_TruncRows`): each group's positive-weight rows
    and their slices of the response bounds, ``X``, ``offset``, ``scaling``
    and ``weights``. The likelihood, gradient and Hessian dispatchers read
    them instead of rebuilding the masks and slices on every evaluation;
    without a design they build the same groups themselves.

    Like ``_InteractionDesign``, a fit builds it once and shares it only
    through its own closures, so it is released when the fit returns. It is
    never cached, stored on a model or put in a result.

    A design is tied to the arrays it was built from: the dispatchers check
    each input by identity (:meth:`check`). A fit evaluates with two weight
    vectors, the caller's and the unit-sum solver weights; they have the same
    positive rows, so :meth:`reweighted` shares the masks and slices and
    re-slices only the weights. A slice of one vector is never used with the
    other.
    """

    y: NDArray[np.float64] | CensoredData
    censoring: CensoringType
    X: NDArray[np.float64] | None
    weights: NDArray[np.float64] | None
    offset: NDArray[np.float64] | None
    scaling: NDArray[np.float64] | None
    groups: _Groups
    truncation: _TruncRows | None

    @classmethod
    def build(
        cls,
        y: NDArray[np.float64] | CensoredData,
        censoring: CensoringType,
        X: NDArray[np.float64] | None,
        weights: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        scaling: NDArray[np.float64] | None,
    ) -> _CensoredDesign:
        """Prepare the rows of validated likelihood inputs."""
        truncation = (
            _TruncRows.build(y, X, offset, weights)
            if isinstance(y, CensoredData) and _has_truncation(y)
            else None
        )
        return cls(
            y,
            censoring,
            X,
            weights,
            offset,
            scaling,
            _groups(y, censoring, X, weights, offset, scaling),
            truncation,
        )

    def reweighted(self, weights: NDArray[np.float64] | None) -> _CensoredDesign:
        """The design of the same inputs with ``weights`` in place of its own.

        With the same positive rows the masks and slices are shared and only
        ``weights`` is sliced; otherwise the design is built afresh.
        """
        if not _same_positive_rows(self.weights, weights):
            return _CensoredDesign.build(
                self.y, self.censoring, self.X, weights, self.offset, self.scaling
            )
        return _CensoredDesign(
            self.y,
            self.censoring,
            self.X,
            weights,
            self.offset,
            self.scaling,
            self.groups.reweighted(weights),
            None if self.truncation is None else self.truncation.reweighted(weights),
        )

    def check(
        self,
        y: NDArray[np.float64] | CensoredData,
        censoring: CensoringType,
        X: NDArray[np.float64] | None,
        weights: NDArray[np.float64] | None,
        offset: NDArray[np.float64] | None,
        scaling: NDArray[np.float64] | None,
    ) -> None:
        """Raise unless these are the very inputs the design was built from."""
        if not (
            self.y is y
            and self.censoring is censoring
            and self.X is X
            and self.weights is weights
            and self.offset is offset
            and self.scaling is scaling
        ):
            raise RuntimeError(
                "internal error: expected the likelihood inputs this "
                "_CensoredDesign was built from (y, censoring, X, weights, "
                "offset and scaling, by identity); got other arrays."
            )


def _same_positive_rows(
    a: NDArray[np.float64] | None, b: NDArray[np.float64] | None
) -> bool:
    """Whether two weight vectors (``None``: unit weights) share positive rows."""
    if a is None and b is None:
        return True
    if a is None:
        return bool(np.all(cast(NDArray[np.float64], b) > 0))
    if b is None:
        return bool(np.all(a > 0))
    return bool(np.array_equal(a > 0, b > 0))


# ---------------------------------------------------------------------------
# Private log-likelihood functions — one per censoring type
# ---------------------------------------------------------------------------


def _ll_none(
    y: NDArray[np.float64],
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    point: _Point | None = None,
) -> np.float64:
    """Computes the log-likelihood for exactly observed (uncensored) data.

    Formula
    -------
    Shift-only path (``scaling is None``)::

        h_i  = B_i · θ_b + X_i · β    (+ offset)
        h'_i = B'_i · θ_b
        ℓ    = Σ w_i [log f(h_i) + log h'_i]

    Scaled path (``scaling is not None``; ADR 0002)::

        f_i  = exp(0.5 · X_s_i · γ)        positive scaling factor
        h_i  = (B_i · θ_b) · f_i + X_i · β (+ offset)
        h'_i = (B'_i · θ_b) · f_i

    The factor of ``0.5`` in the exponent matches mlt's internal convention
    (``mlt:::tmlt`` evaluates ``sterm <- exp(0.5 * <scaling_predict>)``), so
    mltpy's γ is sign- *and* magnitude-aligned with R ``tram``'s scaling
    coefficient.  Without the 0.5, mltpy's γ would be half R's.

    The parameter vector is ``theta = [theta_b | beta | gamma]`` of length
    ``p + q_d + q_s``.

    Under ``dist.kind == "exponential"`` the fitted model has a support atom
    at the lower support end ``a`` with mass ``F(a|x) = 1 − e^{−h(a|x)}``
    wherever ``h(a|x) > 0`` (ADR 0005).  This function scores every exact
    observation with the continuous density ``log f(h_i) + log h'_i``, an
    exact ``y_i = a`` included; it does not use the atom mass ``log F(a|x_i)``.
    Such a row has probability zero under a continuous design, so this is
    documented rather than special-cased.  ``log f = −h`` is used on the whole
    real line (a smooth extension; scipy's ``logpdf`` is ``−inf`` for
    ``h < 0``).

    Parameters
    ----------
    y : NDArray[np.float64]
        Exact observations.
    theta : NDArray[np.float64]
        Concatenated parameter vector ``[theta_b | beta | gamma]``.
    basis : BernsteinBasis
        Polynomial basis object.
    X : NDArray[np.float64] | None
        Covariates.
    dist : DistOps, default=:data:`_NORM_OPS`
        Base distribution.
    weights : NDArray[np.float64] | None
        Per-observation weights of shape ``(len(y),)``. ``None`` = unit weights.
    offset : NDArray[np.float64] | None
        Per-observation offset of shape ``(len(y),)``. ``None`` = zero offset.
    scaling : NDArray[np.float64] | None
        Scaling-design matrix of shape ``(len(y), q_s)``.  ``None`` selects
        the shift-only path.

    Returns
    -------
    float
        Computed log-likelihood.
    """
    # Value-only delegation: the combined kernel skips gradient assembly when
    # ``want_grad=False``.  The scaled-baseline / exponential-extension maths
    # documented above is realised once, in :func:`_ll_and_grad_none`.
    ll, _ = _ll_and_grad_none(
        y,
        theta,
        basis,
        X,
        dist=dist,
        weights=weights,
        offset=offset,
        scaling=scaling,
        want_grad=False,
        point=point,
    )
    return ll


def _ll_right(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    groups: _Groups | None = None,
) -> np.float64:
    """Computes the log-likelihood for right-censored data.

    Formula
    -------
    ℓ = Σ_exact w_i [log f(h) + log h'] + Σ_censored w_i log S(h)
    where S(h) = 1 - F(h) is the survival function.

    When ``scaling`` is provided, ``h(y|x) = h_0(y)·exp(0.5·x_s·γ) + x_d·β``
    (ADR 0002).  This is the value-only entry point; the maths lives in
    :func:`_ll_and_grad_right`, which is called here with ``want_grad=False``.
    """
    ll, _ = _ll_and_grad_right(
        cd,
        theta,
        basis,
        X,
        dist=dist,
        weights=weights,
        offset=offset,
        scaling=scaling,
        want_grad=False,
        groups=groups,
    )
    return ll


def _ll_left(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    groups: _Groups | None = None,
) -> np.float64:
    """Computes the log-likelihood for left-censored data.

    Formula
    -------
    ℓ = Σ_exact w_i [log f(h) + log h'] + Σ_censored w_i log F(h)

    When ``scaling`` is provided, the scaled-baseline form of ADR 0002
    applies to both blocks.  This is the value-only entry point; the maths
    lives in :func:`_ll_and_grad_left`, called here with ``want_grad=False``.
    """
    ll, _ = _ll_and_grad_left(
        cd,
        theta,
        basis,
        X,
        dist=dist,
        weights=weights,
        offset=offset,
        scaling=scaling,
        want_grad=False,
        groups=groups,
    )
    return ll


def _ll_interval(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    groups: _Groups | None = None,
) -> np.float64:
    """ℓ = Σ w_i log(F(h(upper_i)) − F(h(lower_i)))  [+ exact terms if present].

    Scaled-baseline form (``scaling`` not ``None``): ``f_i = exp(0.5·x_s,i·γ)``
    is shared between the lower and upper endpoints of each interval (it does
    not depend on ``y``), so the same row-wise factor multiplies both
    ``h_0(lower)`` and ``h_0(upper)``.

    This is the value-only entry point; the maths (including the
    ``_log_diff_ndtr`` Taylor fallback and the right-/left-open sub-cases)
    lives in :func:`_ll_and_grad_interval`, called here with ``want_grad=False``.
    """
    ll, _ = _ll_and_grad_interval(
        cd,
        theta,
        basis,
        X,
        dist=dist,
        weights=weights,
        offset=offset,
        scaling=scaling,
        want_grad=False,
        groups=groups,
    )
    return ll


# ---------------------------------------------------------------------------
# Private combined LL + gradient helpers — one per censoring type.
# Used by negative_log_likelihood(gradient=True) so the optimiser pays for
# basis.evaluate / basis.derivative and the mask slicing once per iteration
# instead of twice.  Return (ll, grad_of_negative_ll).
# ---------------------------------------------------------------------------


def _ll_and_grad_none(
    y: NDArray[np.float64],
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    want_grad: bool = True,
    *,
    point: _Point | None = None,
) -> tuple[np.float64, NDArray[np.float64] | None]:
    """Combined ℓ and ∂(-ℓ)/∂θ for exact observations.

    When ``want_grad`` is ``False`` only the log-likelihood is computed and the
    second tuple element is ``None``; this is the path taken by the value-only
    entry point :func:`_ll_none`.  The scaled-path formulae are documented on
    :func:`_ll_none`. ``point`` holds the prepared rows of these inputs
    (:func:`_exact_point`); without it they are built here."""
    if point is None:
        point = _exact_point(y, X, weights, offset, scaling)
    return _ll_and_grad_exact(point, theta, basis, dist, want_grad)


def _ll_and_grad_exact(
    point: _Point,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    dist: DistOps,
    want_grad: bool,
) -> tuple[np.float64, NDArray[np.float64] | None]:
    """:func:`_ll_and_grad_none` on prepared exact rows (zero weights dropped)."""
    y = point.y
    rows = point.rows
    X, weights, offset, scaling = rows.X, rows.weights, rows.offset, rows.scaling
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)

    B, D = basis.evaluate_with_derivative(y)
    h0 = B @ theta_b
    hp0 = D @ theta_b
    if scaling is not None and gamma is not None:
        # f = exp(0.5 · X_s · γ) — see _ll_none for the 0.5 rationale.
        f = np.exp(0.5 * (scaling @ gamma))
        h_raw = h0 * f
        hp = hp0 * f
    else:
        f = None
        h_raw = h0
        hp = hp0
    h_raw = _shift(h_raw, X, beta)
    if offset is not None:
        h_raw = h_raw + offset
    h = h_raw
    _check_finite_result(h, "transformation h")

    with np.errstate(invalid="ignore", divide="ignore"):
        # Smooth analytical extension for exponential at h<0 — see _ll_none.
        log_pdf_h = _exact_logpdf(h, dist)
        if weights is not None:
            ll = np.dot(weights, log_pdf_h + np.log(hp))
        else:
            ll = np.sum(log_pdf_h) + np.sum(np.log(hp))
        if not want_grad:
            return ll, None
        ns = _exact_neg_score(h, dist)
        wns = ns if weights is None else weights * ns
        if f is not None:
            ihp0 = _inverse_hp(hp0, weights)
            grad_b = (B * f[:, None]).T @ wns - D.T @ ihp0
        else:
            ihp = _inverse_hp(hp, weights)
            grad_b = B.T @ wns - D.T @ ihp
    parts: list[NDArray[np.float64]] = [grad_b]
    if X is not None and beta is not None:
        parts.append(X.T @ wns)
    if scaling is not None and gamma is not None and f is not None:
        # f = exp(0.5 · X_s · γ) — factor 0.5 (see _ll_none).
        if weights is None:
            term = ns * h0 * f - 1.0
        else:
            term = weights * (ns * h0 * f - 1.0)
        parts.append(0.5 * (scaling.T @ term))
    grad: NDArray[np.float64] = grad_b if len(parts) == 1 else np.concatenate(parts)
    return ll, grad


def _ll_and_grad_right(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    want_grad: bool = True,
    *,
    groups: _Groups | None = None,
) -> tuple[np.float64, NDArray[np.float64] | None]:
    """Combined ℓ and ∂(-ℓ)/∂θ for right-censored data.

    With ``want_grad=False`` only ℓ is returned (gradient element ``None``);
    this is the value-only path used by :func:`_ll_right`."""
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
    ll = np.float64(0.0)
    grad = np.zeros(p + q_d + q_s, dtype=np.float64) if want_grad else None
    if groups is None:
        groups = _censored_groups(cd, CensoringType.RIGHT, X, weights, offset, scaling)

    if groups.exact is not None:
        ll_e, grad_e = _ll_and_grad_exact(groups.exact, theta, basis, dist, want_grad)
        ll += ll_e
        if grad is not None and grad_e is not None:
            grad += grad_e

    if groups.point is not None:
        y_c = groups.point.y
        X_c, w_c, o_c, S_c = groups.point.rows.arrays()
        h_c, B_c, h0_c, f_c = _eval_h_censored(
            y_c, basis, theta_b, X_c, beta, S_c, gamma, o_c
        )
        logsf_c = dist.logsf(h_c)
        if w_c is not None:
            ll += np.dot(w_c, logsf_c)
        else:
            ll += np.sum(logsf_c)
        if grad is not None and np.isfinite(ll):  # see _finish_censored_grad
            hazard = _tail_weight(h_c, dist, survival=True)
            whazard = hazard if w_c is None else w_c * hazard
            _add_grad_censored(grad, B_c, X_c, S_c, f_c, h0_c, whazard, p, q_d)

    return ll, _finish_censored_grad(ll, grad)


def _ll_and_grad_left(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    want_grad: bool = True,
    *,
    groups: _Groups | None = None,
) -> tuple[np.float64, NDArray[np.float64] | None]:
    """Combined ℓ and ∂(-ℓ)/∂θ for left-censored data.

    With ``want_grad=False`` only ℓ is returned (gradient element ``None``);
    this is the value-only path used by :func:`_ll_left`."""
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
    ll = np.float64(0.0)
    grad = np.zeros(p + q_d + q_s, dtype=np.float64) if want_grad else None
    if groups is None:
        groups = _censored_groups(cd, CensoringType.LEFT, X, weights, offset, scaling)

    if groups.exact is not None:
        ll_e, grad_e = _ll_and_grad_exact(groups.exact, theta, basis, dist, want_grad)
        ll += ll_e
        if grad is not None and grad_e is not None:
            grad += grad_e

    if groups.point is not None:
        y_c = groups.point.y
        X_c, w_c, o_c, S_c = groups.point.rows.arrays()
        h_c, B_c, h0_c, f_c = _eval_h_censored(
            y_c, basis, theta_b, X_c, beta, S_c, gamma, o_c
        )
        _logcdf = dist.logcdf
        log_Fc = _logcdf(h_c)
        if w_c is not None:
            ll += np.dot(w_c, log_Fc)
        else:
            ll += np.sum(log_Fc)
        if grad is not None and np.isfinite(ll):  # see _finish_censored_grad
            inv_mills = _tail_weight(h_c, dist, survival=False)
            winv = inv_mills if w_c is None else w_c * inv_mills
            _add_grad_censored(grad, B_c, X_c, S_c, f_c, h0_c, -winv, p, q_d)

    return ll, _finish_censored_grad(ll, grad)


def _ll_and_grad_interval(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    want_grad: bool = True,
    *,
    groups: _Groups | None = None,
) -> tuple[np.float64, NDArray[np.float64] | None]:
    """Combined ℓ and ∂(-ℓ)/∂θ for interval-censored data.

    With ``want_grad=False`` only ℓ is returned (gradient element ``None``);
    this is the value-only path used by :func:`_ll_interval`."""
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
    ll = np.float64(0.0)
    grad = np.zeros(p + q_d + q_s, dtype=np.float64) if want_grad else None
    if groups is None:
        groups = _censored_groups(
            cd, CensoringType.INTERVAL, X, weights, offset, scaling
        )

    if groups.exact is not None:
        ll_e, grad_e = _ll_and_grad_exact(groups.exact, theta, basis, dist, want_grad)
        ll += ll_e
        if grad is not None and grad_e is not None:
            grad += grad_e

    intervals = groups.interval
    if intervals is not None:
        if intervals.both is not None:
            pair = intervals.both
            X_b, ww_b, o_b, S_b = pair.rows.arrays()
            h_lo_b, B_lo_b, h0_lo_b, f_b = _eval_h_censored(
                pair.lower, basis, theta_b, X_b, beta, S_b, gamma, o_b
            )
            h_hi_b, B_hi_b, h0_hi_b, _ = _eval_h_censored(
                pair.upper, basis, theta_b, X_b, beta, S_b, gamma, o_b
            )
            log_p_b = _log_diff_ndtr(h_lo_b, h_hi_b, dist=dist)
            if ww_b is not None:
                ll += np.dot(ww_b, log_p_b)
            else:
                ll += np.sum(log_p_b)
            if grad is not None and np.isfinite(ll):  # see _finish_censored_grad
                rows, _ = _interval_derivatives(
                    h_lo_b,
                    h_hi_b,
                    B_lo_b,
                    B_hi_b,
                    X_b,
                    dist,
                    ww_b,
                    S_b,
                    f_b,
                    h0_lo_b,
                    h0_hi_b,
                    log_p=log_p_b,
                )
                grad -= rows.sum(axis=0)

        if intervals.only_hi is not None:
            X_o, ww_o, o_o, S_o = intervals.only_hi.rows.arrays()
            h_hi_o, B_hi_o, h0_hi_o, f_o = _eval_h_censored(
                intervals.only_hi.y, basis, theta_b, X_o, beta, S_o, gamma, o_o
            )
            _logcdf = dist.logcdf
            log_Fc = _logcdf(h_hi_o)
            if ww_o is not None:
                ll += np.dot(ww_o, log_Fc)
            else:
                ll += np.sum(log_Fc)
            if grad is not None and np.isfinite(ll):  # see _finish_censored_grad
                inv_mills = _tail_weight(h_hi_o, dist, survival=False)
                if ww_o is not None:
                    inv_mills = ww_o * inv_mills
                _add_grad_censored(
                    grad, B_hi_o, X_o, S_o, f_o, h0_hi_o, -inv_mills, p, q_d
                )

        if intervals.only_lo is not None:
            X_o, ww_o, o_o, S_o = intervals.only_lo.rows.arrays()
            h_lo_o, B_lo_o, h0_lo_o, f_o = _eval_h_censored(
                intervals.only_lo.y, basis, theta_b, X_o, beta, S_o, gamma, o_o
            )
            logsf_o = dist.logsf(h_lo_o)
            if ww_o is not None:
                ll += np.dot(ww_o, logsf_o)
            else:
                ll += np.sum(logsf_o)
            if grad is not None and np.isfinite(ll):  # see _finish_censored_grad
                hazard = _tail_weight(h_lo_o, dist, survival=True)
                if ww_o is not None:
                    hazard = ww_o * hazard
                _add_grad_censored(grad, B_lo_o, X_o, S_o, f_o, h0_lo_o, hazard, p, q_d)

    return ll, _finish_censored_grad(ll, grad)


# ---------------------------------------------------------------------------
# Private per-observation score functions — one per censoring type.
# Each returns an (n, p+q) matrix of gradients of the POSITIVE log-likelihood
# ℓ_i w.r.t. theta, with rows aligned to the input ordering.
# Row i is multiplied by weights[i] when weights is provided (estfun convention).
# ---------------------------------------------------------------------------


def _scores_none(
    y: NDArray[np.float64],
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Per-observation ∂ℓ/∂θ for exact observations, shape ``(n, p+q_d+q_s)``.

    With ``theta = [theta_b | beta | gamma]`` and
    ``f_i = exp(0.5 · X_s,i · γ)`` (ADR 0002, Decision 4)::

        ∂ℓ_i/∂θ_b = ψ(h_i) · B_i · f_i + B'_i / h_0'(y_i)
        ∂ℓ_i/∂β   = ψ(h_i) · x_d,i
        ∂ℓ_i/∂γ   = 0.5 · X_s,i · (ψ(h_i) · h_0(y_i) · f_i + 1)
    """
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)

    n = len(y)
    active = np.ones(n, dtype=bool) if weights is None else weights > 0
    if weights is not None:
        y = y[active]
        X, weights, offset, scaling = _slice_optional(
            active, X, weights, offset, scaling
        )
    B, D = basis.evaluate_with_derivative(y)
    h0 = B @ theta_b
    hp0 = D @ theta_b
    if scaling is not None and gamma is not None:
        f = np.exp(0.5 * (scaling @ gamma))
        h_raw = h0 * f
        hp = hp0 * f
    else:
        f = None
        h_raw = h0
        hp = hp0
    h_raw = _shift(h_raw, X, beta)
    if offset is not None:
        h_raw = h_raw + offset
    h = h_raw
    _check_finite_result(h, "transformation h")

    psi = -_neg_score(h, dist)  # ψ(h) = d log f / dh, shape (n,)
    # ∂ℓ_i/∂θ_b = ψ(h_i) · B_i · f_i + D_i / h_0'(y_i)
    if f is not None:
        scores_b = (B * f[:, None]) * psi[:, None] + D / hp0[:, None]
    else:
        scores_b = B * psi[:, None] + D / hp[:, None]

    scores = np.empty((len(B), p + q_d + q_s), dtype=np.float64)
    scores[:, :p] = scores_b
    if X is not None:
        # ∂ℓ_i/∂β = x_d,i · ψ(h_i)
        scores[:, p : p + q_d] = X * psi[:, None]
    if scaling is not None and f is not None:
        # ∂ℓ_i/∂γ = 0.5 · X_s,i · (ψ(h_i) · h_0(y_i) · f_i + 1)
        gamma_factor = 0.5 * (psi * h0 * f + 1.0)
        scores[:, p + q_d :] = scaling * gamma_factor[:, None]
    if weights is not None:
        scores *= weights[:, None]
    else:
        return scores
    out = np.zeros((n, p + q_d + q_s), dtype=np.float64)
    out[active] = scores
    return out


def _scores_right(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Per-observation ∂ℓ/∂θ for right-censored data, shape ``(n, p+q_d+q_s)``.

    Scaled-baseline form (``scaling is not None``): for censored rows at
    ``h_c = h_0(y_i)·f_i + X_d,i·β`` with ``f_i = exp(0.5 X_s,i γ)``::

        ∂ℓ_i/∂θ_b = -λ · f · B_i
        ∂ℓ_i/∂β   = -λ · X_d,i
        ∂ℓ_i/∂γ   = -λ · 0.5 · h_0(y_i) · f · X_s,i
    """
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    n = cd.n
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
    scores = np.zeros((n, p + q_d + q_s), dtype=np.float64)

    mask_e = _weighted_mask(cd.is_exact_mask, weights)
    if mask_e.any():
        y_e = cd.exact[mask_e]
        X_e, w_e, o_e, S_e = _slice_optional(mask_e, X, weights, offset, scaling)
        scores[mask_e] = _scores_none(
            y_e, theta, basis, X_e, dist=dist, weights=w_e, offset=o_e, scaling=S_e
        )

    mask_c = _weighted_mask(cd.is_right_censored_mask, weights)
    if mask_c.any():
        y_c = cd.lower[mask_c]
        X_c, w_c, o_c, S_c = _slice_optional(mask_c, X, weights, offset, scaling)
        h_c, B_c, h0_c, f_c = _eval_h_censored(
            y_c, basis, theta_b, X_c, beta, S_c, gamma, o_c
        )
        # ∂ℓ_i/∂h = -λ(h) = -f(h)/S(h)
        hazard = _tail_weight(h_c, dist, survival=True)
        if w_c is not None:
            hazard = w_c * hazard
        B_eff = B_c if f_c is None else B_c * f_c[:, None]
        scores[mask_c, :p] = -B_eff * hazard[:, None]
        if X_c is not None:
            scores[mask_c, p : p + q_d] = -X_c * hazard[:, None]
        if S_c is not None and f_c is not None:
            scores[mask_c, p + q_d :] = -S_c * (0.5 * h0_c * f_c * hazard)[:, None]

    return scores


def _scores_left(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Per-observation ∂ℓ/∂θ for left-censored data, shape ``(n, p+q_d+q_s)``.

    Scaled-baseline form: censored rows use ``∂ℓ_i/∂h = +µ`` (inverse Mills)
    chained through ``∂h/∂θ`` with the γ Jacobian ``0.5·h_0·f·X_s``.
    """
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    n = cd.n
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
    scores = np.zeros((n, p + q_d + q_s), dtype=np.float64)

    mask_e = _weighted_mask(cd.is_exact_mask, weights)
    if mask_e.any():
        y_e = cd.exact[mask_e]
        X_e, w_e, o_e, S_e = _slice_optional(mask_e, X, weights, offset, scaling)
        scores[mask_e] = _scores_none(
            y_e, theta, basis, X_e, dist=dist, weights=w_e, offset=o_e, scaling=S_e
        )

    mask_c = _weighted_mask(cd.is_left_censored_mask, weights)
    if mask_c.any():
        y_c = cd.upper[mask_c]
        X_c, w_c, o_c, S_c = _slice_optional(mask_c, X, weights, offset, scaling)
        h_c, B_c, h0_c, f_c = _eval_h_censored(
            y_c, basis, theta_b, X_c, beta, S_c, gamma, o_c
        )
        # ∂ℓ_i/∂h = µ(h) = f(h)/F(h)

        inv_mills = _tail_weight(h_c, dist, survival=False)
        if w_c is not None:
            inv_mills = w_c * inv_mills
        B_eff = B_c if f_c is None else B_c * f_c[:, None]
        scores[mask_c, :p] = B_eff * inv_mills[:, None]
        if X_c is not None:
            scores[mask_c, p : p + q_d] = X_c * inv_mills[:, None]
        if S_c is not None and f_c is not None:
            scores[mask_c, p + q_d :] = S_c * (0.5 * h0_c * f_c * inv_mills)[:, None]

    return scores


def _scores_interval(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Per-observation ∂ℓ/∂θ for interval-censored data, shape ``(n, p+q_d+q_s)``.

    Scaled-baseline form: for two-sided rows at ``[lo, hi]``::

        ∂ℓ_i/∂θ_b = f · (w_hi · B_hi - w_lo · B_lo)
        ∂ℓ_i/∂β   = (w_hi - w_lo) · X_d,i
        ∂ℓ_i/∂γ   = 0.5 · f · X_s,i · (w_hi · h_0(hi_i) - w_lo · h_0(lo_i))

    Right-open (``only_lo``) rows reduce to right-censored at ``lo``;
    left-open (``only_hi``) rows reduce to left-censored at ``hi``.
    """
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    n = cd.n
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
    scores = np.zeros((n, p + q_d + q_s), dtype=np.float64)

    mask_e = _weighted_mask(cd.is_exact_mask, weights)
    if mask_e.any():
        y_e = cd.exact[mask_e]
        X_e, w_e, o_e, S_e = _slice_optional(mask_e, X, weights, offset, scaling)
        scores[mask_e] = _scores_none(
            y_e, theta, basis, X_e, dist=dist, weights=w_e, offset=o_e, scaling=S_e
        )

    mask_c = _weighted_mask(~cd.is_exact_mask, weights)
    if mask_c.any():
        idx_c = np.flatnonzero(mask_c)
        lo = cd.lower[mask_c]
        hi = cd.upper[mask_c]
        X_c, w_c, o_c, S_c = _slice_optional(mask_c, X, weights, offset, scaling)
        fin_lo = np.isfinite(lo)
        fin_hi = np.isfinite(hi)
        both = fin_lo & fin_hi
        only_hi = ~fin_lo & fin_hi
        only_lo = fin_lo & ~fin_hi

        if both.any():
            rows = idx_c[both]
            X_b = X_c[both] if X_c is not None else None
            w_b = w_c[both] if w_c is not None else None
            o_b = o_c[both] if o_c is not None else None
            S_b = S_c[both] if S_c is not None else None
            h_lo_b, B_lo_b, h0_lo_b, f_b = _eval_h_censored(
                lo[both], basis, theta_b, X_b, beta, S_b, gamma, o_b
            )
            h_hi_b, B_hi_b, h0_hi_b, _ = _eval_h_censored(
                hi[both], basis, theta_b, X_b, beta, S_b, gamma, o_b
            )
            scores[rows], _ = _interval_derivatives(
                h_lo_b,
                h_hi_b,
                B_lo_b,
                B_hi_b,
                X_b,
                dist,
                w_b,
                S_b,
                f_b,
                h0_lo_b,
                h0_hi_b,
            )

        if only_hi.any():
            rows = idx_c[only_hi]
            X_o = X_c[only_hi] if X_c is not None else None
            w_o = w_c[only_hi] if w_c is not None else None
            o_o = o_c[only_hi] if o_c is not None else None
            S_o = S_c[only_hi] if S_c is not None else None
            h_hi_o, B_hi_o, h0_hi_o, f_o = _eval_h_censored(
                hi[only_hi], basis, theta_b, X_o, beta, S_o, gamma, o_o
            )

            inv_mills = _tail_weight(h_hi_o, dist, survival=False)
            if w_o is not None:
                inv_mills = w_o * inv_mills
            B_eff = B_hi_o if f_o is None else B_hi_o * f_o[:, None]
            scores[rows, :p] = B_eff * inv_mills[:, None]
            if X_o is not None:
                scores[rows, p : p + q_d] = X_o * inv_mills[:, None]
            if S_o is not None and f_o is not None:
                scores[rows, p + q_d :] = (
                    S_o * (0.5 * h0_hi_o * f_o * inv_mills)[:, None]
                )

        if only_lo.any():
            rows = idx_c[only_lo]
            X_o = X_c[only_lo] if X_c is not None else None
            w_o = w_c[only_lo] if w_c is not None else None
            o_o = o_c[only_lo] if o_c is not None else None
            S_o = S_c[only_lo] if S_c is not None else None
            h_lo_o, B_lo_o, h0_lo_o, f_o = _eval_h_censored(
                lo[only_lo], basis, theta_b, X_o, beta, S_o, gamma, o_o
            )
            hazard = _tail_weight(h_lo_o, dist, survival=True)
            if w_o is not None:
                hazard = w_o * hazard
            B_eff = B_lo_o if f_o is None else B_lo_o * f_o[:, None]
            scores[rows, :p] = -B_eff * hazard[:, None]
            if X_o is not None:
                scores[rows, p : p + q_d] = -X_o * hazard[:, None]
            if S_o is not None and f_o is not None:
                scores[rows, p + q_d :] = -S_o * (0.5 * h0_lo_o * f_o * hazard)[:, None]

    return scores


# ---------------------------------------------------------------------------
# Private Hessian functions — one per censoring type.
# Each returns the (p+q, p+q) Hessian of the NEGATIVE log-likelihood.
# ---------------------------------------------------------------------------


def _assemble_hessian(
    B: NDArray[np.float64],
    w: NDArray[np.float64],
    X: NDArray[np.float64] | None,
    p: int,
    q: int,
) -> NDArray[np.float64]:
    """Assemble ``[B, X]^T · diag(w) · [B, X]`` block structure.

    Reused for every censoring type's shared-h chain-rule term: a diagonal
    weight ``w`` (shape ``(n_group,)``) times the outer product of the same
    design row on both sides.  Returns a ``(p+q, p+q)`` symmetric block.
    """
    Bw = B * w[:, None]
    H = np.zeros((p + q, p + q), dtype=np.float64)
    H[:p, :p] = Bw.T @ B
    if X is not None and q > 0:
        Xw = X * w[:, None]
        H_bx = Bw.T @ X
        H[:p, p:] = H_bx
        H[p:, :p] = H_bx.T
        H[p:, p:] = Xw.T @ X
    return H


def _hess_none(
    y: NDArray[np.float64],
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    point: _Point | None = None,
) -> NDArray[np.float64]:
    """Hessian of -ℓ for exact observations, shape ``(p+q_d+q_s, p+q_d+q_s)``.

    ``point`` holds the prepared rows of these inputs (:func:`_exact_point`);
    without it they are built here.

    Shift-only per-observation contribution to ``∂²(-ℓ)/∂θ∂θ'``::

        [θ_b θ_b]:  -ψ'(h) · B_i B_i' + (D_i D_i') / (h'_i)²
        [θ_b β  ]:  -ψ'(h) · B_i x_d,i'
        [β   β  ]:  -ψ'(h) · x_d,i x_d,i'

    Scaled path (``scaling is not None``; ADR 0002, Decision 4).  With
    ``f_i = exp(0.5 · X_s,i · γ)``, ``B̃_i = f_i · B_i`` and
    ``m_i := w_chain_i · h_0(y_i) · f_i − ψ(h_i)``, the additional/modified
    blocks are::

        [θ_b θ_b]:  w_chain · B̃_i B̃_i' + (D_i D_i')/(h_0')²   (f cancels in h')
        [θ_b β  ]:  w_chain · B̃_i x_d,i'
        [θ_b γ  ]:  0.5 · f_i · m_i · B_i X_s,i'
        [β   γ  ]:  0.5 · w_chain · h_0 · f · X_d,i X_s,i'
        [γ   γ  ]:  0.25 · h_0 · f · m_i · X_s,i X_s,i'

    where ``w_chain := -ψ'(h)`` and ``ψ(h) = d log f_Z / dh``.  The two
    terms inside ``m_i`` come from chain-ruling ``-ψ'·(∂h/∂θ)(∂h/∂θ)'``
    and ``-ψ·∂²h/∂θ∂θ'`` (the latter is non-zero only for the γ blocks
    because ``h`` is non-linear in γ).
    """
    if point is None:
        point = _exact_point(y, X, weights, offset, scaling)
    return _hess_exact(point, theta, basis, dist)


def _hess_exact(
    point: _Point,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    dist: DistOps,
) -> NDArray[np.float64]:
    """:func:`_hess_none` on prepared exact rows (zero weights dropped)."""
    y = point.y
    rows = point.rows
    X, weights, offset, scaling = rows.X, rows.weights, rows.offset, rows.scaling
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)

    B, D = basis.evaluate_with_derivative(y)
    h0 = B @ theta_b
    hp0 = D @ theta_b
    if scaling is not None and gamma is not None:
        f = np.exp(0.5 * (scaling @ gamma))
        h_raw = h0 * f
    else:
        f = None
        h_raw = h0
    h_raw = _shift(h_raw, X, beta)
    if offset is not None:
        h_raw = h_raw + offset
    h = h_raw
    _check_finite_result(h, "transformation h")

    w_chain = -_d2_logpdf(h, dist)  # -ψ'(h), ≥ 0 for log-concave f
    if weights is not None:
        w_chain = weights * w_chain

    # θ_b / β block: use B̃ = f · B (or B if shift-only) for the chain-rule
    # outer product term.  The ``-log h'`` curvature term lives on (θ_b, θ_b)
    # and uses h_0' (the ``0.5·X_s·γ`` piece of log h' is linear in γ → 0).
    B_chain = B if f is None else B * f[:, None]
    H_shift = _assemble_hessian(B_chain, w_chain, X, p, q_d)
    inv_hp2 = 1.0 / (hp0 * hp0)
    if weights is not None:
        inv_hp2 = weights * inv_hp2
    Dw = D * inv_hp2[:, None]
    H_shift[:p, :p] += Dw.T @ D

    if scaling is None or f is None:
        return H_shift

    H = np.zeros((p + q_d + q_s, p + q_d + q_s), dtype=np.float64)
    H[: p + q_d, : p + q_d] = H_shift
    # γ blocks.  ∂NLL_exact/∂h = -ψ (already weighted via psi_w below).
    psi = -_exact_neg_score(h, dist)
    psi_w = psi if weights is None else weights * psi
    _add_scaled_gamma_blocks_h(H, B, X, scaling, f, h0, w_chain, -psi_w, p, q_d, q_s)
    return H


def _hess_right(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    groups: _Groups | None = None,
) -> NDArray[np.float64]:
    """Hessian of -ℓ for right-censored data, shape ``(p+q_d+q_s, p+q_d+q_s)``.

    Exact rows contribute via :func:`_hess_none`.  Right-censored rows at
    lower bound ``h_l`` contribute ``λ(h)·(ψ(h) + λ(h))`` on the shared
    ``[B, x]`` design (with ``B̃ = f·B`` under scaling), where ``λ = f/S``
    is the hazard.  Scaled γ blocks use ``∂NLL/∂h = +λ`` as the bias
    coefficient via :func:`_add_scaled_gamma_blocks_h`.
    """
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
    H = np.zeros((p + q_d + q_s, p + q_d + q_s), dtype=np.float64)
    if groups is None:
        groups = _censored_groups(cd, CensoringType.RIGHT, X, weights, offset, scaling)

    if groups.exact is not None:
        H += _hess_exact(groups.exact, theta, basis, dist)

    if groups.point is not None:
        y_c = groups.point.y
        X_c, w_c, o_c, S_c = groups.point.rows.arrays()
        h_c, B_c, h0_c, f_c = _eval_h_censored(
            y_c, basis, theta_b, X_c, beta, S_c, gamma, o_c
        )
        lam = _tail_weight(h_c, dist, survival=True)

        w_chain = _tail_curvature(h_c, dist, lam, survival=True)
        if w_c is not None:
            w_chain = w_c * w_chain
            lam_w = w_c * lam
        else:
            lam_w = lam
        B_eff = B_c if f_c is None else B_c * f_c[:, None]
        H[: p + q_d, : p + q_d] += _assemble_hessian(B_eff, w_chain, X_c, p, q_d)
        if S_c is not None and f_c is not None:
            _add_scaled_gamma_blocks_h(
                H, B_c, X_c, S_c, f_c, h0_c, w_chain, lam_w, p, q_d, q_s
            )

    return H


def _hess_left(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    groups: _Groups | None = None,
) -> NDArray[np.float64]:
    """Hessian of -ℓ for left-censored data, shape ``(p+q_d+q_s, p+q_d+q_s)``.

    Left-censored rows at upper bound ``h_u`` contribute
    ``µ(h)·(µ(h) - ψ(h))`` (chain kernel) where ``µ = f/F`` is the inverse
    Mills ratio.  Under scaling, ``∂NLL/∂h = -µ`` feeds the γ-block bias
    term through :func:`_add_scaled_gamma_blocks_h`.
    """
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
    H = np.zeros((p + q_d + q_s, p + q_d + q_s), dtype=np.float64)
    if groups is None:
        groups = _censored_groups(cd, CensoringType.LEFT, X, weights, offset, scaling)

    if groups.exact is not None:
        H += _hess_exact(groups.exact, theta, basis, dist)

    if groups.point is not None:
        y_c = groups.point.y
        X_c, w_c, o_c, S_c = groups.point.rows.arrays()
        h_c, B_c, h0_c, f_c = _eval_h_censored(
            y_c, basis, theta_b, X_c, beta, S_c, gamma, o_c
        )

        mu = _tail_weight(h_c, dist, survival=False)

        w_chain = _tail_curvature(h_c, dist, mu, survival=False)
        if w_c is not None:
            w_chain = w_c * w_chain
            mu_w = w_c * mu
        else:
            mu_w = mu
        B_eff = B_c if f_c is None else B_c * f_c[:, None]
        H[: p + q_d, : p + q_d] += _assemble_hessian(B_eff, w_chain, X_c, p, q_d)
        if S_c is not None and f_c is not None:
            # ∂NLL_left/∂h = -µ  (since NLL = -log F)
            _add_scaled_gamma_blocks_h(
                H, B_c, X_c, S_c, f_c, h0_c, w_chain, -mu_w, p, q_d, q_s
            )

    return H


def _hess_interval(
    cd: CensoredData,
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    groups: _Groups | None = None,
) -> NDArray[np.float64]:
    """Hessian of -ℓ for interval-censored data, shape ``(p+q_d+q_s, p+q_d+q_s)``.

    For each interval ``[h_l, h_u]`` with ``p = F(h_u) - F(h_l)``,
    ``w_lo = f(h_l)/p``, ``w_hi = f(h_u)/p``, the 2x2 Hessian of
    ``log p`` w.r.t. ``(h_l, h_u)`` has entries::

        ∂²/∂h_l² = -ψ(h_l) w_lo - w_lo²
        ∂²/∂h_u² =  ψ(h_u) w_hi - w_hi²
        ∂²/∂h_l ∂h_u = w_hi · w_lo

    Chained through the Jacobian
    ``∂(h_l, h_u)/∂(θ_b, β, γ) = [[f·B_lo, X_d, 0.5·h_0(lo)·f·X_s],
    [f·B_hi, X_d, 0.5·h_0(hi)·f·X_s]]`` and negated for NLL.  The bias
    correction ``b_lo·∂²h_lo + b_hi·∂²h_hi`` with NLL gradients
    ``b_lo = +w_lo`` and ``b_hi = -w_hi`` contributes to the γ blocks
    (``∂²h/∂θ_b∂γ`` and ``∂²h/∂γ²`` are non-zero) and is added inline.
    The midpoint branch instead differentiates log f(mid) + log(width);
    _interval_derivatives contracts both branches in location/width coordinates
    to retain common-shift curvature. Right-open / left-open sub-cases reduce
    to right / left censoring at the finite endpoint.
    """
    p = basis.order + 1
    q_d = X.shape[1] if X is not None else 0
    q_s = scaling.shape[1] if scaling is not None else 0
    theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
    H = np.zeros((p + q_d + q_s, p + q_d + q_s), dtype=np.float64)
    if groups is None:
        groups = _censored_groups(
            cd, CensoringType.INTERVAL, X, weights, offset, scaling
        )

    if groups.exact is not None:
        H += _hess_exact(groups.exact, theta, basis, dist)

    intervals = groups.interval
    if intervals is not None:
        if intervals.both is not None:
            pair = intervals.both
            X_b, w_b, o_b, S_b = pair.rows.arrays()
            h_lo_b, B_lo_b, h0_lo_b, f_b = _eval_h_censored(
                pair.lower, basis, theta_b, X_b, beta, S_b, gamma, o_b
            )
            h_hi_b, B_hi_b, h0_hi_b, _ = _eval_h_censored(
                pair.upper, basis, theta_b, X_b, beta, S_b, gamma, o_b
            )
            _, block = _interval_derivatives(
                h_lo_b,
                h_hi_b,
                B_lo_b,
                B_hi_b,
                X_b,
                dist,
                w_b,
                S_b,
                f_b,
                h0_lo_b,
                h0_hi_b,
                want_hessian=True,
            )
            if block is not None:
                H -= block

        if intervals.only_hi is not None:
            # Left-open: same Hessian form as _hess_left at h_hi.
            X_o, w_o, o_o, S_o = intervals.only_hi.rows.arrays()
            h_hi_o, B_hi_o, h0_hi_o, f_o = _eval_h_censored(
                intervals.only_hi.y, basis, theta_b, X_o, beta, S_o, gamma, o_o
            )

            mu = _tail_weight(h_hi_o, dist, survival=False)

            w_chain = _tail_curvature(h_hi_o, dist, mu, survival=False)
            if w_o is not None:
                w_chain = w_o * w_chain
                mu_w = w_o * mu
            else:
                mu_w = mu
            B_eff = B_hi_o if f_o is None else B_hi_o * f_o[:, None]
            H[: p + q_d, : p + q_d] += _assemble_hessian(B_eff, w_chain, X_o, p, q_d)
            if S_o is not None and f_o is not None:
                _add_scaled_gamma_blocks_h(
                    H, B_hi_o, X_o, S_o, f_o, h0_hi_o, w_chain, -mu_w, p, q_d, q_s
                )

        if intervals.only_lo is not None:
            # Right-open: same Hessian form as _hess_right at h_lo.
            X_o, w_o, o_o, S_o = intervals.only_lo.rows.arrays()
            h_lo_o, B_lo_o, h0_lo_o, f_o = _eval_h_censored(
                intervals.only_lo.y, basis, theta_b, X_o, beta, S_o, gamma, o_o
            )
            lam = _tail_weight(h_lo_o, dist, survival=True)

            w_chain = _tail_curvature(h_lo_o, dist, lam, survival=True)
            if w_o is not None:
                w_chain = w_o * w_chain
                lam_w = w_o * lam
            else:
                lam_w = lam
            B_eff = B_lo_o if f_o is None else B_lo_o * f_o[:, None]
            H[: p + q_d, : p + q_d] += _assemble_hessian(B_eff, w_chain, X_o, p, q_d)
            if S_o is not None and f_o is not None:
                _add_scaled_gamma_blocks_h(
                    H, B_lo_o, X_o, S_o, f_o, h0_lo_o, w_chain, lam_w, p, q_d, q_s
                )

    return H


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _InteractionDesign:
    """θ-independent dense Kronecker designs of one interaction-model fit.

    For ``y`` of length ``n`` and an :class:`~mltpy.basis.InteractionBasis`
    with ``p`` y-basis and ``q`` x-basis functions:

    * ``design[i]   = a(y_i)  ⊗ b(x_i)``  — shape ``(n, p·q)``, so that
      ``design @ vec_C(Θ)`` is the baseline transformation ``g(y_i | x_i)``;
    * ``d_design[i] = a'(y_i) ⊗ b(x_i)`` — shape ``(n, p·q)``, so that
      ``d_design @ vec_C(Θ)`` is ``∂g/∂y`` at ``(y_i, x_i)``.

    Neither depends on θ.  The interaction likelihood kernels take this object
    instead of ``(y, basis, X)`` so that an optimiser can build both matrices
    once per fit (:meth:`build`) and reuse them for every objective, gradient
    and Hessian evaluation (issue #147), rather than
    rebuilding ``2·n·p·q`` floats per evaluation.  The one-shot public entry
    points (:func:`log_likelihood`, :func:`hessian`, :func:`score_matrix`)
    build one per call.  Holders should drop it when the fit ends; it is never
    stored on a fitted model.

    With weights, zero-weight rows retain zero-filled buffers without
    evaluating their basis derivatives.
    """

    design: NDArray[np.float64]
    d_design: NDArray[np.float64]

    @classmethod
    def build(
        cls,
        basis: InteractionBasis,
        y: NDArray[np.float64] | CensoredData,
        X: NDArray[np.float64],
        weights: NDArray[np.float64] | None = None,
    ) -> _InteractionDesign:
        """Evaluate ``a(y) ⊗ b(x)`` and ``a'(y) ⊗ b(x)`` for exact data.

        ``y`` is a plain response array or a :class:`CensoredData` whose
        ``exact`` column is used (the interaction path is exact-data only).
        """
        y_arr = (
            np.asarray(y, dtype=float).ravel() if isinstance(y, np.ndarray) else y.exact
        )
        if weights is not None and np.any(weights == 0):
            _validate_likelihood_input(basis, y, X, weights, None, CensoringType.NONE)
            active = weights > 0
            design, d_design = basis.evaluate_with_derivative(y_arr[active], X[active])
            full_design = np.zeros((len(y_arr), design.shape[1]), dtype=np.float64)
            full_derivative = np.zeros_like(full_design)
            full_design[active], full_derivative[active] = design, d_design
            return cls(design=full_design, d_design=full_derivative)
        design, d_design = basis.evaluate_with_derivative(y_arr, X)  # (n, p*q)
        return cls(design=design, d_design=d_design)


def _ll_interaction_none(
    kron: _InteractionDesign,
    theta: NDArray[np.float64],
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> np.float64:
    """Log-likelihood for exact data with an InteractionBasis.

    On the scaled-interaction path (``scaling is not None``) the parameter
    vector is ``theta = [vec_C(Θ) | γ]`` and the transformation is
    ``h(y|x,x_s) = ([a(y)⊗b(x)]ᵀ vec(Θ)) · exp(0.5·x_s·γ)`` (ADR 0003).
    """
    design, d_design = kron.design, kron.d_design  # (n, p*q)
    if weights is not None and np.any(weights == 0):
        active = weights > 0
        design, d_design = design[active], d_design[active]
        _, weights, offset, scaling = _slice_optional(
            active, None, weights, offset, scaling
        )
    theta_T, f = _interaction_baseline_factor(theta, design.shape[1], scaling)
    g = design @ theta_T
    gp = d_design @ theta_T
    if f is not None:
        h_raw = g * f
        hp = gp * f
    else:
        h_raw = g
        hp = gp
    if offset is not None:
        h_raw = h_raw + offset
    h = h_raw
    _check_finite_result(h, "transformation h")

    with np.errstate(invalid="ignore", divide="ignore"):
        log_pdf_h = _exact_logpdf(h, dist)
        per_obs = log_pdf_h + np.log(hp)
        if weights is not None:
            return np.float64(np.dot(weights, per_obs))
        return np.float64(np.sum(per_obs))


def _interaction_baseline_factor(
    theta: NDArray[np.float64],
    pq: int,
    scaling: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Split ``theta = [vec_C(Θ) | γ]`` and build the scale factor ``f``.

    Returns ``(theta_T, f)`` where ``theta_T`` is the leading ``p·q`` block
    (``vec_C(Θ)``) and ``f = exp(0.5·x_s·γ)`` (shape ``(n,)``) — or ``None``
    on the unscaled path, in which case ``theta_T`` is ``theta`` unchanged.
    The 0.5-in-exponent convention mirrors ADR 0003 Decision 2 / the
    shift-scaling path (see :func:`_ll_none`).
    """
    if scaling is None:
        return theta, None
    theta_T = theta[:pq]
    gamma = theta[pq:]
    f = np.exp(0.5 * (scaling @ gamma))
    return theta_T, f


def _ll_and_grad_interaction_none(
    kron: _InteractionDesign,
    theta: NDArray[np.float64],
    dist: DistOps = _NORM_OPS,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> tuple[np.float64, NDArray[np.float64]]:
    """Combined ℓ and ∂(-ℓ)/∂θ for exact data with InteractionBasis.

    On the scaled path ``theta = [vec_C(Θ) | γ]``; the ``vec(Θ)`` gradient is
    the unscaled-interaction gradient with each ``design`` row scaled by
    ``f = exp(0.5·x_s·γ)`` (the ``d_design`` term is unaffected because ``f``
    cancels in ``∂log(hp)/∂Θ``), and the ``γ`` block is
    ``0.5·X_sᵀ(w·(ns·g·f − 1))`` — the same form as the shift-scaling path
    (see :func:`_ll_and_grad_none`).
    """
    design, d_design = kron.design, kron.d_design  # (n, p*q)
    if weights is not None and np.any(weights == 0):
        active = weights > 0
        design, d_design = design[active], d_design[active]
        _, weights, offset, scaling = _slice_optional(
            active, None, weights, offset, scaling
        )
    theta_T, f = _interaction_baseline_factor(theta, design.shape[1], scaling)
    g = design @ theta_T
    gp = d_design @ theta_T
    if f is not None:
        h_raw = g * f
        hp = gp * f
    else:
        h_raw = g
        hp = gp
    if offset is not None:
        h_raw = h_raw + offset
    h = h_raw
    _check_finite_result(h, "transformation h")

    ns = _exact_neg_score(h, dist)
    wns = ns if weights is None else weights * ns
    # The d_design (log-Jacobian) term uses the *unscaled* gp because the
    # scale factor f cancels in ∂log(hp)/∂Θ = d_design / gp.
    ihp0 = _inverse_hp(gp, weights)

    with np.errstate(invalid="ignore", divide="ignore"):
        log_pdf_h = _exact_logpdf(h, dist)
        if weights is not None:
            ll = np.float64(np.dot(weights, log_pdf_h + np.log(hp)))
        else:
            ll = np.float64(np.sum(log_pdf_h) + np.sum(np.log(hp)))
        if f is not None:
            grad_T = (design * f[:, None]).T @ wns - d_design.T @ ihp0
        else:
            grad_T = design.T @ wns - d_design.T @ ihp0

    if f is None or scaling is None:
        return ll, grad_T
    term = ns * g * f - 1.0
    if weights is not None:
        term = weights * term
    grad_g = 0.5 * (scaling.T @ term)
    grad = np.concatenate([grad_T, grad_g])
    return ll, grad


def _interaction_nll(
    kron: _InteractionDesign,
    theta: NDArray[np.float64],
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> float:
    """Interaction-model NLL ``-ℓ(θ)`` on prebuilt designs.

    Raises
    ------
    InfeasibleParameterError
        If ``ℓ(θ)`` is non-finite (e.g. ``∂h/∂y ≤ 0`` at a data point).
    """
    result = _ll_interaction_none(
        kron, theta, dist=dist, weights=weights, offset=offset, scaling=scaling
    )
    _check_finite_ll(result)
    return float(-result)


def _interaction_nll_and_grad(
    kron: _InteractionDesign,
    theta: NDArray[np.float64],
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """Interaction-model ``(-ℓ(θ), ∂(-ℓ)/∂θ)`` on prebuilt designs.

    Raises
    ------
    InfeasibleParameterError
        If ``ℓ(θ)`` is non-finite.
    """
    ll_i, grad_i = _ll_and_grad_interaction_none(
        kron, theta, dist=dist, weights=weights, offset=offset, scaling=scaling
    )
    _check_finite_ll(ll_i)
    _check_finite_result(grad_i, "negative_log_likelihood(gradient=True)")
    return float(-ll_i), grad_i


def _design_rows(
    design: _CensoredDesign | None,
    y: NDArray[np.float64] | CensoredData,
    censoring: CensoringType,
    X: NDArray[np.float64] | None,
    weights: NDArray[np.float64] | None,
    offset: NDArray[np.float64] | None,
    scaling: NDArray[np.float64] | None,
) -> tuple[_Groups | None, _Point | None, _TruncRows | None]:
    """A design's groups, exact rows (exact path) and truncation rows.

    All ``None`` without a design: the kernels then build their own rows.
    """
    if design is None:
        return None, None, None
    design.check(y, censoring, X, weights, offset, scaling)
    groups = design.groups
    exact_path = isinstance(y, np.ndarray) or censoring is CensoringType.NONE
    point = groups.exact_rows() if exact_path else None
    return groups, point, design.truncation


def _log_likelihood_from_dist(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    censoring: CensoringType,
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    design: _CensoredDesign | None = None,
) -> float:
    """Internal log-likelihood evaluator for a pre-resolved base distribution.

    ``scaling`` is honoured on the exact / ``CensoringType.NONE`` branch of
    both the shift path (issue #70 tracer slice) and the interaction-basis
    path (``theta = [vec_C(Θ) | γ]``, ADR 0003 / issue #103).

    ``design``, a fit's :class:`_CensoredDesign` for these very inputs,
    supplies the shift path's prepared rows (#220).
    """
    _validate_likelihood_input(basis, y, X, weights, scaling, censoring)
    if isinstance(basis, InteractionBasis):
        if X is None:
            raise ValueError(
                "InteractionBasis requires X to be provided for likelihood evaluation."
            )
        result = _ll_interaction_none(
            _InteractionDesign.build(basis, y, X, weights),
            theta,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
        )
        _check_finite_ll(result)
        return float(result)

    groups, point, trunc_rows = _design_rows(
        design, y, censoring, X, weights, offset, scaling
    )
    if isinstance(y, np.ndarray):
        y_arr = np.asarray(y, dtype=float).ravel()
        result = _ll_none(
            y_arr,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            point=point,
        )
    else:
        if censoring is CensoringType.NONE:
            result = _ll_none(
                y.exact,
                theta,
                basis,
                X,
                dist=dist,
                weights=weights,
                offset=offset,
                scaling=scaling,
                point=point,
            )
        elif censoring is CensoringType.RIGHT:
            result = _ll_right(
                y,
                theta,
                basis,
                X,
                dist=dist,
                weights=weights,
                offset=offset,
                scaling=scaling,
                groups=groups,
            )
        elif censoring is CensoringType.LEFT:
            result = _ll_left(
                y,
                theta,
                basis,
                X,
                dist=dist,
                weights=weights,
                offset=offset,
                scaling=scaling,
                groups=groups,
            )
        else:  # INTERVAL
            result = _ll_interval(
                y,
                theta,
                basis,
                X,
                dist=dist,
                weights=weights,
                offset=offset,
                scaling=scaling,
                groups=groups,
            )

        if _has_truncation(y):
            ctx = _build_truncation_context(
                y, theta, basis, X, offset, weights, rows=trunc_rows
            )
            result = result + _truncation_ll(ctx, dist, weights)

    _check_finite_ll(result)
    return float(result)


def _negative_log_likelihood_from_dist(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    censoring: CensoringType,
    gradient: bool,
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    *,
    design: _CensoredDesign | None = None,
) -> float | tuple[float, NDArray[np.float64]]:
    """Internal NLL evaluator for a pre-resolved base distribution.

    ``scaling`` is honoured on the exact / ``CensoringType.NONE`` branch of
    both the shift path (issue #70 tracer slice) and the interaction-basis
    path (``theta = [vec_C(Θ) | γ]``, ADR 0003 / issue #103).

    ``design``, a fit's :class:`_CensoredDesign` for these very inputs,
    supplies the shift path's prepared rows (#220).
    """
    _validate_likelihood_input(basis, y, X, weights, scaling, censoring)
    if isinstance(basis, InteractionBasis):
        if X is None:
            raise ValueError(
                "InteractionBasis requires X to be provided for likelihood evaluation."
            )
        kron = _InteractionDesign.build(basis, y, X, weights)
        if not gradient:
            return _interaction_nll(
                kron, theta, dist, weights=weights, offset=offset, scaling=scaling
            )
        return _interaction_nll_and_grad(
            kron, theta, dist, weights=weights, offset=offset, scaling=scaling
        )

    if not gradient:
        return -_log_likelihood_from_dist(
            theta,
            basis,
            y,
            X,
            censoring,
            dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            design=design,
        )

    groups, point, trunc_rows = _design_rows(
        design, y, censoring, X, weights, offset, scaling
    )
    # Single pass: share basis.evaluate / basis.derivative and mask slicing
    # between the log-likelihood and its gradient.
    if isinstance(y, np.ndarray):
        y_arr = np.asarray(y, dtype=float).ravel()
        ll, grad = _ll_and_grad_none(
            y_arr,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            point=point,
        )
    elif censoring is CensoringType.NONE:
        ll, grad = _ll_and_grad_none(
            y.exact,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            point=point,
        )
    elif censoring is CensoringType.RIGHT:
        ll, grad = _ll_and_grad_right(
            y,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            groups=groups,
        )
    elif censoring is CensoringType.LEFT:
        ll, grad = _ll_and_grad_left(
            y,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            groups=groups,
        )
    else:
        ll, grad = _ll_and_grad_interval(
            y,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            groups=groups,
        )

    if grad is None:  # internal invariant: gradient requested above (want_grad=True)
        raise RuntimeError(
            "internal error: combined kernel returned no gradient on the "
            "gradient=True path."
        )

    if isinstance(y, CensoredData) and _has_truncation(y):
        p = basis.order + 1
        q = X.shape[1] if X is not None else 0
        ctx = _build_truncation_context(
            y, theta, basis, X, offset, weights, rows=trunc_rows
        )
        ll = ll + _truncation_ll(ctx, dist, weights)
        grad = grad + _truncation_grad_nll(ctx, dist, p, q)

    _check_finite_ll(ll)
    _check_finite_result(grad, "negative_log_likelihood(gradient=True)")

    return float(-ll), grad


def log_likelihood(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None = None,
    censoring: CensoringType = CensoringType.NONE,
    base_distribution: BaseDistribution = "normal",
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> float:
    """Log-likelihood of a conditional transformation model.

    Parameters
    ----------
    theta:
        Parameter vector.  First ``basis.order + 1`` entries are Bernstein
        coefficients (must be non-decreasing for a valid model).  Remaining
        entries are regression coefficients beta (only if X is given).
    basis:
        ``BernsteinBasis`` instance defining the transformation.
    y:
        Observations.  If ``NDArray``, treated as exact (ignores ``censoring``).
        If ``CensoredData``, the censoring type must be specified via
        ``censoring``.
    X:
        Covariate matrix of shape (n, q), or None for no regression.
    censoring:
        Censoring regime.  Only used when ``y`` is a ``CensoredData`` object.
    base_distribution:
        One of ``"normal"`` (default), ``"logistic"``, ``"min_extreme_value"``,
        ``"max_extreme_value"``, ``"exponential"``, ``"laplace"``, or
        ``"cauchy"``.  Selects the target distribution Z such that
        h(Y|X) ~ Z.
    weights:
        Per-observation weights of shape ``(n,)``.  Non-negative, finite.
        ``None`` is equivalent to unit weights.
    offset:
        Per-observation fixed linear predictor added to ``h(y|x)`` before
        distribution calls.  Shape ``(n,)``, finite.  Not optimised.
        ``None`` is equivalent to zero offset.

    Returns
    -------
    float  (log-likelihood value)

    Raises
    ------
    InfeasibleParameterError
        If the result is ``-inf`` or ``NaN``.
    ValueError
        From :func:`_get_dist` if ``base_distribution`` is not supported, or
        from :func:`_validate_weights_offset` if ``weights``/``offset`` are
        invalid.
    """
    dist = _get_dist(base_distribution)
    n = y.n if isinstance(y, CensoredData) else len(np.asarray(y).ravel())
    weights, offset = _validate_weights_offset(weights, offset, n)
    return _log_likelihood_from_dist(
        theta,
        basis,
        y,
        X,
        censoring,
        dist,
        weights=weights,
        offset=offset,
        scaling=scaling,
    )


def negative_log_likelihood(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None = None,
    censoring: CensoringType = CensoringType.NONE,
    gradient: bool = False,
    base_distribution: BaseDistribution = "normal",
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> float | tuple[float, NDArray[np.float64]]:
    """Negative log-likelihood (objective for minimisation) with optional gradient.

    Parameters
    ----------
    theta, basis, y, X, censoring:
        Same as :func:`log_likelihood`.
    gradient:
        If ``True``, return a ``(nll, grad)`` tuple where ``grad`` is the
        analytical gradient of the *negative* log-likelihood w.r.t. ``theta``.
        Computed analytically — no finite-difference approximation.
    base_distribution:
        One of ``"normal"`` (default), ``"logistic"``, ``"min_extreme_value"``,
        ``"max_extreme_value"``, ``"exponential"``, ``"laplace"``, or
        ``"cauchy"``.
    weights:
        Per-observation weights. See :func:`log_likelihood`.
    offset:
        Per-observation offset. See :func:`log_likelihood`.

    Returns
    -------
    float  when ``gradient=False``
    (float, NDArray)  when ``gradient=True``
    """
    dist = _get_dist(base_distribution)
    n = y.n if isinstance(y, CensoredData) else len(np.asarray(y).ravel())
    weights, offset = _validate_weights_offset(weights, offset, n)
    return _negative_log_likelihood_from_dist(
        theta,
        basis,
        y,
        X,
        censoring,
        gradient,
        dist,
        weights=weights,
        offset=offset,
        scaling=scaling,
    )


def _hessian_interaction(
    kron: _InteractionDesign,
    theta: NDArray[np.float64],
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Closed-form Hessian of -ℓ for InteractionBasis models on exact data.

    Notes
    -----
    For row ``i`` let ``A_i = a(y_i) ⊗ b(x_i)`` and ``D_i = a'(y_i) ⊗ b(x_i)``
    (``kron.design`` and ``kron.d_design``), ``t = vec_C(Θ)``, ``g = A·t``,
    ``g' = D·t``, ``f = exp(0.5·x_s·γ)`` (``f = 1`` unscaled) and
    ``h = g·f + offset``.  The row's NLL is
    ``-log f_Z(h) - log g' - 0.5·x_s·γ``.  ``h`` is linear in ``t``, so with
    ``c = -ψ'(h)`` and ``r = -ψ(h)`` (``ψ = d log f_Z/dh``) each
    positive-weight row adds ``w_i`` times::

        [t t]:  c f² A Aᵀ + D Dᵀ / g'²
        [t γ]:  0.5 · f · (c g f + r) · A x_sᵀ
        [γ γ]:  0.25 · g · f · (c g f + r) · x_s x_sᵀ

    ``f`` cancels in ``log h' = log g' + 0.5·x_s·γ``, whose γ part is linear
    and adds no curvature.  These are the shift path's ``h_0·f`` blocks
    (:func:`_hess_none`, ADR 0002 Decision 4) with the design in place of
    ``B`` and no ``β`` block (ADR 0003, #127 amendment).  The offset enters
    ``c`` and ``r`` through ``h`` but not the chain factors, which use ``g``.

    Laplace has no classical Hessian on the kink ``h = 0``.  As on the shift
    path, ``c = 0`` there (the almost-everywhere value) and ``r = sign(0) = 0``
    (the gradient's subgradient), so value, gradient and Hessian describe
    the same parameters.  R's ``.mlt_hessian_exact`` puts ``c = -1`` on the
    kink; the two agree off a null set.

    Raises
    ------
    InfeasibleParameterError
        If ``h`` is non-finite, ``g' ≤ 0`` at a positive-weight row (where
        ``log g'`` is undefined), or any entry of the Hessian is non-finite.
    """
    design, d_design = kron.design, kron.d_design  # (n, p*q)
    if weights is not None and np.any(weights == 0):
        active = weights > 0
        design, d_design = design[active], d_design[active]
        _, weights, offset, scaling = _slice_optional(
            active, None, weights, offset, scaling
        )
    pq = design.shape[1]
    theta_T, f = _interaction_baseline_factor(theta, pq, scaling)
    g = design @ theta_T
    gp = d_design @ theta_T
    h = g if f is None else g * f
    if offset is not None:
        h = h + offset
    _check_finite_result(h, "transformation h")
    if not np.all(gp > 0):
        raise InfeasibleParameterError(
            "hessian() expected theta with ∂h/∂y > 0 at every positive-weight "
            f"observation; got min ∂h/∂y = {np.min(gp)}.  {_INFEASIBLE_CAUSES}"
        )

    w_chain = -_d2_logpdf(h, dist)  # c = -ψ'(h)
    if weights is not None:
        w_chain = weights * w_chain
    A_chain = design if f is None else design * f[:, None]
    H_T = _assemble_hessian(A_chain, w_chain, None, pq, 0)
    inv_gp2 = 1.0 / (gp * gp)
    if weights is not None:
        inv_gp2 = weights * inv_gp2
    H_T += (d_design * inv_gp2[:, None]).T @ d_design

    if f is None or scaling is None:
        H = H_T
    else:
        q_s = scaling.shape[1]
        H = np.zeros((pq + q_s, pq + q_s), dtype=np.float64)
        H[:pq, :pq] = H_T
        r = _exact_neg_score(h, dist)  # ∂NLL/∂h = -ψ(h)
        if weights is not None:
            r = weights * r
        _add_scaled_gamma_blocks_h(
            H, design, None, scaling, f, g, w_chain, r, pq, 0, q_s
        )
    _check_finite_result(H, "hessian()")
    return H


def _hessian_interaction_fd(
    kron: _InteractionDesign,
    theta: NDArray[np.float64],
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    h_fd: float = 1e-5,
) -> NDArray[np.float64]:
    """Finite-difference Hessian of NLL for InteractionBasis models.

    Test reference only (#118): production uses the closed form
    :func:`_hessian_interaction`.  Central differences of the scalar NLL over
    ``theta = [vec_C(Θ) | γ]``; all ``2·m·(m+1)`` likelihood evaluations share
    the prebuilt designs ``kron``.

    Raises
    ------
    InfeasibleParameterError
        If any entry of the Hessian is non-finite.
    """
    m = theta.size

    def nll(t: NDArray[np.float64]) -> float:
        return float(
            -_ll_interaction_none(
                kron,
                t,
                dist=dist,
                weights=weights,
                offset=offset,
                scaling=scaling,
            )
        )

    H = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        ei = np.zeros(m)
        ei[i] = h_fd
        for j in range(i, m):
            ej = np.zeros(m)
            ej[j] = h_fd
            val = (
                nll(theta + ei + ej)
                - nll(theta + ei - ej)
                - nll(theta - ei + ej)
                + nll(theta - ei - ej)
            ) / (4 * h_fd * h_fd)
            H[i, j] = val
            H[j, i] = val
    if not np.all(np.isfinite(H)):
        raise InfeasibleParameterError(
            "hessian() produced non-finite entries for InteractionBasis."
        )
    return H


def hessian(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None = None,
    censoring: CensoringType = CensoringType.NONE,
    base_distribution: BaseDistribution = "normal",
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Analytical Hessian of the negative log-likelihood.

    The returned matrix is the observed information ``∂²(-ℓ)/∂θ∂θ'`` at
    ``theta``.  Inverting it yields the asymptotic covariance matrix of the
    maximum-likelihood estimator (see
    :meth:`~mltpy.model.ConditionalTransformationModel.vcov`).

    Parameters
    ----------
    theta, basis, y, X, censoring, base_distribution:
        Same as :func:`log_likelihood`.
    weights:
        Per-observation weights. See :func:`log_likelihood`.
    offset:
        Per-observation offset. See :func:`log_likelihood`.

    Returns
    -------
    NDArray[np.float64]
        Symmetric Hessian of ``-ℓ``.

    Raises
    ------
    InfeasibleParameterError
        If any entry of the Hessian is non-finite, or, for an
        :class:`~mltpy.basis.InteractionBasis`, if ``∂h/∂y ≤ 0`` at a
        positive-weight observation.
    ValueError
        If ``base_distribution`` is not supported.

    Notes
    -----
    Every path is closed form.  For an
    :class:`~mltpy.basis.InteractionBasis` on exact data, with design rows
    ``A_i = a(y_i) ⊗ b(x_i)``, ``D_i = a'(y_i) ⊗ b(x_i)``,
    ``g = A·vec_C(Θ)``, ``g' = D·vec_C(Θ)``, ``f = exp(0.5·x_s·γ)`` and
    ``h = g·f + offset``, each row adds ``w_i`` times
    ``c f² A Aᵀ + D Dᵀ/g'²`` to the ``Θ`` block, where ``c = -ψ'(h)`` and
    ``ψ = d log f_Z/dh``.  Scaled fits add
    ``0.5·f·(c g f - ψ)·A x_sᵀ`` and ``0.25·g·f·(c g f - ψ)·x_s x_sᵀ``.
    At the Laplace kink ``h = 0`` the almost-everywhere values
    ``ψ' = 0`` and ``ψ = 0`` are used, as on the shift path.

    Examples
    --------
    >>> import numpy as np
    >>> from mltpy import InteractionBasis, hessian
    >>> from mltpy.basis import BernsteinBasis
    >>> ib = InteractionBasis(
    ...     y_basis=BernsteinBasis(order=2, support=(0.0, 1.0)),
    ...     x_basis=BernsteinBasis(order=1, support=(0.0, 1.0)),
    ... )
    >>> theta = np.array([-1.0, -1.0, 0.0, 0.0, 1.0, 1.0])
    >>> H = hessian(theta, ib, np.array([0.2, 0.5, 0.8]), X=np.array([0.1, 0.4, 0.9]))
    >>> H.shape
    (6, 6)
    """
    dist = _get_dist(base_distribution)
    n = y.n if isinstance(y, CensoredData) else len(np.asarray(y).ravel())
    weights, offset = _validate_weights_offset(weights, offset, n)
    _validate_likelihood_input(basis, y, X, weights, scaling, censoring)
    return _hessian_from_dist(
        theta,
        basis,
        y,
        X,
        censoring,
        dist,
        weights=weights,
        offset=offset,
        scaling=scaling,
    )


def _hessian_from_dist(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None,
    censoring: CensoringType,
    dist: DistOps,
    *,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
    design: _CensoredDesign | None = None,
) -> NDArray[np.float64]:
    """:func:`hessian` with a resolved ``dist`` and already validated inputs.

    The optimiser calls it inside a fit, where the inputs were validated and
    the distribution resolved once (as for
    :func:`_negative_log_likelihood_from_dist`).

    ``design``, a fit's :class:`_CensoredDesign` for these very inputs,
    supplies the shift path's prepared rows (#220).
    """
    if isinstance(basis, InteractionBasis):
        if X is None:
            raise ValueError("InteractionBasis requires X for hessian computation.")
        return _hessian_interaction(
            _InteractionDesign.build(basis, y, X, weights),
            theta,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
        )

    groups, point, trunc_rows = _design_rows(
        design, y, censoring, X, weights, offset, scaling
    )
    if isinstance(y, np.ndarray):
        y_arr = np.asarray(y, dtype=float).ravel()
        result = _hess_none(
            y_arr,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            point=point,
        )
    elif censoring is CensoringType.NONE:
        result = _hess_none(
            y.exact,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            point=point,
        )
    elif censoring is CensoringType.RIGHT:
        result = _hess_right(
            y,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            groups=groups,
        )
    elif censoring is CensoringType.LEFT:
        result = _hess_left(
            y,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            groups=groups,
        )
    else:
        result = _hess_interval(
            y,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
            groups=groups,
        )

    if isinstance(y, CensoredData) and _has_truncation(y):
        p = basis.order + 1
        q = X.shape[1] if X is not None else 0
        ctx = _build_truncation_context(
            y, theta, basis, X, offset, weights, rows=trunc_rows
        )
        result = result + _truncation_hess_nll(ctx, dist, p, q)

    _check_finite_result(result, "hessian()")
    return result


def _score_matrix_interaction(
    kron: _InteractionDesign,
    theta: NDArray[np.float64],
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Per-observation score matrix for exact data with InteractionBasis.

    On the scaled path ``theta = [vec_C(Θ) | γ]``; the ``vec(Θ)`` columns
    scale each ``design`` row by ``f`` (the ``d_design`` term divides by the
    unscaled ``gp``) and the appended ``γ`` columns are
    ``0.5·x_s·(1 − ns·g·f)`` — the per-observation form of the ``γ`` score
    in :func:`_ll_and_grad_interaction_none`.
    """
    design, d_design = kron.design, kron.d_design  # (n, p*q)
    if weights is not None:
        active = weights > 0
        design, d_design = design[active], d_design[active]
        _, weights, offset, scaling = _slice_optional(
            active, None, weights, offset, scaling
        )
    theta_T, f = _interaction_baseline_factor(theta, design.shape[1], scaling)
    g = design @ theta_T
    gp = d_design @ theta_T
    h_raw = (g * f) if f is not None else g
    if offset is not None:
        h_raw = h_raw + offset
    h = h_raw
    _check_finite_result(h, "transformation h")

    ns = _neg_score(h, dist)  # (n,) — negative score of log-density
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_gp = 1.0 / gp  # (n,) — f cancels in ∂log(hp)/∂Θ
    design_T = (design * f[:, None]) if f is not None else design
    # ∂ℓ_i/∂Θ = -ns_i · f_i · design_i + inv_gp_i · d_design_i
    score = -ns[:, None] * design_T + inv_gp[:, None] * d_design  # (n, p*q)
    if f is not None and scaling is not None:
        # ∂ℓ_i/∂γ = 0.5 · x_s,i · (1 − ns_i · g_i · f_i)
        score_g = 0.5 * scaling * (1.0 - ns * g * f)[:, None]  # (n, q_s)
        score = np.concatenate([score, score_g], axis=1)
    if weights is None:
        return score
    out = np.zeros((len(kron.design), len(theta)), dtype=np.float64)
    out[active] = weights[:, None] * score
    return out


def score_matrix(
    theta: NDArray[np.float64],
    basis: BernsteinBasis | InteractionBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None = None,
    censoring: CensoringType = CensoringType.NONE,
    base_distribution: BaseDistribution = "normal",
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Per-observation score contributions ``∂ℓ_i/∂θ``.

    Returns the ``(n, p+q)`` matrix of per-observation gradients of the
    *positive* log-likelihood, often referred to as ``estfun`` in the R
    ``sandwich`` package.  When ``weights`` are provided, row ``i`` is
    ``w_i · ∂ℓ_i/∂θ`` so that ``score_matrix(...).sum(axis=0)`` equals
    the full weighted log-likelihood gradient.

    Parameters
    ----------
    theta, basis, y, X, censoring, base_distribution:
        Same as :func:`log_likelihood`.
    weights:
        Per-observation weights. See :func:`log_likelihood`.
    offset:
        Per-observation offset. See :func:`log_likelihood`.

    Returns
    -------
    NDArray[np.float64]
        Per-observation score matrix of shape ``(n, p+q)``.

    Raises
    ------
    InfeasibleParameterError
        If any entry of the score matrix is non-finite.
    ValueError
        If ``base_distribution`` is not supported.
    """
    dist = _get_dist(base_distribution)
    n = y.n if isinstance(y, CensoredData) else len(np.asarray(y).ravel())
    weights, offset = _validate_weights_offset(weights, offset, n)
    _validate_likelihood_input(basis, y, X, weights, scaling, censoring)

    if isinstance(basis, InteractionBasis):
        if X is None:
            raise ValueError(
                "InteractionBasis requires X for score_matrix computation."
            )
        result = _score_matrix_interaction(
            _InteractionDesign.build(basis, y, X, weights),
            theta,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
        )
        if not np.all(np.isfinite(result)):
            raise InfeasibleParameterError(
                "score_matrix() produced non-finite entries for InteractionBasis."
            )
        return result

    if isinstance(y, np.ndarray):
        y_arr = np.asarray(y, dtype=float).ravel()
        result = _scores_none(
            y_arr,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
        )
    elif censoring is CensoringType.NONE:
        result = _scores_none(
            y.exact,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
        )
    elif censoring is CensoringType.RIGHT:
        result = _scores_right(
            y,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
        )
    elif censoring is CensoringType.LEFT:
        result = _scores_left(
            y,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
        )
    else:
        result = _scores_interval(
            y,
            theta,
            basis,
            X,
            dist=dist,
            weights=weights,
            offset=offset,
            scaling=scaling,
        )

    if isinstance(y, CensoredData) and _has_truncation(y):
        p = basis.order + 1
        q = X.shape[1] if X is not None else 0
        ctx = _build_truncation_context(y, theta, basis, X, offset, weights)
        result = result - _truncation_scores(ctx, dist, n, p, q)

    _check_finite_result(result, "score_matrix()")
    return result


def intercept_score(
    theta: NDArray[np.float64],
    basis: BernsteinBasis,
    y: NDArray[np.float64] | CensoredData,
    X: NDArray[np.float64] | None = None,
    censoring: CensoringType = CensoringType.NONE,
    base_distribution: BaseDistribution = "normal",
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scaling: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Per-observation score w.r.t. an artificial intercept on ``h(y|x)``.

    For each observation ``i``, returns ``∂ℓ_i/∂α`` evaluated at ``α = 0``,
    where ``α`` is a hypothetical intercept added to the transformation:
    ``h̃(y|x) = h(y|x) + α``.  When ``weights`` are provided, row ``i`` is
    multiplied by ``w_i`` (same R ``sandwich`` convention as
    :func:`score_matrix`).

    The closed forms by censoring type are:

    * **exact** ``y_i``:           ``ψ(h_i) = d log f(h_i)/dh``
    * **right-censored**:           ``-f(h_i)/S(h_i)`` (negative hazard)
    * **left-censored**:            ``f(h_i)/F(h_i)`` (inverse Mills ratio)
    * **interval-censored** [a,b]:  ``(f(h_b) - f(h_a)) / (F(h_b) - F(h_a))``

    Under scaling (``scaling`` not ``None``) the closed forms are unchanged
    — the artificial intercept ``α`` is added to the *final* h (post-scaling
    and post-shift), so ``∂h̃/∂α = 1`` for every row regardless of γ.  γ
    enters only through the value at which the score is evaluated:
    ``h_i = h_0(y_i) · exp(0.5·x_s_i·γ) + x_d_i·β + offset_i``.

    Parameters
    ----------
    theta, basis, y, X, censoring, base_distribution:
        Same as :func:`score_matrix`.
    weights:
        Per-observation weights. See :func:`log_likelihood`.
    offset:
        Per-observation offset. See :func:`log_likelihood`.
    scaling : NDArray[np.float64] | None
        Scaling-design matrix ``(n, q_s)``.  When provided, ``theta`` is
        split as ``[θ_b | β | γ]`` and h is evaluated at the heteroskedastic
        value ``h_0(y) · exp(0.5·X_s·γ) + Xβ`` per ADR 0002.

    Returns
    -------
    NDArray[np.float64]
        Vector of length ``n``.

    Raises
    ------
    InfeasibleParameterError
        If any entry is non-finite (typically because ``theta`` violates
        monotonicity).
    ValueError
        If ``base_distribution`` is not supported.
    """
    dist = _get_dist(base_distribution)
    n = y.n if isinstance(y, CensoredData) else len(np.asarray(y).ravel())
    weights, offset = _validate_weights_offset(weights, offset, n)
    _validate_likelihood_input(basis, y, X, weights, scaling, censoring)
    p = basis.order + 1
    if scaling is None:
        theta_b, beta = _split_theta(theta, p, X)
        scale_factor = None
    else:
        q_d = 0 if X is None else X.shape[1]
        q_s = scaling.shape[1]
        theta_b, beta, gamma = _split_theta_scaled(theta, p, q_d, q_s)
        # ``gamma`` is non-None whenever ``scaling is not None`` (q_s > 0).
        gamma_arr = cast(NDArray[np.float64], gamma)
        # Scaling factor f_i = exp(0.5 · x_s_i · γ).  ``intercept_score``
        # evaluates the per-row score at the scaled h, so the only effect
        # of γ on the score is via this multiplicative factor on ``h_0``.
        active = np.ones(n, dtype=bool) if weights is None else weights > 0
        scale_factor = np.ones(n, dtype=np.float64)
        scale_factor[active] = np.exp(0.5 * scaling[active] @ gamma_arr)

    if isinstance(y, np.ndarray):
        y_arr = np.asarray(y, dtype=float).ravel()
        result = _intercept_score_exact(
            y_arr,
            theta_b,
            basis,
            X,
            beta,
            dist,
            weights=weights,
            offset=offset,
            scale_factor=scale_factor,
        )
    elif censoring is CensoringType.NONE:
        result = _intercept_score_exact(
            y.exact,
            theta_b,
            basis,
            X,
            beta,
            dist,
            weights=weights,
            offset=offset,
            scale_factor=scale_factor,
        )
    elif censoring is CensoringType.RIGHT:
        result = _intercept_score_right(
            y,
            theta_b,
            basis,
            X,
            beta,
            dist,
            weights=weights,
            offset=offset,
            scale_factor=scale_factor,
        )
    elif censoring is CensoringType.LEFT:
        result = _intercept_score_left(
            y,
            theta_b,
            basis,
            X,
            beta,
            dist,
            weights=weights,
            offset=offset,
            scale_factor=scale_factor,
        )
    else:
        result = _intercept_score_interval(
            y,
            theta_b,
            basis,
            X,
            beta,
            dist,
            weights=weights,
            offset=offset,
            scale_factor=scale_factor,
        )

    if isinstance(y, CensoredData) and _has_truncation(y):
        ctx = _build_truncation_context(y, theta, basis, X, offset, weights)
        result = result - _truncation_intercept_score(ctx, dist, n)

    _check_finite_result(result, "intercept_score()")
    return result


def _intercept_score_exact(
    y: NDArray[np.float64],
    theta_b: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    beta: NDArray[np.float64] | None,
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scale_factor: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    n = len(y)
    active = np.ones(n, dtype=bool) if weights is None else weights > 0
    if weights is not None:
        y = y[active]
        X, weights, offset, scale_factor = _slice_optional(
            active, X, weights, offset, scale_factor
        )
    B = basis.evaluate(y)
    h0 = B @ theta_b
    if scale_factor is not None:
        h0 = h0 * scale_factor
    h_raw = _shift(h0, X, beta)
    if offset is not None:
        h_raw = h_raw + offset
    h = h_raw
    _check_finite_result(h, "transformation h")
    result = -_neg_score(h, dist)
    if weights is not None:
        result = weights * result
    else:
        return result
    out = np.zeros(n, dtype=np.float64)
    out[active] = result
    return out


def _intercept_score_right(
    cd: CensoredData,
    theta_b: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    beta: NDArray[np.float64] | None,
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scale_factor: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    out = np.zeros(cd.n, dtype=np.float64)

    mask_e = _weighted_mask(cd.is_exact_mask, weights)
    if mask_e.any():
        X_e, w_e, o_e, f_e = _slice_optional(mask_e, X, weights, offset, scale_factor)
        out[mask_e] = _intercept_score_exact(
            cd.exact[mask_e],
            theta_b,
            basis,
            X_e,
            beta,
            dist,
            weights=w_e,
            offset=o_e,
            scale_factor=f_e,
        )

    mask_c = _weighted_mask(cd.is_right_censored_mask, weights)
    if mask_c.any():
        y_c = cd.lower[mask_c]
        X_c, w_c, o_c, f_c = _slice_optional(mask_c, X, weights, offset, scale_factor)
        B_c = basis.evaluate(y_c)
        h0_c = B_c @ theta_b
        if f_c is not None:
            h0_c = h0_c * f_c
        h_raw_c = _shift(h0_c, X_c, beta)
        if o_c is not None:
            h_raw_c = h_raw_c + o_c
        h_c = h_raw_c
        _check_finite_result(h_c, "transformation h")
        vals = -_tail_weight(h_c, dist, survival=True)
        if w_c is not None:
            vals = w_c * vals
        out[mask_c] = vals

    return out


def _intercept_score_left(
    cd: CensoredData,
    theta_b: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    beta: NDArray[np.float64] | None,
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scale_factor: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    out = np.zeros(cd.n, dtype=np.float64)

    mask_e = _weighted_mask(cd.is_exact_mask, weights)
    if mask_e.any():
        X_e, w_e, o_e, f_e = _slice_optional(mask_e, X, weights, offset, scale_factor)
        out[mask_e] = _intercept_score_exact(
            cd.exact[mask_e],
            theta_b,
            basis,
            X_e,
            beta,
            dist,
            weights=w_e,
            offset=o_e,
            scale_factor=f_e,
        )

    mask_c = _weighted_mask(cd.is_left_censored_mask, weights)
    if mask_c.any():
        y_c = cd.upper[mask_c]
        X_c, w_c, o_c, f_c = _slice_optional(mask_c, X, weights, offset, scale_factor)
        B_c = basis.evaluate(y_c)
        h0_c = B_c @ theta_b
        if f_c is not None:
            h0_c = h0_c * f_c
        h_raw_c = _shift(h0_c, X_c, beta)
        if o_c is not None:
            h_raw_c = h_raw_c + o_c
        h_c = h_raw_c
        _check_finite_result(h_c, "transformation h")

        vals = _tail_weight(h_c, dist, survival=False)
        if w_c is not None:
            vals = w_c * vals
        out[mask_c] = vals

    return out


def _intercept_score_interval(
    cd: CensoredData,
    theta_b: NDArray[np.float64],
    basis: BernsteinBasis,
    X: NDArray[np.float64] | None,
    beta: NDArray[np.float64] | None,
    dist: DistOps,
    weights: NDArray[np.float64] | None = None,
    offset: NDArray[np.float64] | None = None,
    scale_factor: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    out = np.zeros(cd.n, dtype=np.float64)

    mask_e = _weighted_mask(cd.is_exact_mask, weights)
    if mask_e.any():
        X_e, w_e, o_e, f_e = _slice_optional(mask_e, X, weights, offset, scale_factor)
        out[mask_e] = _intercept_score_exact(
            cd.exact[mask_e],
            theta_b,
            basis,
            X_e,
            beta,
            dist,
            weights=w_e,
            offset=o_e,
            scale_factor=f_e,
        )

    mask_c = _weighted_mask(~cd.is_exact_mask, weights)
    if mask_c.any():
        idx_c = np.flatnonzero(mask_c)
        lo = cd.lower[mask_c]
        hi = cd.upper[mask_c]
        X_c, w_c, o_c, f_c = _slice_optional(mask_c, X, weights, offset, scale_factor)
        fin_lo = np.isfinite(lo)
        fin_hi = np.isfinite(hi)
        both = fin_lo & fin_hi
        only_hi = ~fin_lo & fin_hi
        only_lo = fin_lo & ~fin_hi

        if both.any():
            rows = idx_c[both]
            B_lo_b = basis.evaluate(lo[both])
            B_hi_b = basis.evaluate(hi[both])
            X_b = X_c[both] if X_c is not None else None
            f_b = f_c[both] if f_c is not None else None
            shift_b = (X_b @ beta) if (X_b is not None and beta is not None) else 0.0
            if o_c is not None:
                shift_b = shift_b + o_c[both]
            h0_lo = B_lo_b @ theta_b
            h0_hi = B_hi_b @ theta_b
            if f_b is not None:
                h0_lo = h0_lo * f_b
                h0_hi = h0_hi * f_b
            h_lo_b = h0_lo + shift_b
            _check_finite_result(h_lo_b, "transformation h")
            h_hi_b = h0_hi + shift_b
            _check_finite_result(h_hi_b, "transformation h")
            log_p_b = _log_diff_ndtr(h_lo_b, h_hi_b, dist=dist)
            vals = _interval_location(h_lo_b, h_hi_b, log_p_b, dist)[0]
            if w_c is not None:
                vals = w_c[both] * vals
            out[rows] = vals

        if only_hi.any():
            rows = idx_c[only_hi]
            B_hi_o = basis.evaluate(hi[only_hi])
            X_o = X_c[only_hi] if X_c is not None else None
            f_o = f_c[only_hi] if f_c is not None else None
            shift_o = (X_o @ beta) if (X_o is not None and beta is not None) else 0.0
            if o_c is not None:
                shift_o = shift_o + o_c[only_hi]
            h0_hi_o = B_hi_o @ theta_b
            if f_o is not None:
                h0_hi_o = h0_hi_o * f_o
            h_hi_o = h0_hi_o + shift_o
            _check_finite_result(h_hi_o, "transformation h")

            vals = _tail_weight(h_hi_o, dist, survival=False)
            if w_c is not None:
                vals = w_c[only_hi] * vals
            out[rows] = vals

        if only_lo.any():
            rows = idx_c[only_lo]
            B_lo_o = basis.evaluate(lo[only_lo])
            X_o = X_c[only_lo] if X_c is not None else None
            f_o = f_c[only_lo] if f_c is not None else None
            shift_o = (X_o @ beta) if (X_o is not None and beta is not None) else 0.0
            if o_c is not None:
                shift_o = shift_o + o_c[only_lo]
            h0_lo_o = B_lo_o @ theta_b
            if f_o is not None:
                h0_lo_o = h0_lo_o * f_o
            h_lo_o = h0_lo_o + shift_o
            _check_finite_result(h_lo_o, "transformation h")
            vals = -_tail_weight(h_lo_o, dist, survival=True)
            if w_c is not None:
                vals = w_c[only_lo] * vals
            out[rows] = vals

    return out
