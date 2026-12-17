"""The profile-likelihood interval search for one coefficient (ADR 0019).

:func:`profile_interval` finds the two ends of the profile-likelihood interval
of one coefficient ``θ_j`` from a *refit*: a function ``v ↦ ℓ_p(v)``, the
log-likelihood maximised with ``θ_j`` pinned to ``v``, which raises
:class:`InnerFitFailure` where no verified refit exists. The model's refit
through the optimizer is one such function; tests script others. Nothing here
reads a model, a fit or the optimizer.

The search covers the anchor snap to an end of the coefficient's range and the
seed step for a zero, refused or ridged SE (ADR 0010, Decision 11; ADR 0014,
Decision 12), the doublings and bisections that share one budget, the retreat
from a failed bracket point (ADR 0019, Decisions 5–9), the anchor shortfall
check (#280), ``brentq`` and the profile-jump check, and "better solution
found" (decision 10 of #184).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

__all__ = ["InnerFitFailure", "profile_interval"]

Side = Literal["lower", "upper"]

# Adaptive bracket: the first point is θ̂_j ± 3·se_j; the multiplier doubles,
# and doublings and bisections share 24 points (ADR 0019, Decision 9).
_PROFILE_BRACKET_INIT: float = 3.0
_PROFILE_BRACKET_MAX_DOUBLINGS: int = 24
_PROFILE_BRENTQ_XTOL: float = 1e-6
# "Better solution found" threshold, in nats per unit of total weight (the
# mean-weight F scale).  This is the agreed competing-minima gap (decision 7
# of #184): same-basin differences at the 1e-6 stationarity gate stay below
# about 5e-5, while refits pinned near theta_ on the R parity fixtures exceed
# the MLE by at most ~2e-10 per observation.  The anchor shortfall check
# (#280) uses the same gap.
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


class InnerFitFailure(Exception):
    """A refit, or a side of the search, has no verified profile value.

    A refit raises it where the pinned refit is not verified: no finite
    likelihood, no ``verified`` certificate, an optimizer error (then chained
    from that error as ``__cause__``) or an infeasible pin.  The search raises
    it too, for a refit at ``θ̂_j`` that leaves the fitted basin, for a root
    where the profile jumps, for a retreat from a failed bracket point that
    finds no sign change (ADR 0019), and for ``θ̂_j`` past an end of its
    feasible range.

    At a bracket point it makes the search retreat toward ``θ̂_j`` (ADR 0019,
    Decision 5).  Where a side cannot be completed it becomes the side's
    ``RuntimeError`` (``strict=True``) or its warning and ``NaN`` endpoint.
    Never reaches end users.

    Parameters
    ----------
    diagnostic:
        What failed, for the user-facing message.
    """

    def __init__(self, diagnostic: str) -> None:
        self.diagnostic = diagnostic
        super().__init__(diagnostic)


def profile_interval(
    refit: Callable[[float], float],
    *,
    j: int,
    theta_hat: float,
    ll_hat: float,
    total_weight: float,
    se: float | None,
    lower: float | None,
    upper: float | None,
    feasible_range: bool,
    level: float,
    strict: bool,
    warning: type[Warning],
) -> tuple[float, float]:
    """The profile-likelihood interval of one coefficient ``θ_j``.

    Parameters
    ----------
    refit:
        ``v ↦ ℓ_p(v)``, the maximised log-likelihood with ``θ_j = v``.  It
        raises :class:`InnerFitFailure` where that refit is not verified;
        every other exception propagates.
    j:
        The coefficient's index, for messages only.
    theta_hat:
        The fitted value ``θ̂_j``.
    ll_hat:
        The fitted log-likelihood ``ℓ̂``.
    total_weight:
        The fit's total weight ``W``, which scales the ``1e-4`` nats per unit
        weight of "better solution found" and of the anchor shortfall.
    se:
        The SE that seeds the bracket, or ``None`` where the covariance is
        refused or ridged (ADR 0014, Decision 12).
    lower, upper:
        The ends of ``θ_j``'s range, each ``None`` where unbounded.
    feasible_range:
        Whether the ends come from the feasible-range LPs (ADR 0010,
        Decisions 11–12) rather than fixed basis neighbours (Decision 6).
        Only then is ``θ̂_j`` past an end an inner-fit failure.
    level:
        Confidence level, in ``(0, 1)``.
    strict:
        ``True`` raises :class:`RuntimeError` where a side has no endpoint;
        ``False`` warns and returns ``NaN`` (inner-fit failure) or ``±inf``
        (no sign change).
    warning:
        The category of those warnings.

    Returns
    -------
    tuple[float, float]
        ``(lower, upper)`` ends of the interval.

    Raises
    ------
    RuntimeError
        If ``se`` is unusable (not finite, negative, or zero off an end of the
        range); if a verified refit beats ``ℓ̂`` by more than ``1e-4·W``
        ("better solution found", for either ``strict``); and with
        ``strict=True`` for a side without an endpoint, chained from the
        optimizer's error where the refit raised one.

    Notes
    -----
    Each end is a root of

    .. math::
        f(v) = 2\\,(\\hat\\ell - \\ell_p(v)) - \\chi^2_{1, \\text{level}}

    found by :func:`scipy.optimize.brentq`.  The bracket starts at
    ``θ̂_j ± 3·se`` and the multiplier doubles, up to 24 points, until ``f``
    changes sign.  Where a bracket refit fails, the remaining points bisect
    back toward ``θ̂_j`` (ADR 0019, Decisions 5–9).  A zero or absent ``se``
    seeds the bracket with ``1e-4·max(1, |θ̂_j|)``.

    An end ``c`` of the range bounds the bracket on its side, and ``c`` is
    that side's endpoint when ``f(c) ≤ 0`` or ``θ̂_j`` lies on it (ADR 0010,
    Decisions 6, 11 and 12).  ``θ̂_j`` past an end by at most
    ``1e-8·max(1, |c|)`` starts the search from the end; a zero SE is allowed
    only with ``θ̂_j`` on an end within that tolerance.

    Examples
    --------
    >>> lo, hi = profile_interval(
    ...     lambda v: -0.5 * v * v, j=0, theta_hat=0.0, ll_hat=0.0,
    ...     total_weight=1.0, se=1.0, lower=None, upper=None,
    ...     feasible_range=False, level=0.95, strict=True, warning=UserWarning,
    ... )
    >>> round(hi, 4), round(lo, 4)
    (1.96, -1.96)
    """
    crit = float(chi2.ppf(level, df=1))
    better_tol = _PROFILE_BETTER_TOL * total_weight

    # ADR 0010 Decision 11: θ̂_j past an end by rounding starts from the end;
    # with a zero SE, θ̂_j within the same tolerance inside it counts as on it.
    anchor = theta_hat
    outside: dict[str, float] = {}
    for side, bound in (("lower", lower), ("upper", upper)):
        if bound is None:
            continue
        past = bound - theta_hat if side == "lower" else theta_hat - bound
        tol = _PROFILE_END_TOL * max(1.0, abs(bound))
        if 0.0 < past <= tol or (se == 0.0 and abs(past) <= tol):
            anchor = bound
        elif past > tol and feasible_range:
            outside[side] = past
    on_end = anchor in (lower, upper)
    if se is not None and (
        not np.isfinite(se) or se < 0.0 or (se == 0.0 and not on_end)
    ):
        raise RuntimeError(
            f"Profile-CI requires a finite, positive Wald SE to "
            f"seed the bracket search; se[{j}] = {se!r}. The "
            f"Hessian may be singular at this parameter — try "
            f"confint(type='wald') with regularize='active' "
            f"first to diagnose."
        )
    # ADR 0010 Decision 11's zero-SE seed is also ADR 0014 Decision 12's seed
    # where vcov() is refused or ridged.
    if se is not None and se > 0.0:
        step = se
    else:
        step = _PROFILE_ZERO_SE_STEP * max(1.0, abs(theta_hat))

    def f(v: float) -> float:
        ll = float(refit(v))
        # Decision 10 of #184: a verified refit beating the MLE beyond the
        # competing-minima gap invalidates every interval's reference.
        excess = ll - ll_hat
        if excess > better_tol:
            raise RuntimeError(
                f"Profile-CI better solution found for parameter {j}: the "
                f"verified refit with theta[{j}]={float(v):.6g} has "
                f"log-likelihood {ll:.10g}, exceeding the fitted "
                f"{ll_hat:.10g} by {excess:.3g} nats (tolerance "
                f"{_PROFILE_BETTER_TOL:g} per unit weight = "
                f"{better_tol:.3g}). theta_ is "
                "not the maximum likelihood estimate; refit from a different "
                "start before computing profile intervals."
            )
        return 2.0 * (ll_hat - ll) - crit

    ends: list[float] = []
    sides: tuple[tuple[Side, float | None], ...] = (("lower", lower), ("upper", upper))
    for side, bound in sides:
        if side in outside:
            ends.append(
                _handle_inner_failure(
                    InnerFitFailure(
                        f"theta_hat[{j}]={theta_hat:.6g} lies "
                        f"{outside[side]:.3g} past the {side} end "
                        f"{bound!r} of its feasible range"
                    ),
                    j=j,
                    side=side,
                    strict=strict,
                    warning=warning,
                )
            )
            continue
        ends.append(
            _profile_root(
                f,
                anchor=anchor,
                step=step,
                j=j,
                side=side,
                strict=strict,
                warning=warning,
                bound=bound,
                # #280: a refit at θ̂_j this far below ℓ̂ has left θ̂'s basin.
                anchor_max=min(0.0, 2.0 * better_tol - crit),
            )
        )
    return ends[0], ends[1]


def _profile_root(
    f: Callable[[float], float],
    *,
    anchor: float,
    step: float,
    j: int,
    side: Side,
    warning: type[Warning],
    strict: bool = True,
    bound: float | None = None,
    anchor_max: float = 0.0,
) -> float:
    """Adaptive bracket then ``brentq`` for one side of one parameter.

    Returns the root ``v`` such that ``f(v) ≈ 0``.  ``bound`` is the end of
    the parameter space on this side, or ``None``.  A bracket endpoint past it
    is moved onto it; if ``f(bound) ≤ 0`` there, ``bound`` is returned, since
    the likelihood-ratio set ends at the parameter space.  When ``anchor``
    already lies on ``bound`` (or past it by rounding), ``bound`` is returned
    without evaluating ``f``.

    If the refit at a bracket point fails, at ``bound`` or short of it, the
    remaining steps bisect between the failed point and the last one with
    ``f ≤ 0``, at first ``anchor``: a further failure moves the outer point
    in, ``f ≤ 0`` moves the inner point out, and ``f > 0`` ends the search
    (ADR 0019, Decisions 5–9).  ``brentq`` then runs between ``anchor`` and
    that point, so every failed point lies beyond the root.  The retreat needs
    a valid refit at ``anchor``; without one the side fails with the bracket
    point's failure.  A retreat that uses up the bracket budget is an
    inner-fit failure naming its last failed refit, for either ``strict``.
    None of the successful cases warns.

    ``f(anchor) > anchor_max`` means the refit at ``θ̂_j`` left its basin;
    that, a refit that fails during ``brentq``, and a root where ``f`` jumps
    (:func:`_check_profile_crossing`) are inner-fit failures (ADR 0019).  If
    no refit fails and no sign change is observed within the bracket budget,
    ``strict=True`` raises :class:`RuntimeError` with the largest ``|f|``
    observed and the widest bracket multiplier tried; ``strict=False`` warns
    and returns ``-inf`` (lower side) or ``inf`` (upper side), so a single
    un-bracketable parameter does not abort the whole call.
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
            raise InnerFitFailure(
                f"the verified refit at the fitted value "
                f"theta[{j}]={anchor:.6g} does not reach the fitted "
                f"log-likelihood (likelihood-ratio excess {f_anchor:.6g} "
                f"over the critical value, expected at most "
                f"{anchor_max:.6g}): it left the fitted basin"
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
    # one whose refit failed, with its failure. Once a refit has failed, the
    # search bisects between the two.
    inner = anchor
    failed: tuple[float, InnerFitFailure] | None = None
    for k in range(1, _PROFILE_BRACKET_MAX_DOUBLINGS + 1):
        at_bound = False
        if failed is not None:
            endpoint = 0.5 * (inner + failed[0])
        else:
            mult = _PROFILE_BRACKET_INIT * (2.0 ** (k - 1))
            widest_mult = mult
            endpoint = anchor + sign * mult * step
            if bound is not None and sign * (endpoint - bound) >= 0.0:
                endpoint, at_bound = float(bound), True
        try:
            f_end = f_known(endpoint)
        except InnerFitFailure as exc:
            if failed is None:
                # Decision 6: without a valid refit at θ̂_j there is nothing
                # to retreat to, and the side fails with this point's failure.
                try:
                    check_anchor()
                except InnerFitFailure:
                    return _handle_inner_failure(
                        exc, j=j, side=side, strict=strict, warning=warning
                    )
            failed = endpoint, exc
            continue
        if abs(f_end) > best_abs_f:
            best_abs_f = abs(f_end)
        if f_end > 0.0:
            break
        if at_bound:
            # The likelihood ratio at the end of the range is still below the
            # critical value: the interval ends at the bound.
            return endpoint
        inner = endpoint
    else:
        if failed is not None:
            # Decision 8: ±inf would hide the failed refits.
            last = failed[1]
            exhausted = InnerFitFailure(
                f"a bracket refit failed, and no point closer to "
                f"theta[{j}]={anchor:.6g} reached the likelihood-ratio "
                f"critical value within "
                f"{_PROFILE_BRACKET_MAX_DOUBLINGS} bracket steps; "
                f"the closest failure: {last.diagnostic}"
            )
            exhausted.__cause__ = last.__cause__
            return _handle_inner_failure(
                exhausted, j=j, side=side, strict=strict, warning=warning
            )
        msg = (
            f"Profile-CI bracket search for parameter {j} on the "
            f"{side} side did not change sign after "
            f"{_PROFILE_BRACKET_MAX_DOUBLINGS} doublings (widest "
            f"bracket multiplier {widest_mult:.6g}·se); the largest "
            f"|f| observed was {best_abs_f:.6g}. The Wald SE may be "
            f"too small to span the LR critical value, or theta_[{j}] "
            f"may lie on a constraint boundary — try checking "
            f"model.standard_errors()[{j}] and "
            f"model.confint(type='wald')."
        )
        if strict:
            raise RuntimeError(msg)
        warnings.warn(msg, warning, stacklevel=2)
        return -np.inf if side == "lower" else np.inf
    lo, hi = (endpoint, anchor) if side == "lower" else (anchor, endpoint)
    try:
        check_anchor()
        root = float(brentq(f_known, lo, hi, xtol=_PROFILE_BRENTQ_XTOL))
        _check_profile_crossing(f_known, known, root, anchor=anchor, j=j)
        return root
    except InnerFitFailure as exc:
        return _handle_inner_failure(
            exc, j=j, side=side, strict=strict, warning=warning
        )


def _check_profile_crossing(
    f: Callable[[float], float],
    known: dict[float, float],
    root: float,
    *,
    anchor: float,
    j: int,
) -> None:
    """Refuse a root where ``f`` jumps over zero (ADR 0019).

    Where the pinned likelihood has several local maxima, refits on the two
    sides of some ``v`` can settle in different ones.  ``f`` then jumps there,
    and ``brentq`` converges onto the jump, which lies closer to ``θ̂_j`` than
    the crossing of the better maximum.

    ``known`` holds every evaluated ``f``.  The test is the inner side's
    ``f ≤ 0`` next to the root, the distance the better maximum still has to
    its own crossing: brentq returns the end of its last bracket with the
    smaller ``|f|``, so a jump from −3 to 0.05 looks like a crossing at the
    root itself.  ``f ≥ −_PROFILE_JUMP_TOL`` there passes with no further
    refit.  A lower value is also what a continuous but steep ``f`` leaves at
    brentq's absolute tolerance, so the bracket is shrunk about a thousandfold
    first; only what survives is a jump.

    Raises
    ------
    InnerFitFailure
        If ``f`` jumps at ``root``, or a refit of the finer search fails.
    """

    def nearest(v: float) -> tuple[float, float]:
        inner = min((u for u in known if known[u] <= 0.0), key=lambda u: abs(u - v))
        outer = min((u for u in known if known[u] > 0.0), key=lambda u: abs(u - v))
        return inner, outer

    inner, outer = nearest(root)
    if known[inner] >= -_PROFILE_JUMP_TOL:
        return
    xtol = max(
        1e-3 * min(_PROFILE_BRENTQ_XTOL, abs(outer - anchor)),
        4.0 * float(np.finfo(np.float64).eps) * max(1.0, abs(root)),
    )
    inner, outer = nearest(float(brentq(f, inner, outer, xtol=xtol)))
    if known[inner] >= -_PROFILE_JUMP_TOL:
        return
    raise InnerFitFailure(
        f"the profile jumps at theta[{j}]={inner:.6g}: the likelihood "
        f"ratio minus its critical value goes from {known[inner]:.3g} to "
        f"{known[outer]:.3g} there, so pinned refits on the two sides "
        f"reach different local maxima and this is not an endpoint "
        f"(expected at least -{_PROFILE_JUMP_TOL:g} before the "
        f"crossing)"
    )


def _handle_inner_failure(
    exc: InnerFitFailure,
    *,
    j: int,
    side: Side,
    strict: bool,
    warning: type[Warning],
) -> float:
    """The side's endpoint, or error, for an :class:`InnerFitFailure`.

    ``strict=True`` raises :class:`RuntimeError`, chained from the optimiser's
    own error when the refit raised one and from ``exc`` otherwise;
    ``strict=False`` warns and returns ``NaN``.  No endpoint is built from an
    unverified refit.
    """
    msg = (
        f"Profile-CI inner-fit failure for parameter {j} on the "
        f"{side} side: {exc.diagnostic}"
    )
    if strict:
        cause = exc if exc.__cause__ is None else exc.__cause__
        raise RuntimeError(msg) from cause
    warnings.warn(msg, warning, stacklevel=3)
    return float("nan")
