"""Test-only first-order gates ported from solver-correctness-audit/checker.py.

Use L = f/W - lambda.T @ c - mu.T @ g, with free equality multipliers and
nonnegative inequality multipliers. Rows use fixed canonical coordinates
(D = identity); bounds and pins must be supplied as rows too. Nonlinear scales
use the saved common anchor, never the returned point. The caller supplies a
calibrated independent value/gradient oracle (see _likelihood_oracle).

Acceptance certifies smooth first-order gates only, not full audit acceptance
or a local/global minimum. Rank-deficient, activity-sensitive and nonsmooth
certificates remain inconclusive. No mltpy or research imports are needed.

Beside this strict ``check`` sit two certificates. Both apply the same gates
minus only the rank veto, and both read their class from the problem
definition; outside it they say ``out of class``, whatever the residuals.

- The convex KKT certificate of ADR 0009 (``certify_convex``) applies only when
  the definition proves the objective convex with affine rows.
- The MFCQ certificate of ADR 0011 (``certify_mfcq``) applies to any objective
  smooth on its feasible set, and also requires the Mangasarian–Fromovitz
  constraint qualification with a calibrated LP margin at every threshold.

``accept`` records all three verdicts: a point is accepted when the strict
verdict is ``accepted`` or either certificate's is ``certified``. No verdict
bounds the objective gap, and none claims a local or global minimum.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import _likelihood_oracle as O
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog, lsq_linear

type Arr = NDArray[np.float64]
type Objective = Callable[[Arr], tuple[float, Arr]]
type Nonlinear = Callable[[Arr], tuple[Arr, Arr]]
# Heterogeneous evidence records retain the audit's diagnostic field names.
type Record = dict[str, Any]

GATES = {
    "same_param_F": 1e-9,
    "grad_atol": 1e-7,
    "grad_rtol": 1e-6,
    "primal": 1e-8,
    "dual": 1e-8,
    "stationarity": 1e-6,
    "complementarity": 1e-6,
}
SLACK_THRESHOLDS = (1e-8, 1e-7, 1e-6)
# An observation whose h lies within the primal-feasibility tolerance of 0 is on
# the exponential h = 0 kink (the same band as ADR 0011, Decision 1).
KINK_BAND = GATES["primal"]


@dataclass(frozen=True)
class Quadratic:
    """Definition of an analytic objective with constant Hessian ``H``.

    States closed-form calibration problems that the likelihood oracle does
    not cover; ``H = 0`` is a linear objective. The caller's oracle must
    evaluate an objective of this form. It is convex exactly when ``H`` is
    symmetric positive semidefinite.
    """

    H: Arr


# The independent definition of the problem the oracle evaluates. Both
# certificates read their class from it, never from library state, and trust
# the caller to attach the definition its oracle was built from.
type Definition = O.Design | O.InteractionDesign | O.OrdinalDesign | Quadratic


def _n_coefficients(definition: Definition) -> int:
    if isinstance(definition, Quadratic):
        H = definition.H
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError(
                f"Quadratic definition needs a square H, received shape {H.shape}"
            )
        return int(H.shape[0])
    if isinstance(definition, O.Design):
        return definition.n_theta
    if isinstance(definition, O.InteractionDesign):
        qs = 0 if definition.Xs is None else definition.Xs.shape[1]
        return definition.pq + qs
    qd = 0 if definition.X is None else definition.X.shape[1]
    return definition.K - 1 + qd


@dataclass
class Problem:
    """Original weighted objectives and independently constructed constraints."""

    W: float
    f_lib: Objective
    f_ind: Objective
    A: Arr  # A @ theta >= b, including bounds
    b: Arr
    C: Arr  # C @ theta = d, including pins
    d: Arr
    anchor: Arr
    nl: Nonlinear | None = None
    nonsmooth: bool = False
    definition: Definition | None = None
    s_lin: Arr = field(init=False)
    s_eq: Arr = field(init=False)
    s_nl: Arr = field(init=False)

    def __post_init__(self) -> None:
        if not np.isfinite(self.W) or self.W <= 0:
            raise ValueError(f"W must be finite and positive, received {self.W}")
        if (
            self.anchor.ndim != 1
            or not self.anchor.size
            or not np.isfinite(self.anchor).all()
        ):
            raise ValueError("anchor must be a nonempty finite vector")
        for matrix, rhs in ((self.A, self.b), (self.C, self.d)):
            if rhs.ndim != 1 or matrix.shape != (rhs.size, self.anchor.size):
                raise ValueError("Constraint rows must match rhs and anchor dimensions")
            if not (np.isfinite(matrix).all() and np.isfinite(rhs).all()):
                raise ValueError("Constraint rows and rhs must be finite")
        if self.definition is not None:
            k = _n_coefficients(self.definition)
            if k != self.anchor.size:
                raise ValueError(
                    f"definition has {k} coefficients, anchor has {self.anchor.size}"
                )
        self.s_lin = np.maximum.reduce(
            [np.ones(self.b.size), np.abs(self.b), np.abs(self.A).sum(axis=1)]
        )
        self.s_eq = np.maximum.reduce(
            [np.ones(self.d.size), np.abs(self.d), np.abs(self.C).sum(axis=1)]
        )
        self.s_nl = np.zeros(0)
        if self.nl is not None:
            g0, J0 = self.nl(self.anchor)
            if (
                g0.ndim != 1
                or J0.shape != (g0.size, self.anchor.size)
                or not (np.isfinite(g0).all() and np.isfinite(J0).all())
            ):
                raise ValueError(
                    "Nonlinear anchor values/Jacobian must be finite and aligned"
                )
            self.s_nl = np.maximum.reduce(
                [np.ones(g0.size), np.abs(g0), np.abs(J0).sum(axis=1)]
            )

    def ineq(self, theta: Arr) -> tuple[Arr, Arr, Arr]:
        """Raw slacks, normalized slacks and normalized Jacobian."""
        raw = self.A @ theta - self.b
        g, J = raw / self.s_lin, self.A / self.s_lin[:, None]
        if self.nl is not None:
            gn, Jn = self.nl(theta)
            if gn.shape != self.s_nl.shape or Jn.shape != (gn.size, theta.size):
                raise ValueError(
                    "Nonlinear values/Jacobian must match anchor dimensions"
                )
            raw = np.concatenate([raw, gn])
            g = np.concatenate([g, gn / self.s_nl])
            J = np.vstack([J, Jn / self.s_nl[:, None]])
        return raw, g, J


def check(prob: Problem, theta: Arr) -> Record:
    """Refit multipliers at every activity threshold; never use solver status."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != prob.anchor.shape:
        raise ValueError("theta must have the same shape as anchor")
    if not np.isfinite(theta).all():
        return {"verdict": "rejected", "reasons": ["nonfinite returned parameters"]}
    try:
        f_ind, g_ind = prob.f_ind(theta)
    except Exception as exc:
        return {"verdict": "inconclusive", "reasons": [f"oracle raised {exc!r}"]}
    if not np.isfinite(f_ind):
        return {"verdict": "rejected", "reasons": ["independent NLL not finite"]}
    try:
        f_lib, g_lib = prob.f_lib(theta)
    except Exception as exc:
        return {"verdict": "rejected", "reasons": [f"library NLL raised {exc!r}"]}
    rec: Record = {"F_ind": f_ind / prob.W, "F_lib": f_lib / prob.W}
    rec["same_param_dF"] = abs(f_ind / prob.W - f_lib / prob.W)
    if not np.isfinite(f_lib) or rec["same_param_dF"] > GATES["same_param_F"]:
        return {
            **rec,
            "verdict": "rejected",
            "reasons": ["same-parameter NLL mismatch"],
        }
    G, G_ind = g_lib / prob.W, g_ind / prob.W
    if G.shape != theta.shape or G_ind.shape != theta.shape:
        raise ValueError("Library and oracle gradients must match theta dimensions")
    err = np.abs(G - G_ind)
    tol = GATES["grad_atol"] + GATES["grad_rtol"] * np.maximum(np.abs(G), np.abs(G_ind))
    rec["grad_err_max"] = float(err.max())
    if not (np.isfinite(G).all() and np.isfinite(G_ind).all() and np.all(err <= tol)):
        return {
            **rec,
            "verdict": "inconclusive",
            "reasons": ["library gradient disagrees with oracle"],
        }
    try:
        raw, g, J = prob.ineq(theta)
        ceq_raw = prob.C @ theta - prob.d
        ceq, Cn = ceq_raw / prob.s_eq, prob.C / prob.s_eq[:, None]
        if not all(np.isfinite(a).all() for a in (g, J, ceq, Cn)):
            raise ValueError("nonfinite constraint values/Jacobian")
    except Exception as exc:
        return {
            **rec,
            "verdict": "inconclusive",
            "reasons": [f"constraint evaluation raised {exc!r}"],
        }
    rec.update(
        raw_slack=raw, raw_equality=ceq_raw, normalized_slack=g, normalized_equality=ceq
    )
    rec["primal_viol"] = float(
        max(np.max(-g, initial=0.0), np.max(np.abs(ceq), initial=0.0))
    )
    if rec["primal_viol"] > GATES["primal"]:
        return {**rec, "verdict": "rejected", "reasons": ["primal violation > 1e-8"]}
    if prob.nonsmooth:
        return {
            **rec,
            "verdict": "inconclusive",
            "reasons": ["smooth gates do not apply at a kink"],
        }
    per: dict[str, Record] = {}
    try:
        for tau in SLACK_THRESHOLDS:
            act = g <= tau
            M = np.hstack([Cn.T, J[act].T])
            lower = np.r_[np.full(Cn.shape[0], -np.inf), np.zeros(int(act.sum()))]
            z = np.zeros(M.shape[1])
            if M.shape[1]:
                sol = lsq_linear(M, G, bounds=(lower, np.inf), method="bvls", tol=1e-14)
                if not sol.success or not np.isfinite(sol.x).all():
                    raise RuntimeError("BVLS multiplier refit failed")
                z = sol.x
            mu = z[Cn.shape[0] :]
            r = G - M @ z
            sv = np.linalg.svd(M, compute_uv=False)
            rank_tol = (
                100 * np.finfo(float).eps * max(M.shape) * (sv[0] if sv.size else 0)
            )
            ranks = [int(np.sum(sv > rank_tol * factor)) for factor in (1, 10, 0.1)]
            comp = np.abs(mu * g[act])
            stationarity = float(np.max(np.abs(r)))
            dual = float(np.max(-mu, initial=0.0))
            per[f"{tau:g}"] = {
                "n_active": int(act.sum()),
                "active": np.flatnonzero(act),
                "lambda_eq": z[: Cn.shape[0]],
                "mu_ineq": mu,
                "stationarity": stationarity,
                "dual_viol": dual,
                "complementarity_sum": float(comp.sum()),
                "complementarity_max": float(comp.max(initial=0.0)),
                "singular_values": sv,
                "rank": ranks[0],
                "rank_x10": ranks[1:],
                "regular": all(rank == M.shape[1] for rank in ranks),
                "pass": bool(
                    stationarity <= GATES["stationarity"]
                    and dual <= GATES["dual"]
                    and comp.sum() <= GATES["complementarity"]
                ),
            }
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {
            **rec,
            "per_threshold": per,
            "verdict": "inconclusive",
            "reasons": [f"multiplier/rank check raised {exc!r}"],
        }
    rec["per_threshold"] = per
    rec["stationarity"] = per["1e-07"]["stationarity"]
    rec["complementarity"] = per["1e-07"]["complementarity_sum"]
    passes = [v["pass"] for v in per.values()]
    if not all(v["regular"] for v in per.values()):
        verdict, reasons = (
            "inconclusive",
            ["rank-deficient or rank-sensitive active Jacobian"],
        )
    elif all(passes):
        verdict, reasons = "accepted", []
    elif any(passes):
        verdict, reasons = "inconclusive", ["pass/fail depends on activity threshold"]
    else:
        verdict, reasons = (
            "rejected",
            ["first-order gates fail at every activity threshold"],
        )
    return {**rec, "verdict": verdict, "reasons": reasons}


# ---------------------------------------------------------------------------
# Convex KKT certificate (ADR 0009)
# ---------------------------------------------------------------------------


def _weights(d: O.Design | O.InteractionDesign) -> Arr:
    n = d.n if isinstance(d, O.Design) else len(d.a)
    return np.ones(n) if d.weights is None else np.asarray(d.weights, np.float64)


def _structural_class(prob: Problem) -> list[str]:
    """Reasons the problem lies outside the convex class; empty when inside.

    The class is ADR 0009's: an exponential, unscaled, untruncated shift or
    interaction likelihood whose positive-weight rows are exact or
    right-censored, or an analytic quadratic with a positive semidefinite
    Hessian, under affine rows only (monotonicity, support, bounds, pins).
    """
    reasons = []
    if prob.nl is not None:
        reasons.append("nonlinear constraint rows")
    if prob.nonsmooth:
        reasons.append("objective declared nonsmooth")
    d = prob.definition
    if d is None:
        return [*reasons, "no problem definition"]
    if isinstance(d, Quadratic):
        H = d.H
        # Exact symmetry and no negative computed eigenvalue: no tolerance.
        if not (
            np.isfinite(H).all()
            and np.array_equal(H, H.T)
            and np.linalg.eigvalsh(H).min() >= 0
        ):
            reasons.append("quadratic Hessian is not symmetric positive semidefinite")
        return reasons
    if isinstance(d, O.OrdinalDesign):
        return [*reasons, "ordinal likelihood"]
    if d.link != "exponential":
        reasons.append(f"base distribution {d.link!r}, not exponential")
    if d.Xs is not None and d.Xs.shape[1]:
        reasons.append("scaled")
    w = _weights(d)
    if not (np.isfinite(w).all() and np.all(w >= 0)):
        reasons.append("weights are not finite and nonnegative")
    if isinstance(d, O.Design):
        positive = w > 0
        # The oracle's own row classification (row_loglik).
        exact = np.isfinite(d.exact)
        right = ~exact & np.isfinite(d.lower) & ~np.isfinite(d.upper)
        other = int(np.sum(positive & ~exact & ~right))
        if other:
            reasons.append(
                f"{other} positive-weight rows are neither exact nor right-censored"
            )
        tl = np.full(d.n, -np.inf) if d.tl is None else d.tl
        tu = np.full(d.n, np.inf) if d.tu is None else d.tu
        truncated = int(np.sum(positive & (np.isfinite(tl) | np.isfinite(tu))))
        if truncated:
            reasons.append(f"{truncated} positive-weight rows are truncated")
    return reasons


def _observation_h(d: O.Design | O.InteractionDesign, theta: Arr) -> Arr:
    """Unscaled h at every positive-weight observation, as the oracle evaluates it.

    Exact rows at the observation, right-censored rows at their lower endpoint
    (clipped to the support, as ``_likelihood_oracle._h_at`` does).
    """
    if isinstance(d, O.InteractionDesign):
        Th = theta[: d.pq].reshape(d.a.shape[1], d.bx.shape[1])
        h = np.einsum("ij,jk,ik->i", d.a, Th, d.bx)
    else:
        y = np.where(np.isfinite(d.exact), d.exact, np.clip(d.lower, *d.support))
        B, _ = O.bernstein(y, d.order, d.support)
        h = B @ theta[: d.p]
        if d.X is not None:
            h = h + d.X @ theta[d.p : d.p + d.X.shape[1]]
    if d.offset is not None:
        h = h + d.offset
    return np.asarray(h[_weights(d) > 0], dtype=np.float64)


def _convex_verdict(prob: Problem, theta: Arr, strict: Record) -> Record:
    """The certificate's verdict, given the strict record at the same point."""
    reasons = _structural_class(prob)
    if reasons:
        return {"verdict": "out of class", "reasons": reasons}
    rec: Record = {}
    d = prob.definition
    if isinstance(d, O.Design | O.InteractionDesign) and np.isfinite(theta).all():
        h = _observation_h(d, theta)
        rec["min_observation_h"] = float(np.min(h))
        # A NaN h is not strictly inside the support either.
        on_kink = int(np.sum(~(h > KINK_BAND)))
        if on_kink:
            return {
                **rec,
                "verdict": "out of class",
                "reasons": [
                    f"{on_kink} positive-weight observations have h <= {KINK_BAND:g}: "
                    "on the h = 0 kink or outside the support"
                ],
            }
    # The strict gates, minus only its rank veto: oracle agreement and primal
    # feasibility must pass before any threshold is evaluated.
    per = strict.get("per_threshold", {})
    rec["residual_pass"] = {tau: bool(row["pass"]) for tau, row in per.items()}
    if len(per) < len(SLACK_THRESHOLDS):
        return {**rec, "verdict": "not certified", "reasons": list(strict["reasons"])}
    failed = [tau for tau, ok in rec["residual_pass"].items() if not ok]
    if failed:
        return {
            **rec,
            "verdict": "not certified",
            "reasons": [f"first-order gates fail at tau = {', '.join(failed)}"],
        }
    return {**rec, "verdict": "certified", "reasons": []}


def certify_convex(prob: Problem, theta: Arr) -> Record:
    """Convex KKT certificate: ``certified``, ``not certified`` or ``out of class``.

    For a convex objective under affine rows, KKT conditions with nonnegative
    multipliers over every original row prove a global minimum, with no
    constraint qualification, row independence or multiplier uniqueness
    (Boyd & Vandenberghe §5.5.3; ADR 0009). ``certified`` needs every gate of
    ``check`` at every activity threshold; ranks and singular values stay
    diagnostics in the strict record. Floating-point residuals do not bound
    the objective gap, and no such bound is claimed.
    """
    theta = np.asarray(theta, dtype=np.float64)
    reasons = _structural_class(prob)
    if reasons:
        return {"verdict": "out of class", "reasons": reasons}
    return _convex_verdict(prob, theta, check(prob, theta))


# ---------------------------------------------------------------------------
# MFCQ certificate (ADR 0011)
# ---------------------------------------------------------------------------

# Floor on the LP margin t* (see ``certify_mfcq``), calibrated in #236: the
# adversaries sit at 0 and 1e-6, every point certified in calibration at
# t* >= 0.097 (ADR 0011 amendment; implementation notes, test-side acceptance).
MFCQ_FLOOR = 1e-3
# HiGHS's default feasibility tolerance (1e-7) is loose against the gates.
LP_OPTIONS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


def _exact_h(d: O.Design | O.InteractionDesign, theta: Arr) -> Arr:
    """h at every positive-weight exact row, scaling included, as in the oracle."""
    keep = _weights(d) > 0
    if isinstance(d, O.InteractionDesign):
        Th = theta[: d.pq].reshape(d.a.shape[1], d.bx.shape[1])
        h = np.einsum("ij,jk,ik->i", d.a[keep], Th, d.bx[keep])
        if d.Xs is not None:
            h = h * np.exp(0.5 * (d.Xs[keep] @ theta[d.pq :]))
    else:
        keep &= np.isfinite(d.exact)
        qd = 0 if d.X is None else d.X.shape[1]
        B, _ = O.bernstein(d.exact[keep], d.order, d.support)
        h = B @ theta[: d.p]
        if d.Xs is not None:
            h = h * np.exp(0.5 * (d.Xs[keep] @ theta[d.p + qd :]))
        if d.X is not None:
            h = h + d.X[keep] @ theta[d.p : d.p + qd]
    if d.offset is not None:
        h = h + d.offset[keep]
    return np.asarray(h, dtype=np.float64)


def _smooth_class(prob: Problem, theta: Arr) -> list[str]:
    """Reasons the objective may not be smooth on the feasible set; empty if it is.

    The class is ADR 0011's: any analytic quadratic, or any likelihood of the
    oracle (any base, censoring, truncation, scaling, shift or interaction)
    under linear or nonlinear rows. Censored exponential terms are smooth on
    the feasible set through the oracle's feasible-side derivative. The
    exceptions are a positive-weight exact Laplace row on its h = 0 kink and
    exponential ordinal cutpoints, which no support row places on one side of
    the kink (``_likelihood_oracle.OrdinalDesign``). Censored Laplace terms are
    continuously differentiable and stay in class.
    """
    reasons = ["objective declared nonsmooth"] if prob.nonsmooth else []
    d = prob.definition
    if d is None:
        return [*reasons, "no problem definition"]
    if isinstance(d, Quadratic):
        if not np.isfinite(d.H).all():
            reasons.append("quadratic Hessian is not finite")
        return reasons
    if isinstance(d, O.OrdinalDesign):
        w = np.ones(len(d.level)) if d.weights is None else np.asarray(d.weights)
    else:
        w = _weights(d)
    if not (np.isfinite(w).all() and np.all(w >= 0)):
        reasons.append("weights are not finite and nonnegative")
    if isinstance(d, O.OrdinalDesign):
        if d.link == "exponential":
            reasons.append("exponential ordinal cutpoints have no support row")
        return reasons
    if d.link == "laplace" and np.isfinite(theta).all():
        # A NaN h is not off the kink either.
        on_kink = int(np.sum(~(np.abs(_exact_h(d, theta)) > KINK_BAND)))
        if on_kink:
            reasons.append(
                f"{on_kink} positive-weight exact Laplace rows have |h| <= "
                f"{KINK_BAND:g}: on the h = 0 kink"
            )
    return reasons


def _full_column_rank(M: Arr) -> tuple[int, bool]:
    """The strict checker's rank rule: rank, and full rank at every cut-off."""
    if not M.shape[1]:
        return 0, True
    sv = np.linalg.svd(M, compute_uv=False)
    tol = 100 * np.finfo(float).eps * max(M.shape) * (sv[0] if sv.size else 0)
    ranks = [int(np.sum(sv > tol * factor)) for factor in (1, 10, 0.1)]
    return ranks[0], all(rank == M.shape[1] for rank in ranks)


def _mfcq_margin(J_active: Arr, Z: Arr, identity: bool) -> Record:
    """The LP margin t* over directions d = Z u with -1 <= d <= 1.

    t* = max{t : J_active d >= t}. The returned ``t_star`` is recomputed from
    the LP's direction, rescaled into the box, so it never exceeds the margin
    that direction attains.
    """
    n, k = Z.shape
    m = J_active.shape[0]
    if not m:
        return {"t_star": np.inf, "lp_status": None}
    if not k:  # the equality rows fix every coordinate: d = 0
        return {"t_star": 0.0, "lp_status": None}
    JZ = J_active @ Z
    A_ub = np.hstack([-JZ, np.ones((m, 1))])
    b_ub = np.zeros(m)
    bounds: list[tuple[float | None, float | None]]
    if identity:
        bounds = [(-1.0, 1.0)] * k + [(None, None)]
    else:
        box = np.hstack([np.vstack([Z, -Z]), np.zeros((2 * n, 1))])
        A_ub, b_ub = np.vstack([A_ub, box]), np.r_[b_ub, np.ones(2 * n)]
        bounds = [(None, None)] * (k + 1)
    c = np.r_[np.zeros(k), -1.0]
    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options=LP_OPTIONS
    )
    if res.status != 0 or res.x is None or not np.isfinite(res.x).all():
        return {"t_star": np.nan, "lp_status": int(res.status)}
    direction = Z @ res.x[:k]
    direction = direction / max(1.0, float(np.max(np.abs(direction))))
    return {
        "t_star": float(np.min(J_active @ direction)),
        "lp_status": 0,
        "lp_value": float(-res.fun),
        "direction": direction,
    }


def _mfcq_rows(prob: Problem, theta: Arr) -> Record:
    """Equality independence and the LP margin at every activity threshold."""
    _, g, J = prob.ineq(theta)
    Cn = prob.C / prob.s_eq[:, None]
    rank, independent = _full_column_rank(Cn.T)
    if Cn.shape[0]:
        Z = np.linalg.svd(Cn)[2][rank:].T
    else:
        Z = np.eye(theta.size)
    rec: Record = {"equality_rank": rank, "equality_independent": independent}
    per: dict[str, Record] = {}
    for tau in SLACK_THRESHOLDS:
        act = g <= tau
        margin = _mfcq_margin(J[act], Z, identity=not Cn.shape[0])
        per[f"{tau:g}"] = {
            "n_active": int(act.sum()),
            **margin,
            "pass": bool(independent and margin["t_star"] >= MFCQ_FLOOR),
        }
    rec["per_threshold"] = per
    return rec


def _mfcq_verdict(prob: Problem, theta: Arr, strict: Record) -> Record:
    """The certificate's verdict, given the strict record at the same point."""
    reasons = _smooth_class(prob, theta)
    if reasons:
        return {"verdict": "out of class", "reasons": reasons}
    per = strict.get("per_threshold", {})
    rec: Record = {
        "residual_pass": {tau: bool(row["pass"]) for tau, row in per.items()}
    }
    # Oracle agreement and primal feasibility come first, as in the strict gates.
    if len(per) < len(SLACK_THRESHOLDS):
        return {**rec, "verdict": "not certified", "reasons": list(strict["reasons"])}
    rows = _mfcq_rows(prob, theta)
    rec.update(
        equality_rank=rows["equality_rank"],
        equality_independent=rows["equality_independent"],
        mfcq=rows["per_threshold"],
        t_star={tau: row["t_star"] for tau, row in rows["per_threshold"].items()},
    )
    reasons = []
    failed = [tau for tau, ok in rec["residual_pass"].items() if not ok]
    if failed:
        reasons.append(f"first-order gates fail at tau = {', '.join(failed)}")
    if not rows["equality_independent"]:
        reasons.append("equality and pin gradients are linearly dependent")
    low = [
        tau
        for tau, row in rows["per_threshold"].items()
        if not row["t_star"] >= MFCQ_FLOOR  # a NaN margin fails too
    ]
    if low:
        reasons.append(f"MFCQ margin t* < {MFCQ_FLOOR:g} at tau = {', '.join(low)}")
    verdict = "not certified" if reasons else "certified"
    return {**rec, "verdict": verdict, "reasons": reasons}


def certify_mfcq(prob: Problem, theta: Arr) -> Record:
    """MFCQ certificate: ``certified``, ``not certified`` or ``out of class``.

    For an objective smooth on its feasible set, the Mangasarian–Fromovitz
    constraint qualification at a point makes the KKT conditions necessary
    for a local minimum and the multiplier set compact, whatever the rank of
    the active rows. ``certified`` needs every gate of ``check`` at every
    activity threshold, minus only its rank veto, and MFCQ at each threshold:

    - the equality and pin rows (all active) have full rank under the strict
      checker's rank rule;
    - t* = max{t : a_i·d >= t on the active normalised inequality rows,
      C d = 0, -1 <= d <= 1} is at least ``MFCQ_FLOOR``.

    The normalised rows of ``Problem`` have ‖a_i‖₁ <= 1 (nonlinear rows at the
    anchor), so t* is a scale-free margin of at most about 1. Any multipliers
    that meet stationarity then satisfy
    Σμ <= (‖G‖₁ + ‖r‖₁) / t* for gradient G and residual r, which is what
    keeps the residual gates meaningful when the active rows are dependent.
    Ranks, singular values and t* are diagnostics.

    Notes
    -----
    This is first-order evidence only: it does not claim a local or global
    minimum (a saddle can be certified), and it establishes no objective-gap
    bound (ADR 0011, Decision 5).
    """
    theta = np.asarray(theta, dtype=np.float64)
    # ``check`` validates theta before the class reads h from it.
    return _mfcq_verdict(prob, theta, check(prob, theta))


def accept(prob: Problem, theta: Arr) -> Record:
    """All three verdicts at one point, and whether together they accept it.

    A point is accepted when the strict verdict is ``accepted``, the convex
    KKT certificate's is ``certified`` or the MFCQ certificate's is
    ``certified``.
    """
    theta = np.asarray(theta, dtype=np.float64)
    strict = check(prob, theta)
    convex = _convex_verdict(prob, theta, strict)
    mfcq = _mfcq_verdict(prob, theta, strict)
    accepted = (
        strict["verdict"] == "accepted"
        or convex["verdict"] == "certified"
        or mfcq["verdict"] == "certified"
    )
    return {"accepted": accepted, "strict": strict, "convex": convex, "mfcq": mfcq}
