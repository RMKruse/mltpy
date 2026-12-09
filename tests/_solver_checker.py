"""Test-only first-order gates ported from solver-correctness-audit/checker.py.

Use L = f/W - lambda.T @ c - mu.T @ g, with free equality multipliers and
nonnegative inequality multipliers. Rows use fixed canonical coordinates
(D = identity); bounds and pins must be supplied as rows too. Nonlinear scales
use the saved common anchor, never the returned point. The caller supplies a
calibrated independent value/gradient oracle (see _likelihood_oracle).

Acceptance certifies smooth first-order gates only, not full audit acceptance
or a local/global minimum. Rank-deficient, activity-sensitive and nonsmooth
certificates remain inconclusive. No mltpy or research imports are needed.

Beside this strict ``check`` sit three certificates. Each reads its class from
the problem definition; outside it, it says ``out of class``, whatever the
residuals.

- The convex KKT certificate of ADR 0009 (``certify_convex``) applies only when
  the definition proves the objective convex with affine rows.
- The MFCQ certificate of ADR 0011 (``certify_mfcq``) applies to any objective
  smooth on its feasible set, and also requires the Mangasarian–Fromovitz
  constraint qualification with a calibrated LP margin at every threshold.
- The kink certificate of ADR 0017 (``certify_kink``) applies to Laplace
  likelihoods and the analytic ``QuadraticKink`` at a point with kink rows
  (exact rows within the activity threshold of h = 0). It checks Clarke
  stationarity: the smooth part's gradient, kink rows with weights in
  [−1, 1], and a constraint qualification on the constraint rows only.

The first two apply the strict gates minus only the rank veto. ``accept``
records all four verdicts: a point is accepted when the strict verdict is
``accepted`` or any certificate's is ``certified``. No verdict bounds the
objective gap, and none claims a local or global minimum.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import _likelihood_oracle as O
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, linprog, lsq_linear, milp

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


@dataclass(frozen=True)
class QuadraticKink:
    """Definition of an analytic kink objective, for calibration (ADR 0017).

    The total objective is ``f(θ) = ½ θᵀHθ + gᵀθ + Σᵢ wᵢ |aᵢᵀθ − cᵢ|``, with
    ``Problem.W`` its weight sum. Row i plays an exact Laplace row with
    ``hᵢ = aᵢᵀθ − cᵢ``. The caller's oracle must evaluate this objective;
    ``objective`` does, taking ``sign(0) = 0`` on the kink as the library does.
    """

    H: Arr
    g: Arr
    a: Arr
    c: Arr
    w: Arr

    def __post_init__(self) -> None:
        p = self.g.size
        if self.g.ndim != 1 or self.H.shape != (p, p):
            raise ValueError(
                f"QuadraticKink needs H of shape (p, p) and g of shape (p,), "
                f"received {self.H.shape} and {self.g.shape}"
            )
        m = self.c.size
        if self.c.ndim != 1 or self.a.shape != (m, p) or self.w.shape != (m,):
            raise ValueError(
                f"QuadraticKink needs a of shape (m, {p}), c and w of shape (m,), "
                f"received {self.a.shape}, {self.c.shape} and {self.w.shape}"
            )

    def objective(self, theta: Arr) -> tuple[float, Arr]:
        """The total value and a gradient, with ``sign(0) = 0`` on the kink."""
        h = self.a @ theta - self.c
        value = 0.5 * theta @ self.H @ theta + self.g @ theta + self.w @ np.abs(h)
        grad = self.H @ theta + self.g + self.a.T @ (self.w * np.sign(h))
        return float(value), np.asarray(grad, dtype=np.float64)


# The independent definition of the problem the oracle evaluates. The
# certificates read their class from it, never from library state, and trust
# the caller to attach the definition its oracle was built from.
type Definition = (
    O.Design | O.InteractionDesign | O.OrdinalDesign | Quadratic | QuadraticKink
)


def _n_coefficients(definition: Definition) -> int:
    if isinstance(definition, QuadraticKink):
        return int(definition.g.size)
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
    if isinstance(d, QuadraticKink):
        return [*reasons, "analytic kink objective is nonsmooth"]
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
    if isinstance(d, QuadraticKink):
        if not np.isfinite(d.H).all():
            reasons.append("quadratic Hessian is not finite")
        if not (np.isfinite(d.w).all() and np.all(d.w >= 0)):
            reasons.append("weights are not finite and nonnegative")
        if np.isfinite(theta).all():
            h = d.a[d.w > 0] @ theta - d.c[d.w > 0]
            on_kink = int(np.sum(~(np.abs(h) > KINK_BAND)))
            if on_kink:
                reasons.append(
                    f"{on_kink} positive-weight kink rows have |h| <= "
                    f"{KINK_BAND:g}: on the h = 0 kink"
                )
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


# ---------------------------------------------------------------------------
# Kink certificate (ADR 0017)
# ---------------------------------------------------------------------------

# A row's gradient is movable when its component in the null space of the
# equality and pin rows exceeds this share of its largest entry. Pins project
# a pinned coordinate out to rounding level (about 1e-16), far below it.
MOVABLE_RTOL = 1e-10


def _kink_rows(prob: Problem, theta: Arr) -> tuple[list[str], Record]:
    """The kink certificate's class, and the row data it is judged on.

    Returns out-of-class reasons (empty when in class) and, in class, every
    positive-weight exact row's h, ∇h (complex step) and weight, whether the
    row is movable, the weight sum, and the oracle's
    ``∇F_smooth`` over *all* those rows, by ``grad_richardson`` (ADR 0017,
    Decision 5).
    """
    d = prob.definition
    if d is None:
        return ["no problem definition"], {}
    if isinstance(d, QuadraticKink):
        w_all = d.w
    elif isinstance(d, O.Design | O.InteractionDesign) and d.link == "laplace":
        w_all = _weights(d)
    else:
        return ["not a Laplace likelihood or analytic kink objective"], {}
    if not (np.isfinite(w_all).all() and np.all(w_all >= 0)):
        return ["weights are not finite and nonnegative"], {}
    if not np.isfinite(theta).all():
        return [], {}
    if isinstance(d, QuadraticKink):
        rows = w_all > 0
        h = d.a[rows] @ theta - d.c[rows]
        Jh = d.a[rows]
        constant = np.abs(d.c[rows])
        Wd = prob.W
    else:
        rows = w_all > 0
        if isinstance(d, O.Design):
            rows &= np.isfinite(d.exact)
        h = np.real(O.kink_h(d, theta, rows)).astype(np.float64)
        Jh = O.kink_jacobian(d, theta, rows)
        constant = np.zeros(h.size) if d.offset is None else np.abs(d.offset[rows])
        Wd = d.W
    w = w_all[rows]
    near = ~(np.abs(h) > max(SLACK_THRESHOLDS))  # a NaN h is not off the kink
    if not near.any():
        return [
            f"no positive-weight exact row has |h| <= {max(SLACK_THRESHOLDS):g}"
        ], {}
    Cn = prob.C / prob.s_eq[:, None]
    rank, _ = _full_column_rank(Cn.T)
    Z = np.linalg.svd(Cn)[2][rank:].T if Cn.shape[0] else np.eye(theta.size)
    scale = np.max(np.abs(Jh), axis=1, initial=0.0)
    movable = np.max(np.abs(Jh @ Z), axis=1, initial=0.0) > MOVABLE_RTOL * scale
    if not (near & movable).any():
        return [
            f"every positive-weight exact row with |h| <= {max(SLACK_THRESHOLDS):g} "
            "is constant on the equality and pin rows"
        ], {}
    if not np.isfinite(h).all():
        return [], {"nonfinite_h": True}
    if isinstance(d, QuadraticKink):
        G_all = (d.H @ theta + d.g) / prob.W
    else:
        G_all = O.grad_richardson(
            lambda t: O.mean_nll_smooth(d, t, rows), np.asarray(theta, np.float64)
        )
    # The sign of h is unresolved where |h| is within rounding of 0 on either
    # side: γ_m bounds a length-m sum of products, |∇hᵢ|·|θ| + |constant|
    # bounds its absolute terms (the scaling column only adds to it), and the
    # factor 2 adds the library's error to the oracle's (#275).
    m_eps = (2 * theta.size + 10) * np.finfo(float).eps
    roundoff = 2 * m_eps / (1 - m_eps) * (np.abs(Jh) @ np.abs(theta) + constant)
    return [], {
        "h": h,
        "Jh": Jh,
        "w": w,
        "W": Wd,
        "movable": movable,
        "G_all": G_all,
        "roundoff": roundoff,
    }


def _roundoff_agreement(
    diff: Arr, k: Arr, sign: Arr, scale: Arr
) -> tuple[Arr, Arr] | None:
    """The library's signs on roundoff rows that best explain a gradient gap.

    ``diff`` is the library's smooth gradient less the oracle's, both taken
    with the oracle's sign ``sign`` on the roundoff rows ``k`` (rows wᵢ∇hᵢ/W).
    The library carries its own ``np.sign`` value σᵢ in place of sign(hᵢ)
    there, so ``diff ≈ Σ (σᵢ − sign(hᵢ)) kᵢ``. One HiGHS MILP finds
    σ ∈ {−1, 0, 1} minimising ``max |diff + Σ sign(hᵢ) kᵢ − Σ σᵢ kᵢ| / scale``.
    Integer σ forgives only another rounding of the sign; any other gradient
    error along kᵢ stays visible. Returns σ and the remaining gap, or
    ``None`` when the MILP fails.
    """
    r, n = k.shape
    target = (diff + sign @ k) / scale
    K = (k / scale).T
    # Variables (σ, t): minimise t subject to |target − K σ| <= t.
    rows = np.block([[K, -np.ones((n, 1))], [-K, -np.ones((n, 1))]])
    res = milp(
        np.r_[np.zeros(r), 1.0],
        integrality=np.r_[np.ones(r), 0.0],
        bounds=Bounds(np.r_[-np.ones(r), 0.0], np.r_[np.ones(r), np.inf]),
        constraints=LinearConstraint(rows, -np.inf, np.r_[target, -target]),
    )
    if res.status != 0 or res.x is None or not np.isfinite(res.x).all():
        return None
    sigma = np.clip(np.round(res.x[:r]), -1.0, 1.0)
    return sigma, diff - (sigma - sign) @ k


def _s_dimension(M: Arr, start: int) -> int:
    """Dimension of the affine set of s that the stationarity equations leave free.

    The rank of the s-block (columns from ``start``) of a null-space basis of
    ``M``: an upper bound on the dimension of the s-set, before the box and
    sign bounds cut it.
    """
    if not M.shape[1] or start >= M.shape[1]:
        return 0
    _, sv, Vt = np.linalg.svd(M)
    tol = 100 * np.finfo(float).eps * max(M.shape) * (sv[0] if sv.size else 0)
    N = Vt[int(np.sum(sv > tol)) :].T
    if not N.shape[1]:
        return 0
    N_s = N[start:]
    sv_s = np.linalg.svd(N_s, compute_uv=False)
    return int(np.sum(sv_s > 1e-10 * max(1.0, float(sv_s[0]) if sv_s.size else 0.0)))


def _kink_verdict(prob: Problem, theta: Arr, strict: Record) -> Record:
    """The certificate's verdict, given the strict record at the same point."""
    reasons, data = _kink_rows(prob, theta)
    if reasons:
        return {"verdict": "out of class", "reasons": reasons}
    # Same-parameter F agreement comes from the strict record; it precedes the
    # strict gradient gate, which a kink point may fail.
    if "same_param_dF" not in strict:
        return {"verdict": "not certified", "reasons": list(strict["reasons"])}
    if strict["same_param_dF"] > GATES["same_param_F"] or not np.isfinite(
        strict["F_lib"]
    ):
        return {"verdict": "not certified", "reasons": ["same-parameter NLL mismatch"]}
    if data.get("nonfinite_h"):
        return {"verdict": "not certified", "reasons": ["nonfinite h at a kink row"]}
    h, Jh, w, Wd = data["h"], data["Jh"], data["w"], data["W"]
    k = w[:, None] * Jh / Wd  # rows wᵢ ∇hᵢ / W on the F scale
    signed = np.sign(h)[:, None] * k
    roundoff = np.abs(h) <= data["roundoff"]
    try:
        _, g_lib = prob.f_lib(theta)
    except Exception as exc:
        return {"verdict": "not certified", "reasons": [f"library NLL raised {exc!r}"]}
    G_lib = np.asarray(g_lib, dtype=np.float64) / prob.W
    raw, g, J = prob.ineq(theta)
    Cn = prob.C / prob.s_eq[:, None]
    ceq = (prob.C @ theta - prob.d) / prob.s_eq
    rec: Record = {
        "primal_viol": float(
            max(np.max(-g, initial=0.0), np.max(np.abs(ceq), initial=0.0))
        ),
        "min_abs_h": float(np.min(np.abs(h))),
    }
    per: dict[str, Record] = {}
    grad_fail, gate_fail, cq_fail = [], [], []
    mfcq: Record | None = None
    n_eq = Cn.shape[0]
    for tau in SLACK_THRESHOLDS:
        key = f"{tau:g}"
        kink = data["movable"] & (np.abs(h) <= tau)
        # The oracle's ∇F_smooth over this kink set: every other row's |h|
        # term returns with its sign (h ≠ 0 there), exactly.
        B = data["G_all"] + signed[~kink].sum(axis=0)
        # The library gradient carries sign(hᵢ) wᵢ ∇hᵢ for each kink row, with
        # np.sign(0) = 0 at h = 0 (likelihood._score); the oracle's sign is
        # used, so a row whose library h rounds to the other sign fails here
        # unless |h| is within rounding of 0 (the integer σ fallback below).
        A = G_lib - signed[kink].sum(axis=0)
        err = np.abs(A - B)
        tol = GATES["grad_atol"] + GATES["grad_rtol"] * np.maximum(np.abs(A), np.abs(B))
        row: Record = {
            "n_kink": int(kink.sum()),
            "kink": np.flatnonzero(kink),
            "kink_sum": float(np.sum(w[kink] * np.abs(h[kink])) / Wd),
            "grad_err_max": float(err.max(initial=0.0)),
        }
        per[key] = row
        finite = bool(np.isfinite(A).all() and np.isfinite(B).all())
        agree = finite and bool(np.all(err <= tol))
        if finite and not agree and roundoff.any():
            # Where |h| is within rounding of 0 the library's sign is
            # unresolved: accept any np.sign value σ ∈ {−1, 0, 1} in its
            # place. This runs only where the oracle's sign fails (#275).
            scale = GATES["grad_atol"] + GATES["grad_rtol"] * np.abs(B)
            fit = _roundoff_agreement(A - B, k[roundoff], np.sign(h[roundoff]), scale)
            if fit is not None:
                sigma, gap = fit
                A_sigma = B + gap
                tol = GATES["grad_atol"] + GATES["grad_rtol"] * np.maximum(
                    np.abs(A_sigma), np.abs(B)
                )
                agree = bool(np.all(np.abs(gap) <= tol))
                row.update(
                    roundoff_rows=np.flatnonzero(roundoff),
                    roundoff_sigma=sigma,
                    roundoff_err_max=float(np.max(np.abs(gap), initial=0.0)),
                )
        if not agree:
            grad_fail.append(key)
            continue
        if rec["primal_viol"] > GATES["primal"]:
            continue
        act = g <= tau
        Mc = np.hstack([Cn.T, J[act].T])
        M = np.hstack([Mc, -k[kink].T])
        n_act, n_k = int(act.sum()), int(kink.sum())
        lower = np.r_[np.full(n_eq, -np.inf), np.zeros(n_act), -np.ones(n_k)]
        upper = np.r_[np.full(n_eq + n_act, np.inf), np.ones(n_k)]
        z = np.zeros(M.shape[1])
        if M.shape[1]:
            sol = lsq_linear(M, B, bounds=(lower, upper), method="bvls", tol=1e-14)
            if not sol.success or not np.isfinite(sol.x).all():
                gate_fail.append(key)
                row["bvls"] = "failed"
                continue
            z = sol.x
        mu, s = z[n_eq : n_eq + n_act], z[n_eq + n_act :]
        r = B - M @ z
        comp = np.abs(mu * g[act])
        c_rank, licq = _full_column_rank(Mc)
        row.update(
            n_active=n_act,
            active=np.flatnonzero(act),
            lambda_eq=z[:n_eq],
            mu_ineq=mu,
            s=s,
            n_interior=int(np.sum(np.abs(s) < 1)),
            s_dim=_s_dimension(M, n_eq + n_act),
            stationarity=float(np.max(np.abs(r), initial=0.0)),
            dual_viol=float(np.max(-mu, initial=0.0)),
            complementarity_sum=float(comp.sum()),
            rank=c_rank,
            constraint_qualification="LICQ" if licq else None,
        )
        if not licq:
            if mfcq is None:
                mfcq = _mfcq_rows(prob, theta)
            t_star = mfcq["per_threshold"][key]["t_star"]
            row["t_star"] = t_star
            if mfcq["equality_independent"] and t_star >= MFCQ_FLOOR:
                row["constraint_qualification"] = "MFCQ"
            else:
                cq_fail.append(key)
        row["pass"] = bool(
            row["stationarity"] <= GATES["stationarity"]
            and row["dual_viol"] <= GATES["dual"]
            and row["complementarity_sum"] <= GATES["complementarity"]
        )
        if not row["pass"]:
            gate_fail.append(key)
    rec["per_threshold"] = per
    reasons = []
    if grad_fail:
        reasons.append(
            f"smooth gradient disagrees with oracle at tau = {', '.join(grad_fail)}"
        )
    if rec["primal_viol"] > GATES["primal"]:
        reasons.append("primal violation > 1e-8")
    if gate_fail:
        reasons.append(f"first-order gates fail at tau = {', '.join(gate_fail)}")
    if cq_fail:
        reasons.append(
            f"neither LICQ nor MFCQ (t* >= {MFCQ_FLOOR:g}, independent equality "
            f"rows) holds at tau = {', '.join(cq_fail)}"
        )
    verdict = "not certified" if reasons else "certified"
    return {**rec, "verdict": verdict, "reasons": reasons}


def certify_kink(prob: Problem, theta: Arr) -> Record:
    """Kink certificate: ``certified``, ``not certified`` or ``out of class``.

    The class (ADR 0017, Decisions 2–3) is any Laplace likelihood of the
    oracle (any censoring, truncation, scaling, shift, interaction, weights)
    and the analytic ``QuadraticKink``, at a point where some *kink row* exists
    at τ = 1e-6. At activity threshold τ ∈ {1e-8, 1e-7, 1e-6}, the kink rows
    are the positive-weight exact rows with ``|hᵢ| <= τ`` whose ∇hᵢ is not
    constant on the equality and pin rows. With ``F = g + Σ wᵢ|hᵢ|/W``, ``g``
    and ``hᵢ`` continuously differentiable, F is Clarke regular, so

        0 ∈ ∇F_smooth + Σ_{kink} sᵢ wᵢ∇hᵢ/W − Cᵀλ − J_actᵀμ,
        sᵢ ∈ [−1, 1], μ ≥ 0,

    is directional stationarity (``F′(θ; d) >= 0`` for every feasible d).
    ``certified`` needs, at every τ:

    - same-parameter F agreement (≤ 1e-9) and agreement of the smooth
      gradients: the oracle's ``∇F_smooth`` over τ's kink set against the
      library gradient less each kink row's ``sign(hᵢ) wᵢ∇hᵢ/W``. On a
      *roundoff row*, ``|hᵢ| <= 2γ_m (|∇hᵢ|·|θ| + |cᵢ|)`` with
      ``m = 2·len(θ) + 10`` and cᵢ the row's constant (offset), the two
      sides' h can round to opposite signs, so where the oracle's sign fails
      the gate the library may carry any σᵢ ∈ {−1, 0, 1} there (one MILP): its
      gradient must be the oracle's with some such signs;
    - primal feasibility (≤ 1e-8);
    - one BVLS solve for (λ free, μ >= 0, s ∈ [−1, 1]) against
      ``∇F_smooth``, with stationarity ≤ 1e-6, dual ≤ 1e-8 and
      complementarity sum ≤ 1e-6 over the constraint rows;
    - a constraint qualification on the constraint rows only: LICQ, else
      MFCQ (independent equality rows and t* >= ``MFCQ_FLOOR``).

    Kink rows need no constraint qualification: s is box-bounded, so dependent
    or duplicate kink rows leave s non-unique but its set compact. There is
    no kink complementarity gate, since ``Σ wᵢ|hᵢ|/W <= τ``. The s values, how
    many lie strictly inside (−1, 1), the dimension of the s-set (``s_dim``),
    the rank, t* and the roundoff rows' σ are diagnostics.

    The oracle's ``∇F_smooth`` over τ's kink set is evaluated as Richardson of
    ``F_smooth`` over every positive-weight exact row, plus each non-kink
    row's ``sign(hᵢ) wᵢ∇hᵢ/W`` by complex step. The two are equal wherever
    those rows have h ≠ 0, and the first is smooth whatever the other rows'
    distance from their kinks, which a Richardson stencil (step 1e-3) would
    otherwise cross.

    Notes
    -----
    First-order evidence only: no local or global minimum is claimed, and
    there is no second-order gate (ADR 0017, Decision 7).
    """
    theta = np.asarray(theta, dtype=np.float64)
    return _kink_verdict(prob, theta, check(prob, theta))


def accept(prob: Problem, theta: Arr) -> Record:
    """All four verdicts at one point, and whether together they accept it.

    A point is accepted when the strict verdict is ``accepted`` or the convex
    KKT, the MFCQ or the kink certificate's verdict is ``certified``.
    """
    theta = np.asarray(theta, dtype=np.float64)
    strict = check(prob, theta)
    convex = _convex_verdict(prob, theta, strict)
    mfcq = _mfcq_verdict(prob, theta, strict)
    kink = _kink_verdict(prob, theta, strict)
    accepted = (
        strict["verdict"] == "accepted"
        or convex["verdict"] == "certified"
        or mfcq["verdict"] == "certified"
        or kink["verdict"] == "certified"
    )
    return {
        "accepted": accepted,
        "strict": strict,
        "convex": convex,
        "mfcq": mfcq,
        "kink": kink,
    }
