"""Test-only first-order gates ported from solver-correctness-audit/checker.py.

Use L = f/W - lambda.T @ c - mu.T @ g, with free equality multipliers and
nonnegative inequality multipliers. Rows use fixed canonical coordinates
(D = identity); bounds and pins must be supplied as rows too. Nonlinear scales
use the saved common anchor, never the returned point. The caller supplies a
calibrated independent value/gradient oracle (see _likelihood_oracle).

Acceptance certifies smooth first-order gates only, not full audit acceptance
or a local/global minimum. Rank-deficient, activity-sensitive and nonsmooth
certificates remain inconclusive. No mltpy or research imports are needed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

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
