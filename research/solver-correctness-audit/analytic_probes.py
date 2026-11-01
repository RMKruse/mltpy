"""Analytic adversaries for mltpy's own PHR solver (``auglag_minimize``).

Every problem has a known answer, so each verdict is checked against the
mathematics rather than against another solver.  Run from the repo root:

    PYTHONPATH=src .venv/bin/python research/solver-correctness-audit/analytic_probes.py

Writes ``analytic.json`` next to this file.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from numpy.linalg import LinAlgError
from scipy.optimize import lsq_linear

from mltpy._auglag import AugLagOptions, auglag_minimize

OUT = Path(__file__).with_name("analytic.json")
type Arr = np.ndarray
type Record = dict[str, Any]


def kkt_true(
    grad: Arr, A: Arr, g: Arr, C: Arr | None = None, tau: float = 1e-7
) -> Record:
    """Independent first-order check (BVLS multipliers on rows with slack <= tau)."""
    act = g <= tau
    Ce = np.zeros((0, grad.size)) if C is None else C
    M = np.hstack([Ce.T, A[act].T])
    lb = np.r_[np.full(Ce.shape[0], -np.inf), np.zeros(int(act.sum()))]
    if M.shape[1]:
        z = lsq_linear(M, grad, bounds=(lb, np.inf), method="bvls", tol=1e-14).x
        r = grad - M @ z
    else:
        z, r = np.zeros(0), grad
    return {
        "stationarity": float(np.max(np.abs(r))),
        "primal_viol": float(np.max(-g, initial=0.0)),
        "mu_refit": z.tolist(),
    }


def res_record(res: Any, extra: Record | None = None) -> Record:
    return {
        "theta": res.theta.tolist(),
        "fun": res.fun,
        "converged": res.converged,
        "kkt_residual": res.kkt_residual,
        "message": res.message,
        "n_outer_iter": res.n_outer_iter,
        "rho_final": res.rho_final,
        "mu_ineq": res.mu_ineq.tolist(),
        **(extra or {}),
    }


def quad(t: Arr, c: float = 0.0, k: float = 1.0):  # noqa: ANN201
    def f(x: Arr) -> tuple[float, Arr]:
        return k * (0.5 * float((x - t) @ (x - t)) + c), k * (x - t)

    return f


def probe_translation_and_scale() -> list[Record]:
    """min ½‖θ−t‖² (+c)·k  s.t. θ₁ ≥ 1; t = (0, 2): θ* = (1, 2), μ* = k."""
    out = []
    t = np.array([0.0, 2.0])
    A, b = np.array([[1.0, 0.0]]), np.array([1.0])
    for c, k in [
        (0, 1),
        (1e2, 1),
        (1e4, 1),
        (1e6, 1),
        (1e8, 1),
        (0, 1e-8),
        (0, 1e-4),
        (0, 1e4),
        (0, 1e8),
    ]:
        res = auglag_minimize(
            quad(t, c, k), np.zeros(2), A_ineq=A, b_ineq=b, C_eq=None, d_eq=None
        )
        x = res.theta
        # Verdict on F = f/k (translation removed by differentiation).
        chk = kkt_true(x - t, A, A @ x - b)
        out.append(
            res_record(res, {"probe": "translation/scale", "c": c, "k": k,
                             "theta_err": float(np.max(np.abs(x - [1, 2]))), "independent": chk})
        )  # fmt: skip
    return out


def probe_inconsistent_gradient() -> list[Record]:
    """Inner failure: gradient biased by 1e-3 in θ₂ → L-BFGS-B line search fails.
    Same problem as above; vary the translation c to move the stall floor."""
    out = []
    t = np.array([0.0, 2.0])
    A, b = np.array([[1.0, 0.0]]), np.array([1.0])
    for c in (0.0, 1e3, 1e5):

        def f(x: Arr, c: float = c) -> tuple[float, Arr]:
            return 0.5 * float((x - t) @ (x - t)) + c, (x - t) + np.array([0.0, 1e-3])

        res = auglag_minimize(f, np.zeros(2), A_ineq=A, b_ineq=b, C_eq=None, d_eq=None)
        x = res.theta
        chk = kkt_true(x - t, A, A @ x - b)
        out.append(
            res_record(
                res,
                {
                    "probe": "inner failure (biased gradient)",
                    "c": c,
                    "independent": chk,
                },
            )
        )
    return out


def probe_saddle() -> Record:
    """min θ₁² − θ₂² s.t. −1 ≤ θ₂ ≤ 1, start at the saddle (0, 0).  Global
    minima (0, ±1), f = −1; the start is a KKT point but not a minimum."""
    A = np.array([[0.0, 1.0], [0.0, -1.0]])
    b = np.array([-1.0, -1.0])

    def f(x: Arr) -> tuple[float, Arr]:
        return float(x[0] ** 2 - x[1] ** 2), np.array([2 * x[0], -2 * x[1]])

    res = auglag_minimize(f, np.zeros(2), A_ineq=A, b_ineq=b, C_eq=None, d_eq=None)
    H = np.diag([2.0, -2.0])
    act = A @ res.theta - b <= 1e-7
    from scipy.linalg import null_space

    Z = null_space(A[act]) if act.any() else np.eye(2)
    return res_record(res, {
        "probe": "stationary non-minimum",
        "independent": kkt_true(f(res.theta)[1], A, A @ res.theta - b),
        "reduced_hessian_min_eig": float(np.linalg.eigvalsh(Z.T @ H @ Z).min()),
        "global_min_f": -1.0,
    })  # fmt: skip


def probe_failed_cq() -> Record:
    """min θ₁ s.t. θ₁³ − θ₂ ≥ 0, θ₂ ≥ 0.  Unique minimiser (0, 0); both active
    normals are ±e₂ there, so no KKT multipliers exist (MFCQ fails)."""

    def f(x: Arr) -> tuple[float, Arr]:
        return float(x[0]), np.array([1.0, 0.0])

    def nl(x: Arr) -> tuple[Arr, Arr]:
        return np.array([x[0] ** 3 - x[1]]), np.array([[3 * x[0] ** 2, -1.0]])

    A, b = np.array([[0.0, 1.0]]), np.array([0.0])
    res = auglag_minimize(f, np.array([1.0, 0.5]), A_ineq=A, b_ineq=b, C_eq=None,
                          d_eq=None, nonlinear_ineq=nl)  # fmt: skip
    return res_record(res, {"probe": "failed constraint qualification",
                            "dist_to_minimiser": float(np.max(np.abs(res.theta)))})  # fmt: skip


def probe_unbounded() -> list[Record]:
    """min −exp(θ) s.t. −θ ≥ 0 (θ* = 0, μ* = 1).  For θ > 0 the PHR penalty is
    quadratic, so the AL subproblem is unbounded below; start beyond its local max."""
    out = []
    A, b = np.array([[-1.0]]), np.array([0.0])

    def f(x: Arr) -> tuple[float, Arr]:
        e = float(np.exp(x[0]))
        return -e, np.array([-e])

    for x0 in (0.0, 5.0):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                res = auglag_minimize(
                    f, np.array([x0]), A_ineq=A, b_ineq=b, C_eq=None, d_eq=None
                )
                rec = res_record(res)
            except Exception as exc:  # recorded as the outcome
                rec = {"exception": repr(exc)}
        rec.update({"probe": "unbounded AL subproblem", "x0": x0,
                    "warnings": sorted({str(x.message)[:120] for x in w})})  # fmt: skip
        out.append(rec)
    return out


def probe_linalgerror() -> Record:
    """Objective raises LinAlgError once, during outer iteration 3's inner solve."""
    t = np.array([0.0, 2.0])
    A, b = np.array([[1.0, 0.0]]), np.array([1.0])
    state = {"calls": 0, "raised": False, "outer": 0}
    base = quad(t)
    import mltpy._auglag as al

    orig = al._make_auglag_obj

    def counting(*a: Any, **k: Any) -> Any:
        state["outer"] += 1
        return orig(*a, **k)

    def f(x: Arr) -> tuple[float, Arr]:
        if state["outer"] == 3 and not state["raised"]:
            state["raised"] = True
            raise LinAlgError("synthetic")
        return base(x)

    al._make_auglag_obj = counting
    try:
        res = auglag_minimize(f, np.zeros(2), A_ineq=A, b_ineq=b, C_eq=None, d_eq=None)
    finally:
        al._make_auglag_obj = orig
    return res_record(res, {"probe": "transient LinAlgError in inner solve",
                            "max_outer_iter": AugLagOptions().max_outer_iter})  # fmt: skip


def probe_multiplier_freshness() -> list[Record]:
    """Returned μ versus the multipliers that certify the returned point."""
    out = []
    # (a) single active row, μ* = 1.
    t = np.array([0.0, 2.0])
    A, b = np.array([[1.0, 0.0]]), np.array([1.0])
    res = auglag_minimize(
        quad(t), np.zeros(2), A_ineq=A, b_ineq=b, C_eq=None, d_eq=None
    )
    out.append(res_record(res, {
        "probe": "multiplier freshness (single row)", "mu_true": [1.0],
        "residual_with_returned_mu": float(np.max(np.abs((res.theta - t) - A.T @ res.mu_ineq))),
    }))  # fmt: skip
    # (b) stacked/redundant rows, stall regime with large rho.
    t = np.array([-1.0, -1.0])
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    b = np.zeros(4)
    opts = AugLagOptions(rho_init=1e6)
    res = auglag_minimize(quad(t), np.array([0.5, 0.5]), A_ineq=A, b_ineq=b, C_eq=None,
                          d_eq=None, options=opts)  # fmt: skip
    out.append(res_record(res, {
        "probe": "multiplier freshness (redundant rows, rho_init=1e6)",
        "residual_with_returned_mu": float(np.max(np.abs((res.theta - t) - A.T @ res.mu_ineq))),
        "independent": kkt_true(res.theta - t, A, A @ res.theta - b),
    }))  # fmt: skip
    return out


def main() -> None:
    records: list[Record] = []
    records += probe_translation_and_scale()
    records += probe_inconsistent_gradient()
    records.append(probe_saddle())
    records.append(probe_failed_cq())
    records += probe_unbounded()
    records.append(probe_linalgerror())
    records += probe_multiplier_freshness()
    OUT.write_text(json.dumps(records, indent=1, default=str))
    for r in records:
        keys = (
            "probe",
            "c",
            "k",
            "x0",
            "converged",
            "kkt_residual",
            "theta_err",
            "message",
        )
        print({k: r[k] for k in keys if k in r} | {
            "theta": np.round(r.get("theta", []), 6).tolist(),
            "indep": r.get("independent"),
            "mu": r.get("mu_ineq"),
            **{k: r[k] for k in ("residual_with_returned_mu", "reduced_hessian_min_eig",
                                 "dist_to_minimiser", "exception", "n_outer_iter") if k in r},
        })  # fmt: skip


if __name__ == "__main__":
    main()
