"""#225 facts 1-3: MFCQ, multiplier set and second order at the degenerate point.

Points: every #212 fit (``exp-offset-remeasure/results.json``) that sits at the
common vertex (F within 1e-6 of 1.609487056763), plus one reconstructed point
per design: theta_0 = -c, beta = gamma = 0, and theta_1..theta_4 by Newton on
the convex problem in those coordinates (tie theta_1 = theta_2 held).

Rows and normalisation are the ported checker's (``tests/_solver_checker.py``,
via ``exp-offset-remeasure/run.py::problem``): linear rows divided by
max(1, |b|, sum|A|), support rows by max(1, |g0|, sum|J0|) at the package
start.  G is the feasible-side oracle gradient on the F (mean NLL) scale
(``exp-offset-remeasure/diagnose.py::feasible_side_problem``).

    PYTHONPATH=src .venv/bin/python \
        research/degenerate-support-mle/structure/kkt_structure.py

Writes ``kkt_structure.json`` next to this file.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from common import (
    DG,
    HERE,
    REMEASURE,
    RM,
    Smooth,
    clean,
    lp,
    null_space,
    provenance,
    rank_svd,
)

type Record = dict[str, Any]

F_BEST = 1.609487056763
TAUS = (1e-8, 1e-7, 1e-6)
EPS_GATE = 1e-6  # checker stationarity gate


def exact_point(case: Record, start: np.ndarray) -> tuple[np.ndarray, Record]:
    """theta_0 = -c, beta = gamma = 0; Newton on (a, b, c) with theta = (t0,a,a,b,c)."""
    sm = Smooth(case)
    c = float(case["offset"][0])
    th = np.zeros(sm.n_theta)
    th[0] = -c
    th[1:5] = start[1:5]
    th[1] = th[2] = 0.5 * (start[1] + start[2])
    # theta_free = (a, b, cc) -> theta[1:5] = (a, a, b, cc)
    T = np.zeros((sm.n_theta, 3))
    T[1, 0] = T[2, 0] = 1.0
    T[3, 1] = 1.0
    T[4, 2] = 1.0
    hist = []
    for it in range(50):
        g = T.T @ sm.grad(th)
        H = T.T @ sm.hess(th) @ T
        step = np.linalg.solve(H, -g)
        th = th + T @ step
        hist.append(float(np.max(np.abs(step))))
        if np.max(np.abs(step)) < 1e-15:
            break
    G = sm.grad(th)
    info = {
        "newton_iterations": it + 1,
        "last_step": hist[-1],
        "reduced_grad_inf": float(np.max(np.abs(T.T @ G))),
        "mono_slacks": np.diff(th[:5]),
        "mu_tie_raw": float(G[2]),  # G = mu*(e2 - e1) on (theta1, theta2)
        "F": sm.F(th),
    }
    return th, info


def mfcq_lp(J: np.ndarray) -> Record:
    """max t s.t. J d >= t, -1 <= d <= 1."""
    m, n = J.shape
    c = np.r_[np.zeros(n), -1.0]
    A = np.hstack([-J, np.ones((m, 1))])
    res = lp(
        c,
        A_ub=A,
        b_ub=np.zeros(m),
        bounds=[(-1, 1)] * n + [(None, None)],
    )
    d = res.x[:n]
    return {
        "status": res.status,
        "t_star": float(-res.fun),
        "d": d,
        "min_row_at_d": float(np.min(J @ d)),
    }


def multiplier_lps(J: np.ndarray, G: np.ndarray, per_row: bool) -> Record:
    """Lambda_eps = {mu >= 0 : |G - J^T mu|_inf <= eps}; J rows = active rows."""
    m, n = J.shape
    # r* = min eps
    c = np.r_[np.zeros(m), 1.0]
    A = np.vstack(
        [
            np.hstack([-J.T, -np.ones((n, 1))]),  # G - J^T mu <= eps
            np.hstack([J.T, -np.ones((n, 1))]),  # J^T mu - G <= eps
        ]
    )
    b = np.r_[-G, G]
    res = lp(c, A_ub=A, b_ub=b, bounds=[(0, None)] * m + [(0, None)])
    r_star = float(res.fun)
    out: Record = {"r_star": r_star}
    for name, eps in (("tight", max(2 * r_star, 1e-9)), ("gate", EPS_GATE)):
        Au = np.vstack([-J.T, J.T])
        bu = np.r_[eps - G, eps + G]
        rec: Record = {"eps": eps}
        hi = lp(-np.ones(m), A_ub=Au, b_ub=bu, bounds=[(0, None)] * m)
        lo = lp(np.ones(m), A_ub=Au, b_ub=bu, bounds=[(0, None)] * m)
        rec["sum_max_status"] = hi.status  # 3 = unbounded
        rec["sum_max"] = float(-hi.fun) if hi.status == 0 else None
        rec["sum_min"] = float(lo.fun) if lo.status == 0 else None
        rec["mu_sum_max"] = hi.x if hi.status == 0 else None
        rec["mu_sum_min"] = lo.x if lo.status == 0 else None
        # max-min: max t s.t. mu_i >= t
        cc = np.r_[np.zeros(m), -1.0]
        A2 = np.vstack(
            [
                np.hstack([Au, np.zeros((2 * n, 1))]),
                np.hstack([-np.eye(m), np.ones((m, 1))]),
            ]
        )
        b2 = np.r_[bu, np.zeros(m)]
        mm = lp(cc, A_ub=A2, b_ub=b2, bounds=[(0, None)] * m + [(None, None)])
        rec["maxmin_status"] = mm.status
        rec["maxmin_t"] = float(-mm.fun) if mm.status == 0 else None
        rec["mu_maxmin"] = mm.x[:m] if mm.status == 0 else None
        # a-posteriori check of every returned multiplier (LP tolerances)
        rec["verify"] = {
            k: {
                "stationarity_inf": float(np.max(np.abs(G - J.T @ rec[k]))),
                "min_mu": float(np.min(rec[k])),
            }
            for k in ("mu_sum_max", "mu_sum_min", "mu_maxmin")
            if rec[k] is not None
        }
        if per_row:
            mins, maxs = np.empty(m), np.empty(m)
            for i in range(m):
                e = np.zeros(m)
                e[i] = 1.0
                r1 = lp(e, A_ub=Au, b_ub=bu, bounds=[(0, None)] * m)
                r2 = lp(-e, A_ub=Au, b_ub=bu, bounds=[(0, None)] * m)
                mins[i] = r1.fun if r1.status == 0 else np.nan
                maxs[i] = -r2.fun if r2.status == 0 else np.inf
            rec["mu_row_min"] = mins
            rec["mu_row_max"] = maxs
        out[name] = rec
    return out


def second_order(
    sm: Smooth,
    theta: np.ndarray,
    J: np.ndarray,
    act_idx: np.ndarray,
    n_lin: int,
    s_nl: np.ndarray,
    mults: dict[str, np.ndarray],
    positive: np.ndarray,
    H_F: np.ndarray,
) -> Record:
    """Critical cone (subspace part) and Lagrangian Hessian restricted to it."""
    JP = J[positive]
    Z = null_space(JP)
    p, qd = sm.p, sm.qd
    rec: Record = {
        "n_positive_rows": int(positive.sum()),
        "n_active_rows": int(len(positive)),
        "C_is_subspace": bool(positive.all()),
        "dim_span_C": int(Z.shape[1]),
        "Z_weight_on_theta0_beta_gamma": float(
            np.max(np.abs(Z[[0, *range(p, sm.n_theta)]]), initial=0.0)
        ),
        "Z_basis": Z,
    }
    if not positive.all():
        # weakly active rows give a cone inside span; check the rest stay >= 0
        rec["weak_rows"] = act_idx[~positive]
    eig_F = np.linalg.eigvalsh(Z.T @ H_F @ Z) if Z.size else np.zeros(0)
    rec["eig_ZHFZ"] = eig_F
    rec["eig_HF_full"] = np.linalg.eigvalsh(H_F)
    per: Record = {}
    for name, mu in mults.items():
        w = np.zeros(sm.n)
        sup_rows = act_idx >= n_lin
        w[act_idx[sup_rows] - n_lin] = mu[sup_rows] / s_nl[act_idx[sup_rows] - n_lin]
        HL = H_F - sm.support_hess(theta, w)
        ZHZ = Z.T @ HL @ Z if Z.size else np.zeros((0, 0))
        per[name] = {
            "min_eig_ZHLZ": float(np.min(np.linalg.eigvalsh(ZHZ)))
            if ZHZ.size
            else None,
            "max_abs_Z_constraint_curvature_Z": float(
                np.max(np.abs(ZHZ - Z.T @ H_F @ Z))
            )
            if ZHZ.size
            else None,
            "eig_HL_full": np.linalg.eigvalsh(HL),
        }
    rec["per_multiplier"] = per
    rec["sosc_min_eig"] = min(
        (v["min_eig_ZHLZ"] for v in per.values() if v["min_eig_ZHLZ"] is not None),
        default=None,
    )
    return rec


def analyse(case: Record, theta: np.ndarray, label: str, detailed: bool) -> Record:
    anchor = RM.package_start(case)
    fprob = DG.feasible_side_problem(case, anchor)
    sm = Smooth(case)
    W = fprob.W
    f_ind, g_ind = fprob.f_ind(theta)
    G = g_ind / W
    raw, gnorm, Jn = fprob.ineq(theta)
    n_lin = fprob.A.shape[0]
    rec: Record = {
        "case": case["name"],
        "point": label,
        "theta": theta,
        "F_feasible_side": f_ind / W,
        "F_analytic": sm.F(theta),
        "grad_analytic_vs_oracle": float(np.max(np.abs(sm.grad(theta) - G))),
        "G": G,
        "n_equality_rows": int(fprob.C.shape[0]),
        "primal_violation": float(max(np.max(-gnorm), 0.0)),
    }
    H_F = sm.hess(theta)
    if detailed:
        Hfd = RM.O.hess_richardson_of_grad(lambda t: fprob.f_ind(t)[1] / W, theta)
        rec["hess_analytic_vs_fd_of_oracle_grad"] = float(np.max(np.abs(H_F - Hfd)))
    # direction d_theta_j = j + 1, d_beta = d_gamma = 0, scaled to |d|_inf = 1
    d_claim = np.zeros(sm.n_theta)
    d_claim[: sm.p] = np.arange(1, sm.p + 1) / sm.p
    per: Record = {}
    for tau in TAUS:
        act = gnorm <= tau
        idx = np.flatnonzero(act)
        J = Jn[act]
        r, ranks, sv = rank_svd(J.T)
        t0 = time.perf_counter()
        mf = mfcq_lp(J)
        ml = multiplier_lps(J, G, per_row=detailed and tau == 1e-7)
        sup_cols = [0, *range(sm.p, sm.n_theta)]
        sup_act = idx >= n_lin
        rank_sup_block = int(np.linalg.matrix_rank(J[sup_act][:, sup_cols]))
        # positive pattern of each returned multiplier: how many rows, and do
        # its positive support rows span the (theta0, beta, gamma) block?
        for key in ("tight", "gate"):
            pattern = {}
            for vec in ("mu_sum_max", "mu_sum_min", "mu_maxmin"):
                mu = ml[key][vec]
                if mu is None:
                    continue
                pos = mu > 1e-12
                ps = pos & sup_act
                pattern[vec] = {
                    "n_positive": int(pos.sum()),
                    "n_positive_support": int(ps.sum()),
                    "rank_positive_support_on_block": int(
                        np.linalg.matrix_rank(J[ps][:, sup_cols])
                    )
                    if ps.any()
                    else 0,
                }
            ml[key]["positive_pattern"] = pattern
        trec: Record = {
            "n_active": int(act.sum()),
            "n_active_support": int(sup_act.sum()),
            "active_linear_rows": idx[~sup_act],
            "rank": r,
            "ranks_x1_x10_x0.1": ranks,
            "n_columns": int(act.sum()),
            "singular_values_top": sv[: min(6, sv.size)],
            "mfcq": mf,
            "claimed_direction_min_row": float(np.min(J @ d_claim)),
            "multipliers": ml,
            "rank_support_rows_on_theta0_beta_gamma": rank_sup_block,
            "n_theta0_beta_gamma": len(sup_cols),
        }
        # second order with the tight multiplier set
        tight = ml["tight"]
        if tight["mu_maxmin"] is not None:
            if detailed and tau == 1e-7:
                positive = tight["mu_row_max"] > 1e-12
            else:
                positive = tight["mu_maxmin"] > 1e-12
            mults = {
                k: tight[v]
                for k, v in (
                    ("maxmin", "mu_maxmin"),
                    ("sum_max_vertex", "mu_sum_max"),
                    ("sum_min_vertex", "mu_sum_min"),
                )
                if tight[v] is not None
            }
            trec["second_order"] = second_order(
                sm, theta, J, idx, n_lin, fprob.s_nl, mults, positive, H_F
            )
        trec["lp_seconds"] = time.perf_counter() - t0
        per[f"{tau:g}"] = trec
    rec["per_threshold"] = per
    return rec


def summary_line(rec: Record) -> str:
    t = rec["per_threshold"]["1e-07"]
    m = t["multipliers"]
    so = t.get("second_order", {})

    def f(v: Any) -> str:
        return "None" if v is None else f"{v:.4g}"

    return (
        f"{rec['case'][18:]:24s} {rec['point'][:34]:34s} "
        f"act={t['n_active']} rank={t['rank']} t*={t['mfcq']['t_star']:.3e} "
        f"r*={m['r_star']:.1e} sum[{f(m['tight']['sum_min'])},"
        f"{f(m['tight']['sum_max'])}] maxmin={f(m['tight']['maxmin_t'])} "
        f"dimC={so.get('dim_span_C')} sosc={so.get('sosc_min_eig')}"
    )


def main() -> None:
    res = json.loads((REMEASURE / "results.json").read_text())
    cases = {c["name"]: c for c in RM.designs()}
    out: list[Record] = []
    exact_info: Record = {}
    for name, case in cases.items():
        rec0 = next(
            r
            for r in res["records"]
            if r["case"] == name
            and r["solver"] == "auglag"
            and r["start"].startswith("package")
        )
        th, info = exact_point(case, np.asarray(rec0["theta"]))
        exact_info[name] = {"theta": th, **info}
        r = analyse(case, th, "reconstructed exact vertex", detailed=True)
        out.append(r)
        print(summary_line(r), flush=True)
    for r0 in res["records"]:
        if r0["outcome"] != "returned":
            continue
        F = r0["check"]["F_ind"]
        if F is None or abs(F - F_BEST) > 1e-6:
            continue
        case = cases[r0["case"]]
        detailed = r0["solver"] == "auglag" and r0["start"].startswith("package")
        label = f"{r0['solver']} | {r0['start']}"
        r = analyse(case, np.asarray(r0["theta"]), label, detailed)
        out.append(r)
        print(summary_line(r), flush=True)
    doc = {
        "provenance": provenance(
            {"source_points": "research/exp-offset-remeasure/results.json"}
        ),
        "exact_points": exact_info,
        "points": out,
    }
    (HERE / "kkt_structure.json").write_text(json.dumps(clean(doc), indent=1))


if __name__ == "__main__":
    main()
