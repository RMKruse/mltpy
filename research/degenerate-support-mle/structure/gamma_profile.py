"""#225 fact 4: the gamma profile v(gamma) = min_{theta_b, beta} F at fixed gamma.

At fixed gamma the support rows theta_0 e_i(gamma) + x_d,i beta + c >= 0 are
linear in (theta_b, beta), monotonicity is linear, and on the feasible set F
is the sum of H_lo + phi(H_hi - H_lo) and H_lo terms with H affine in
(theta_b, beta): a convex program.  Each slice is solved by SLSQP in increment
coordinates (theta_b = cumsum(delta), delta_1..4 >= 0 as bounds, so
H_hi - H_lo >= 0 at every iterate) from three starts, and every returned
point is checked by a BVLS multiplier refit over its active rows (KKT with
nonnegative multipliers proves a global slice minimum for a convex program;
no rank condition is needed).

One-sided slopes at gamma = 0 are measured twice: by difference quotients of
v, and by the directional-derivative formula for convex parametric programs
(Bonnans & Shapiro 2000, Thm 4.24): v'(0+) = max over the slice multiplier
set of d_gamma L, v'(0-) = min of it, with L = F - sum mu_i g_i.

    PYTHONPATH=src .venv/bin/python \
        research/degenerate-support-mle/structure/gamma_profile.py

Writes ``gamma_profile.json``.
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Any

import numpy as np
from common import DG, HERE, O, RM, Smooth, clean, lp, provenance
from scipy.optimize import lsq_linear, minimize

type Record = dict[str, Any]

F_BEST = 1.609487056763
COARSE = np.round(np.linspace(-6.0, 6.0, 121), 10)
FINE = np.round(np.linspace(-0.2, 0.2, 81), 10)
TINY = np.array([s * d for d in (1e-5, 1e-4, 1e-3, 1e-2) for s in (-1.0, 1.0)])
SEED = 225
TAU = 1e-7


class Slice:
    """The convex slice problem at fixed gamma for one design."""

    def __init__(self, case: Record) -> None:
        self.case = case
        self.sm = Smooth(case)
        self.anchor = RM.package_start(case)
        self.fprob = DG.feasible_side_problem(case, self.anchor)
        self.orig = RM.problem(case, self.anchor)
        sm = self.sm
        self.p, self.qd = sm.p, sm.qd
        self.L = np.tril(np.ones((self.p, self.p)))
        self.s_nl = self.fprob.s_nl
        self.mono = np.diff(np.eye(self.p), axis=0)

    def theta(self, u: np.ndarray, gamma: float) -> np.ndarray:
        """u = (delta, beta) -> full theta."""
        return np.r_[self.L @ u[: self.p], u[self.p :], gamma]

    def u_of(self, theta: np.ndarray) -> np.ndarray:
        tb = theta[: self.p]
        return np.r_[tb[0], np.diff(tb), theta[self.p : self.p + self.qd]]

    def e(self, gamma: float) -> np.ndarray:
        return np.exp(0.5 * self.sm.xs[:, 0] * gamma)

    def floor(self, beta: np.ndarray, gamma: float) -> float:
        return float(np.max((-self.sm.off - self.sm.Xd @ beta) / self.e(gamma)))

    def start(self, kind: str, gamma: float, rng: Any, warm: Any) -> np.ndarray:
        p = self.p
        if kind == "package":
            u = self.u_of(np.r_[self.anchor[: p + self.qd], gamma])
            u[p:] = 0.0
            u[0] = self.floor(u[p:], gamma) + 0.05
            return u
        if kind == "warm":
            u = self.u_of(np.r_[warm[: p + self.qd], gamma])
            u[1:p] = np.maximum(u[1:p], 1e-3)
            u[0] = max(u[0], self.floor(u[p:], gamma) + 1e-6)
            return u
        u = np.r_[0.0, rng.uniform(0.05, 1.5, p - 1), rng.normal(0, 0.5, self.qd)]
        u[0] = self.floor(u[p:], gamma) + rng.uniform(0.05, 1.0)
        return u

    def solve(self, gamma: float, u0: np.ndarray) -> Record:
        p, qd, sm = self.p, self.qd, self.sm
        e = self.e(gamma)
        Arow = np.hstack([e[:, None], np.zeros((sm.n, p - 1)), sm.Xd])

        def fun(u: np.ndarray) -> tuple[float, np.ndarray]:
            th = self.theta(u, gamma)
            g = sm.grad(th)
            return sm.F(th), np.r_[self.L.T @ g[:p], g[p : p + qd]]

        cons = {
            "type": "ineq",
            "fun": lambda u: Arow @ u + sm.off,
            "jac": lambda u: Arow,
        }
        bounds = [(None, None)] + [(0.0, None)] * (p - 1) + [(None, None)] * qd
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(
                fun,
                u0,
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints=[cons],
                options={"ftol": 1e-15, "maxiter": 3000},
            )
        th = self.theta(res.x, gamma)
        return {"theta": th, "status": int(res.status), "nit": int(res.nit), **self.kkt(th)}

    def kkt(self, th: np.ndarray) -> Record:
        """Slice KKT in theta coordinates with the checker's row normalisation."""
        sm, p, qd = self.sm, self.p, self.qd
        nu = p + qd
        G = sm.grad(th)
        Gu = G[:nu]
        gs, Js = sm.support(th)
        rows = np.vstack(
            [
                np.hstack([self.mono, np.zeros((p - 1, qd))]) / 2.0,
                Js[:, :nu] / self.s_nl[:, None],
            ]
        )
        slack = np.r_[np.diff(th[:p]) / 2.0, gs / self.s_nl]
        act = slack <= TAU
        J = rows[act]
        if J.shape[0]:
            sol = lsq_linear(J.T, Gu, bounds=(0, np.inf), method="bvls", tol=1e-14)
            mu = sol.x
        else:
            mu = np.zeros(0)
        r = Gu - J.T @ mu
        F_s = sm.F(th)
        F_orig = float(self.orig.f_ind(th)[0] / self.orig.W)
        return {
            "F": F_s,
            "F_original_oracle": F_orig,
            "primal_violation": float(max(0.0, -slack.min())),
            "n_active_support": int(act[p - 1 :].sum()),
            "n_active_mono": int(act[: p - 1].sum()),
            "stationarity": float(np.max(np.abs(r))),
            "grad_inf": float(np.max(np.abs(Gu))),
            "rel_stationarity": float(np.max(np.abs(r)) / max(1.0, np.max(np.abs(Gu)))),
            "complementarity": float(np.sum(np.abs(mu * slack[act]))),
            "dgammaF": float(G[nu]),
        }


def one_sided_lp(sl: Slice, th: np.ndarray) -> Record:
    """max/min of d_gamma L over the slice multiplier set at theta (gamma = 0)."""
    sm, p, qd = sl.sm, sl.p, sl.qd
    nu = p + qd
    raw, gnorm, Jn = sl.fprob.ineq(th)
    act = gnorm <= TAU
    J = Jn[act]
    G = sm.grad(th)
    m = J.shape[0]
    out: Record = {"n_active": int(m)}
    for name, eps in (("tight", 1e-9), ("gate", 1e-6)):
        Au = np.vstack([-J[:, :nu].T, J[:, :nu].T])
        bu = np.r_[eps - G[:nu], eps + G[:nu]]
        cg = J[:, nu]  # gamma column: d_gamma L = G_gamma - cg @ mu
        hi = lp(cg, A_ub=Au, b_ub=bu, bounds=[(0, None)] * m)  # min cg@mu
        lo = lp(-cg, A_ub=Au, b_ub=bu, bounds=[(0, None)] * m)  # max cg@mu
        out[name] = {
            "eps": eps,
            "v_right_slope": float(G[nu] - hi.fun) if hi.status == 0 else None,
            "v_left_slope": float(G[nu] + lo.fun) if lo.status == 0 else None,
            "status": (int(hi.status), int(lo.status)),
        }
    return out


def profile(case: Record, exact: np.ndarray) -> Record:
    sl = Slice(case)
    rng = np.random.default_rng(SEED)
    grid = np.unique(np.r_[COARSE, FINE, TINY, 0.0])
    order = np.r_[
        np.flatnonzero(grid >= 0), np.flatnonzero(grid < 0)[::-1]
    ]  # outward from 0, right then left
    sols: dict[float, Record] = {}
    warm_right = warm_left = exact
    for k in order:
        g = float(grid[k])
        warm = warm_right if g >= 0 else warm_left
        runs = []
        for kind in ("package", "warm", "random"):
            u0 = sl.start(kind, g, rng, warm)
            t0 = time.perf_counter()
            r = sl.solve(g, u0)
            r["start"] = kind
            r["seconds"] = time.perf_counter() - t0
            runs.append(r)
        ok = [
            r
            for r in runs
            if r["primal_violation"] <= 1e-8 and np.isfinite(r["F"])
        ]
        best = min(ok, key=lambda r: r["F"])
        # KKT-confirmed: stationarity <= 1e-6 relative to max(1, |grad_u|_inf)
        good = [r for r in ok if r["rel_stationarity"] <= 1e-6]
        sols[g] = {
            "gamma": g,
            "v": best["F"],
            "v_minus_v0": None,
            "best_start": best["start"],
            "best_stationarity": best["stationarity"],
            "best_rel_stationarity": best["rel_stationarity"],
            "best_grad_inf": best["grad_inf"],
            "best_complementarity": best["complementarity"],
            "best_primal_violation": best["primal_violation"],
            "best_n_active_support": best["n_active_support"],
            "best_n_active_mono": best["n_active_mono"],
            "best_F_original_oracle": best["F_original_oracle"],
            "best_theta": best["theta"],
            "spread_over_kkt_starts": float(
                max(r["F"] for r in good) - min(r["F"] for r in good)
            )
            if good
            else None,
            "n_kkt_starts": len(good),
            "runs": [
                {k: r[k] for k in ("start", "F", "stationarity", "rel_stationarity",
                                   "primal_violation",
                                   "complementarity", "status", "nit", "seconds")}
                for r in runs
            ],
        }
        if g >= 0:
            warm_right = best["theta"]
        else:
            warm_left = best["theta"]
    v0 = sols[0.0]["v"]
    for s in sols.values():
        s["v_minus_v0"] = s["v"] - v0
    rows = [sols[float(g)] for g in grid]
    tiny = {
        f"{d:g}": {
            "right": (sols[d]["v"] - v0) / d,
            "left": (v0 - sols[-d]["v"]) / d,
        }
        for d in (1e-5, 1e-4, 1e-3, 1e-2)
    }
    return {
        "case": case["name"],
        "q_s": int(sl.sm.qs),
        "v0": v0,
        "v0_minus_F_best": v0 - F_BEST,
        "min_v_minus_v0": float(min(r["v_minus_v0"] for r in rows)),
        "argmin_gamma": float(min(rows, key=lambda r: r["v"])["gamma"]),
        "difference_quotients": tiny,
        "one_sided_lp": one_sided_lp(sl, exact),
        "worst_best_stationarity": float(max(r["best_stationarity"] for r in rows)),
        "worst_best_rel_stationarity": float(
            max(r["best_rel_stationarity"] for r in rows)
        ),
        "worst_best_stationarity_abs_gamma_le_2": float(
            max(r["best_stationarity"] for r in rows if abs(r["gamma"]) <= 2)
        ),
        "worst_best_complementarity": float(
            max(r["best_complementarity"] for r in rows)
        ),
        "worst_best_primal": float(max(r["best_primal_violation"] for r in rows)),
        "max_abs_F_smooth_minus_original_oracle": float(
            max(abs(r["v"] - r["best_F_original_oracle"]) for r in rows)
        ),
        "slices_without_kkt_start": [r["gamma"] for r in rows if r["n_kkt_starts"] == 0],
        "max_spread_over_kkt_starts": float(
            max(r["spread_over_kkt_starts"] or 0.0 for r in rows)
        ),
        "grid": rows,
    }


def main() -> None:
    kkt = json.loads((HERE / "kkt_structure.json").read_text())
    out = []
    for case in RM.designs():
        exact = np.asarray(kkt["exact_points"][case["name"]]["theta"])
        t0 = time.perf_counter()
        r = profile(case, exact)
        r["seconds"] = time.perf_counter() - t0
        out.append(r)
        lpr = r["one_sided_lp"]["tight"]
        print(
            f"{case['name'][18:]:24s} v0={r['v0']:.12f} min(v-v0)={r['min_v_minus_v0']:.2e} "
            f"at {r['argmin_gamma']:+.3f} dq(1e-4) R={r['difference_quotients']['0.0001']['right']:+.5f} "
            f"L={r['difference_quotients']['0.0001']['left']:+.5f} LP R={lpr['v_right_slope']:+.5f} "
            f"L={lpr['v_left_slope']:+.5f} stat<={r['worst_best_stationarity']:.1e} "
            f"rel<={r['worst_best_rel_stationarity']:.1e} "
            f"spread<={r['max_spread_over_kkt_starts']:.1e} noKKT={len(r['slices_without_kkt_start'])} "
            f"t={r['seconds']:.0f}s",
            flush=True,
        )
    doc = {
        "provenance": provenance(
            {"seed": SEED, "tau": TAU, "grid": "linspace(-6,6,121) + linspace(-.2,.2,81) + ±{1e-5..1e-2}"}
        ),
        "designs": out,
    }
    (HERE / "gamma_profile.json").write_text(json.dumps(clean(doc), indent=1))


if __name__ == "__main__":
    main()
