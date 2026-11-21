"""#225 background claims (i) and (ii), checked numerically.

(i) For the exponential base, -log(F(H_hi) - F(H_lo)) with R's pexp
    (F = 0 below 0) equals max(phi(H_hi), H_lo + phi(H_hi - H_lo)),
    phi(u) = -log(1 - e^-u).  Checked against the independent oracle's
    ``log_interval`` on a grid that includes H_lo < 0; the slice Hessian
    d^2 F / d(theta_b, beta)^2 at fixed gamma is checked PSD at random
    feasible points of the four designs.
(ii) d_theta_j = j + 1, d_beta = d_gamma = 0 strictly increases every active
    row at the degenerate vertex (reported in kkt_structure.json as
    ``claimed_direction_min_row``; recomputed here on the raw rows).

    PYTHONPATH=src .venv/bin/python research/degenerate-support-mle/structure/claims.py

Writes ``claims.json``.
"""

from __future__ import annotations

import json

import numpy as np
from common import HERE, RM, Smooth, clean, provenance

O = RM.O


def phi(u: np.ndarray) -> np.ndarray:
    return -np.log(-np.expm1(-u))


def identity_check() -> dict:
    lo = np.r_[-5.0, -1.0, -1e-3, -1e-12, 0.0, 1e-12, 1e-3, 0.1, 0.5, 1.0, 3.0, 10.0]
    width = np.r_[1e-6, 1e-3, 0.1, 0.5, 1.0, 3.0, 10.0]
    L, Wd = np.meshgrid(lo, width)
    L, Wd = L.ravel(), Wd.ravel()
    H = L + Wd
    keep = H > 0
    L, H = L[keep], H[keep]
    claimed = np.maximum(phi(H), L + phi(H - L))
    oracle = -np.real(O.log_interval(L, H, "exponential"))
    err = np.abs(claimed - oracle) / np.maximum(1.0, np.abs(oracle))
    return {
        "n_pairs": int(L.size),
        "n_with_H_lo_negative": int(np.sum(L < 0)),
        "max_rel_err_vs_oracle_log_interval": float(err.max()),
    }


def slice_psd_check(n_points: int = 200, seed: int = 225) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for case in RM.designs():
        sm = Smooth(case)
        p, qd = sm.p, sm.qd
        nu = p + qd
        worst = np.inf
        for _ in range(n_points):
            gamma = rng.uniform(-3, 3)
            beta = rng.normal(0, 0.5, qd)
            e = np.exp(0.5 * sm.xs[:, 0] * gamma)
            floor = np.max((-sm.off - sm.Xd @ beta) / e)
            tb = floor + rng.uniform(0, 1) + np.r_[0.0, np.cumsum(rng.uniform(0.01, 1.5, p - 1))]
            th = np.r_[tb, beta, gamma]
            H = sm.hess(th)[:nu, :nu]
            ev = np.linalg.eigvalsh(H)
            worst = min(worst, ev[0] / max(1.0, ev[-1]))
        out.append({"case": case["name"], "n_points": n_points,
                    "min_eig_over_max_eig_slice_hessian": float(worst)})
    return out


def direction_check() -> list[dict]:
    kkt = json.loads((HERE / "kkt_structure.json").read_text())
    out = []
    for case in RM.designs():
        sm = Smooth(case)
        th = np.asarray(kkt["exact_points"][case["name"]]["theta"])
        d = np.zeros(sm.n_theta)
        d[: sm.p] = np.arange(1, sm.p + 1)
        gs, Js = sm.support(th)
        mono = np.diff(d[: sm.p])
        out.append({
            "case": case["name"],
            "support_row_derivative_min": float(np.min(Js @ d)),
            "support_row_derivative_max": float(np.max(Js @ d)),
            "mono_row_derivatives": mono,
            "support_slack_max_abs": float(np.max(np.abs(gs))),
        })
    return out


def main() -> None:
    doc = {
        "provenance": provenance(),
        "identity": identity_check(),
        "slice_hessian_psd": slice_psd_check(),
        "direction": direction_check(),
    }
    (HERE / "claims.json").write_text(json.dumps(clean(doc), indent=1))
    print(json.dumps(clean({k: v for k, v in doc.items() if k != "provenance"}), indent=1))


if __name__ == "__main__":
    main()
