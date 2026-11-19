"""Why the re-measured points are not accepted (#212).

For every returned point in ``results.json`` this records:

- the support structure: beta, gamma, theta_0 + offset, and how many of the n
  support rows h(a|x_i) + offset_i >= 0 are active;
- the lowest-bin rows, whose interval starts at the support end a = 0, so
  that their lower transformation h(a|x_i) + offset_i is the support row
  itself: how many sit at h <= 0 (the kink of F at 0);
- the ported checker rerun with a feasible-side oracle. It is identical to
  ``tests/_likelihood_oracle.py`` except that each lowest-bin row uses the
  smooth extension from the feasible side, log(exp(-h_lo) - exp(-h_hi)),
  which is the branch the audit protocol prescribes at the h = 0 kink and the
  one the library's interval score uses for h_lo >= -_EXPON_SUPPORT_TOL.

    PYTHONPATH=src .venv/bin/python research/exp-offset-remeasure/diagnose.py

Writes ``diagnosis.json``. No production code is changed.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from run import HERE, O, S, _clean, designs, package_start, problem

type Record = dict[str, Any]


def feasible_side_problem(case: Record, anchor: np.ndarray) -> S.Problem:
    base = problem(case, anchor)
    y, X, xs, off = case["y"], case["X"], case["scaling"], case["offset"]
    d = O.Design(
        "exponential",
        case["basis"].order,
        tuple(case["basis"].support),
        y.exact,
        y.lower,
        y.upper,
        X=X,
        Xs=xs,
        offset=off,
    )
    first = (y.lower == case["basis"].support[0]) & np.isfinite(y.upper)
    W = float(y.n)

    def F(t: np.ndarray) -> Any:
        ll = O.row_loglik(d, t)
        lo = O._h_at(d, y.lower, first, t)
        hi = O._h_at(d, y.upper, first, t)
        # P = F(hi) - F(lo) with F(h) = 1 - exp(-h) continued to h_lo <= 0.
        ll = np.where(first, 0.0, ll).astype(np.result_type(t, complex))
        ll[first] = -lo + O._log1mexp(lo - hi)
        return -np.sum(ll) / W

    def independent(t: np.ndarray) -> tuple[float, np.ndarray]:
        return float(np.real(F(t))) * W, O.grad_complex_step(F, t) * W

    return S.Problem(
        W, base.f_lib, independent, base.A, base.b, base.C, base.d, anchor, nl=base.nl
    )


def main() -> None:
    res = json.loads((HERE / "results.json").read_text())
    cases = {c["name"]: c for c in designs()}
    out: list[Record] = []
    for r in res["records"]:
        if r["outcome"] != "returned":
            continue
        case = cases[r["case"]]
        anchor = package_start(case)
        prob = problem(case, anchor)
        fprob = feasible_side_problem(case, anchor)
        theta = np.asarray(r["theta"], dtype=np.float64)
        p = case["basis"].order + 1
        qd = 0 if case["X"] is None else case["X"].shape[1]
        g_nl, _ = prob.nl(theta)  # type: ignore[misc]
        g_norm = g_nl / prob.s_nl
        y = case["y"]
        first = (y.lower == case["basis"].support[0]) & np.isfinite(y.upper)
        chk = S.check(fprob, theta)
        per = chk.get("per_threshold", {})
        out.append(
            {
                "case": r["case"],
                "solver": r["solver"],
                "start": r["start"],
                "theta0_plus_offset": float(theta[0] + case["offset"][0]),
                "beta": theta[p : p + qd],
                "gamma": theta[p + qd :],
                "n_rows": int(y.n),
                "support_active_1e-8": int(np.sum(g_norm <= 1e-8)),
                "support_min_raw": float(g_nl.min()),
                "support_max_raw": float(g_nl.max()),
                "n_lowest_bin": int(first.sum()),
                "lowest_bin_at_or_below_kink": int(np.sum(g_nl[first] <= 0)),
                "original_grad_err_max": r["check"].get("grad_err_max"),
                "feasible_side": {
                    "verdict": chk["verdict"],
                    "reasons": chk.get("reasons"),
                    "grad_err_max": chk.get("grad_err_max"),
                    "primal_viol": chk.get("primal_viol"),
                    "F_ind": chk.get("F_ind"),
                    "per_threshold": {
                        tau: {
                            "n_active": v["n_active"],
                            "rank": v["rank"],
                            "n_columns": int(fprob.C.shape[0] + v["n_active"]),
                            "stationarity": v["stationarity"],
                            "dual_viol": v["dual_viol"],
                            "complementarity_sum": v["complementarity_sum"],
                        }
                        for tau, v in per.items()
                    },
                },
            }
        )
        fs = out[-1]["feasible_side"]
        st = fs["per_threshold"].get("1e-07", {})
        ferr = fs["grad_err_max"] if fs["grad_err_max"] is not None else float("nan")
        print(
            f"{r['case'][18:]:24s} {r['solver']:12s} {r['start'][:16]:16s} "
            f"t0+off={out[-1]['theta0_plus_offset']:+.1e} "
            f"|b|={np.abs(out[-1]['beta']).max(initial=0):.1e} "
            f"|g|={np.abs(out[-1]['gamma']).max():.1e} "
            f"act={out[-1]['support_active_1e-8']:3d}/{y.n} "
            f"kink={out[-1]['lowest_bin_at_or_below_kink']:2d}/{first.sum()} "
            f"gerr {r['check'].get('grad_err_max', float('nan')):.2e}->"
            f"{ferr:.1e} "
            f"{fs['verdict']:12s} stat={st.get('stationarity', float('nan')):.1e} "
            f"rank={st.get('rank')}/{st.get('n_columns')}",
            flush=True,
        )
    (HERE / "diagnosis.json").write_text(json.dumps(_clean(out), indent=1))


if __name__ == "__main__":
    main()
