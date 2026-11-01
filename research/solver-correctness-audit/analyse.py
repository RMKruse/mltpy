"""Classify non-accepted fits by objective gap and failure mechanism.

    .venv/bin/python research/solver-correctness-audit/analyse.py [--all]

Writes ``classification.json``: one row per returned fit with the objective
gap to the best independently accepted F of its case (any solver, any start).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) else float("nan")


def mechanism(r: dict[str, Any], gap: float) -> str:
    f = r["final"]
    v = f["verdict"]
    if v == "accepted":
        return "accepted"
    reasons = " ".join(f.get("reasons", []))
    if "not finite" in reasons:
        return "non-finite likelihood at returned θ"
    if num(f.get("primal_viol")) > 1e-8:
        return "infeasible return"
    if v == "inconclusive":
        if "oracle" in reasons:
            return "inconclusive: library gradient != independent oracle"
        return "inconclusive: activity-threshold dependent"
    if "curvature" in reasons:
        return "negative critical curvature"
    if gap != gap:
        return "rejected: stationarity, no accepted comparator"
    if gap <= 1e-8:
        return "rejected: stationarity only (objective within 1e-8 of best accepted)"
    if gap <= 1e-6:
        return "rejected: stationarity, objective gap ≤ 1e-6"
    return "rejected: materially worse objective (gap > 1e-6)"


def main() -> None:
    recs = json.loads((HERE / "results.json").read_text())["records"]
    best: dict[str, float] = defaultdict(lambda: float("inf"))
    for r in recs:
        if r.get("final", {}).get("verdict") == "accepted":
            best[r["case"]] = min(best[r["case"]], num(r["final"]["F_ind"]))
    rows = []
    for r in recs:
        if r.get("outcome") != "returned":
            rows.append(
                {k: r[k] for k in ("case", "solver", "restarts", "start", "outcome")}
            )
            continue
        f = r["final"]
        b = best.get(r["case"], float("nan"))
        gap = num(f.get("F_ind")) - b if b == b else float("nan")
        mid = f.get("per_threshold", {}).get("1e-07", {})
        rows.append({
            "case": r["case"], "solver": r["solver"], "restarts": r["restarts"],
            "start": r["start"], "converged": r["converged"], "verdict": f["verdict"],
            "mechanism": mechanism(r, gap), "gap_to_best_accepted": gap,
            "stationarity": f.get("stationarity"), "primal_viol": f.get("primal_viol"),
            "grad_ok": f.get("grad_ok"), "grad_err": f.get("grad_err_max"),
            "same_param_dF": f.get("same_param_dF"), "n_active": mid.get("n_active"),
            "rank": mid.get("rank"), "rows": mid.get("rows"),
            "reported_kkt": r.get("reported_kkt"),
            "returned_mu_residual": r.get("returned_multiplier_residual"),
            "polished": r.get("polished_or_modified"), "n_restarts": r.get("n_restarts"),
            "better_attempt_discarded": r.get("better_attempt_discarded"),
            "message": r.get("message", "")[:90],
        })  # fmt: skip
    (HERE / "classification.json").write_text(json.dumps(rows, indent=1))
    cov = [x for x in rows if x.get("start") == "package default" and "verdict" in x]
    print("mechanism x solver (coverage pass, both budgets):")
    c = Counter((x["mechanism"], x["solver"], x["converged"]) for x in cov)
    for (m, s, cv), n in sorted(c.items()):
        print(f"  {m:72s} {s:12s} raw={'✓' if cv else '✗'} {n}")
    if "--all" in sys.argv:
        for x in cov:
            if x["verdict"] != "accepted" and x["restarts"] == 0:
                print(f"{x['case'][:34]:34s} {x['solver'][:6]:6s} {'✓' if x['converged'] else '✗'} "
                      f"{x['mechanism'][:40]:40s} gap={num(x['gap_to_best_accepted']):.1e} "
                      f"st={num(x['stationarity']):.1e} pv={num(x['primal_viol']):.1e} "
                      f"g={num(x['grad_err']):.0e} dF={num(x['same_param_dF']):.0e} "
                      f"act={x['n_active']}/{x['rank']} kkt={num(x['reported_kkt']):.0e} "
                      f"| {x['message'][:50]}")  # fmt: skip


if __name__ == "__main__":
    main()
