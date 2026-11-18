"""Compare the before (K = 1) and after (#209 default) corpus runs."""

import json
from pathlib import Path

T = Path(__file__).resolve().parent / "results"
SOLVERS = ("slsqp", "trust-constr", "auglag")
runs = {
    (m, s): {r["case"]: r for r in json.loads((T / f"{m}_{s}.json").read_text())["records"]}
    for m in ("before", "after")
    for s in SOLVERS
}
cases = list(runs[("before", "slsqp")])
# Best independently accepted F per case across both runs and all solvers.
best = {}
for c in cases:
    vals = [
        r["F_ind"]
        for (m, s), recs in runs.items()
        for r in [recs[c]]
        if r.get("independent_verdict") == "accepted"
    ]
    best[c] = min(vals) if vals else None


def verified(r):
    return "error" not in r and r.get("converged")


def miss(r, c):
    """Contract #184 miss: not accepted, or > 0.01 worse than the best accepted."""
    if r.get("independent_verdict") != "accepted" or best[c] is None:
        return True
    return r["F_ind"] - best[c] > 0.01


rows, regressions = [], []
for s in SOLVERS:
    b, a = runs[("before", s)], runs[("after", s)]
    row = dict(solver=s)
    row["errors_before"] = sum("error" in b[c] for c in cases)
    row["errors_after"] = sum("error" in a[c] for c in cases)
    row["verified_before"] = sum(bool(verified(b[c])) for c in cases)
    row["verified_after"] = sum(bool(verified(a[c])) for c in cases)
    row["accepted_before"] = sum(b[c].get("independent_verdict") == "accepted" for c in cases)
    row["accepted_after"] = sum(a[c].get("independent_verdict") == "accepted" for c in cases)
    row["misses_before"] = sum(miss(b[c], c) for c in cases)
    row["misses_after"] = sum(miss(a[c], c) for c in cases)
    row["improved_gt_1e-4"] = 0
    row["warned_after"] = sum((a[c].get("distinct") or 0) >= 2 for c in cases)
    row["budget_after"] = sorted({a[c].get("budget") for c in cases if "budget" in a[c]})
    for c in cases:
        if verified(b[c]) and verified(a[c]):
            d = a[c]["F"] - b[c]["F"]
            if d > 1e-10:
                regressions.append(dict(case=c, solver=s, before=b[c]["F"], after=a[c]["F"]))
            if d < -1e-4:
                row["improved_gt_1e-4"] += 1
        elif verified(b[c]) and not verified(a[c]):
            regressions.append(dict(case=c, solver=s, before=b[c]["F"], after=a[c].get("error", "unverified")))
    row["time_before_s"] = round(sum(b[c]["elapsed_s"] for c in cases), 1)
    row["time_after_s"] = round(sum(a[c]["elapsed_s"] for c in cases), 1)
    rows.append(row)
print(json.dumps(rows, indent=1))
print("regressions:", json.dumps(regressions, indent=1))
(T / "comparison.json").write_text(json.dumps(dict(rows=rows, regressions=regressions), indent=1))
