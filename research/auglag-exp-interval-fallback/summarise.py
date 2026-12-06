"""Summarise the before/after results against #211's trust-constr point.

    .venv/bin/python research/auglag-exp-interval-fallback/summarise.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ref = json.loads((HERE / "results" / "ref_211_nll.json").read_text())
bad = {json.dumps(j) for j in json.loads((HERE / "jobs_24.json").read_text())}


def load(name):
    path = HERE / "results" / name
    return [json.loads(line) for line in path.read_text().splitlines()]


def row(label, recs):
    gaps = [r["mean_nll"] - ref["tc"][json.dumps(r["job"])] for r in recs]
    acc = sum(r["accepted"] for r in recs)
    conv = sum(r["converged"] for r in recs)
    fb = sum(bool(r.get("fallback")) for r in recs)
    t = [r["fit_s"] for r in recs]
    print(
        f"| {label} | {len(recs)} | {acc} | {conv} | {fb} | {max(gaps):+.2e} "
        f"| {max(t):.1f} |"
    )


print("| Run | Designs | Accepted | converged | Fallback ran | Worst gap | Max s |")
print("|---|---:|---:|---:|---:|---:|---:|")
for v in ("base", "rho1", "rho10", "rho100", "maxls60", "rstart", "slsqp"):
    row(f"before: {v}", load(f"before_{v}.jsonl"))
after = load("after_grid432.jsonl")
row("after: the 24", [r for r in after if json.dumps(r["job"]) in bad])
row("after: the other 408", [r for r in after if json.dumps(r["job"]) not in bad])
others = [r for r in after if json.dumps(r["job"]) not in bad]
change = [abs(r["mean_nll"] - ref["auglag"][json.dumps(r["job"])]) for r in others]
print(f"\nOther 408: largest |mean NLL change| vs #211's auglag = {max(change):.2e}")
