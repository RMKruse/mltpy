"""Rebuild the extended validity/coverage tables without rerunning fits."""

import json
from collections import Counter, defaultdict

import run as A

manifest = json.loads((A.HERE / "manifest.json").read_text())
cases = {}
records = []
scale_file = A.HERE / "shared_scale_checks.json"
scale_data = json.loads(scale_file.read_text()) if scale_file.exists() else {}
scale_checks = {
    (r["case"], r["record_index"]): r for r in scale_data.get("records", [])
}
quality_file = A.HERE / "local_quality.json"
quality = json.loads(quality_file.read_text()) if quality_file.exists() else {}
local_checks = {
    (r["case"], r["record_index"]): r["local_check"] for r in quality.get("records", [])
}
for row in manifest["cases"]:
    file = A.HERE / "results" / (row["name"] + ".json")
    if file.exists():
        payload = json.loads(file.read_text())
        for index, record in enumerate(payload["records"]):
            scale = scale_checks.get((row["name"], index))
            if scale is not None:
                record["final"] = scale["final"]
                record["better_attempt_discarded"] = scale["better_attempt_discarded"]
            local = local_checks.get((row["name"], index))
            if local is not None:
                record["raw_first_order_verdict"] = record["final"]["verdict"]
                record["final"] = dict(record["final"], **local)
        cases[row["name"]] = payload
        records.extend(payload["records"])


def classification(r):
    if r["outcome"] != "returned":
        return r["outcome"]
    f = r["final"]
    v = f["verdict"]
    if v == "accepted":
        return "accepted"
    reasons = "; ".join(f["reasons"])
    if "same-parameter" in reasons:
        return "evaluation mismatch"
    if "not finite" in reasons:
        return "nonfinite likelihood"
    if f.get("primal_viol", 0) > 1e-8:
        return "infeasible"
    if "nonsmooth" in reasons:
        return "Laplace (inconclusive)"
    if "activity threshold" in reasons:
        return "activity threshold (inconclusive)"
    if "oracle" in reasons:
        return "oracle (inconclusive)"
    if "negative critical" in reasons:
        return "negative curvature"
    if "feasible perturbation" in reasons:
        return "feasible descent"
    return "stationarity/complementarity"


def cell(r):
    if r["outcome"] != "returned":
        return r["outcome"].replace("exception: ", "")[:75]
    return ("✓" if r["converged"] else "✗") + {
        "accepted": "A",
        "rejected": "R",
        "inconclusive": "I",
    }[r["final"]["verdict"]]


default = [r for r in records if r["start"] == "package default"]
lookup = {(r["case"], r["solver"], r["restarts"]): r for r in default}
lines = [
    "# Extended solver validity matrix",
    "",
    "Raw ✓/✗ and independent A/R/I; NR means no result. "
    "The six columns are package-start policies. Controlled starts are separate.",
    "",
    "| Case | auglag 0 | auglag 3 | SLSQP 0 | SLSQP 3 | trust 0 | trust 3 |",
    "|---|---|---|---|---|---|---|",
]
for row in manifest["cases"]:
    cells = [
        cell(lookup[(row["name"], s, b)]) if (row["name"], s, b) in lookup else "NR"
        for s in A.R.SOLVERS
        for b in (0, 3)
    ]
    lines.append("| " + " | ".join([row["name"], *cells]) + " |")
(A.HERE / "matrix.md").write_text("\n".join(lines) + "\n")

coverage = [
    "# Case accounting",
    "",
    "Condition is the 2-norm condition of the independent transformation "
    "Jacobian at the saved common anchor and saved latent responses. "
    "For dimension 1, the adverse condition level shrinks its covariate "
    "by 1e-7; for dimension 6, it creates near-collinear columns.",
    "",
    "| Case | Features | n | Parameters | Jacobian condition | Starts found/5 |",
    "|---|---|---:|---:|---:|---:|",
]
for row in manifest["cases"]:
    payload = cases.get(row["name"], {})
    meta = payload.get("metadata", row)
    cond = meta.get("design_condition")
    condition = f"{cond:.3g}" if isinstance(cond, (int, float)) else str(cond)
    coverage.append(
        "| "
        + " | ".join(
            [
                row["name"],
                json.dumps(row["features"], sort_keys=True),
                str(meta.get("n", "NR")),
                str(meta.get("parameters", "NR")),
                condition,
                str(sum(s["feasible"] for s in meta.get("starts", []))),
            ]
        )
        + " |"
    )
(A.HERE / "coverage.md").write_text("\n".join(coverage) + "\n")

tables = {}
for population, selected in (
    ("package_default", default),
    ("common", [r for r in records if r["start"] == "common"]),
    ("perturbed", [r for r in records if r["start"].startswith("perturbed")]),
):
    table = {}
    for solver in A.R.SOLVERS:
        sr = [r for r in selected if r["solver"] == solver]
        table[solver] = {
            "records": len(sr),
            "mechanisms": dict(Counter(map(classification, sr))),
            "status_verdict": dict(
                Counter(
                    ("success" if r["converged"] else "failure")
                    + ":"
                    + r["final"]["verdict"]
                    for r in sr
                    if r["outcome"] == "returned"
                )
            ),
            "outcomes": dict(Counter(r["outcome"] for r in sr)),
        }
    tables[population] = table

by_case = defaultdict(list)
for r in records:
    by_case[r["case"]].append(r)
basins = []
for name, rs in by_case.items():
    acc = [r for r in rs if r.get("final", {}).get("verdict") == "accepted"]
    if len(acc) > 1:
        fs = [r["final"]["F_ind"] for r in acc]
        basins.append(dict(case=name, accepted=len(acc), dF=max(fs) - min(fs)))

summary = dict(
    cases_expected=len(manifest["cases"]),
    cases_saved=len(cases),
    records=len(records),
    fits=sum(r["outcome"] != "not run: no feasible draw in 100" for r in records),
    cases_completed=sum(
        p.get("monitor", {}).get("outcome") == "completed" for p in cases.values()
    ),
    monitor_outcomes=dict(
        Counter(p.get("monitor", {}).get("outcome") for p in cases.values())
    ),
    peak_rss_bytes=max(
        (p.get("monitor", {}).get("peak_process_tree_rss", 0) for p in cases.values()),
        default=0,
    ),
    wall_s=sum(p.get("monitor", {}).get("wall_s", 0) for p in cases.values()),
    populations=tables,
    strata=[
        dict(
            group=key[0],
            seed=key[1],
            solver=key[2],
            start=key[3],
            restarts=key[4],
            outcome=key[5],
            verdict=key[6],
            raw_converged=key[7],
            count=count,
        )
        for key, count in Counter(
            (
                cases[r["case"]]["metadata"]["group"],
                cases[r["case"]]["metadata"].get("seed"),
                r["solver"],
                r["start"],
                r["restarts"],
                r["outcome"],
                r.get("final", {}).get("verdict"),
                r.get("converged"),
            )
            for r in records
        ).items()
    ],
    accepted_objective_spreads=sorted(basins, key=lambda r: -r["dF"]),
    sources={"manifest": "manifest.json", "cases": "results/", "arrays": "data/"},
)
(A.HERE / "summary.json").write_text(json.dumps(summary, indent=1))
print(
    json.dumps(
        {
            k: v
            for k, v in summary.items()
            if k not in ("accepted_objective_spreads", "sources", "strata")
        },
        indent=1,
    )
)
