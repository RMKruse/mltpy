"""Misses, acceptance, raises and regressions on the 62 truncated cases (#239).

Usage: ``python research/truncated-data-driven-start/compare.py``

Runs compared, all at the default (K = 5, seed 0):

- ``results/linear_*``: ``v0.6.0`` at ``21fc60f`` (linear start), this machine;
- ``results/datadriven_*``: the #239 branch (data-driven start);
- ``../truncated-search-default/results/234/linear_k5_*``: the #234 baseline
  on ``f337eb0``, before ADR 0012 (the ticket's named comparison).

A miss is a point that is not independently accepted or lies more than 0.01
above the best accepted F of the case, "best" spanning these runs and every
recorded run of ``truncated-search-default``, as in ``compare_234.py``. A
regression is a case whose new point is verified with an F more than 1e-4
(the distinct-objective threshold) above a verified baseline point. Writes
``results/comparison.json``.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results"
OLD = Path(__file__).resolve().parent.parent / "truncated-search-default" / "results"
SOLVERS = ("auglag", "slsqp", "trust-constr")
DISTINCT = 1e-4


def load(p, mode=None):
    recs = json.loads(p.read_text())["records"]
    return {r["case"]: r for r in recs if mode is None or r.get("mode") == mode}


runs = {}
for s in SOLVERS:
    runs[("linear_21fc60f", s)] = load(HERE / f"linear_{s}.json")
    runs[("datadriven", s)] = load(HERE / f"datadriven_{s}.json")
    runs[("linear_k5_f337eb0", s)] = load(OLD / "234" / f"linear_k5_{s}.json")
older = [load(p) for p in (OLD / "234").glob("*.json") if p.name.startswith(("linear_", "datadriven_"))]
older += [load(p) for p in OLD.glob("*.json") if p.name.startswith(("before_", "after_", "faa6edf_"))]
older += [{r["case"]: r} for r in json.loads((OLD / "rstart.json").read_text())["records"]]
everything = [*runs.values(), *older]
cases = list(runs[("datadriven", "slsqp")])


def best_of(c):
    v = [
        R[c]["F_ind"]
        for R in everything
        if c in R and R[c].get("independent_verdict") == "accepted"
    ]
    return min(v) if v else None


best = {c: best_of(c) for c in cases}


def miss(r, c):
    if r.get("independent_verdict") != "accepted" or best[c] is None:
        return True
    return r["F_ind"] - best[c] > 0.01


def tally(R):
    return dict(
        misses=sum(miss(R[c], c) for c in cases),
        accepted=sum(R[c].get("independent_verdict") == "accepted" for c in cases),
        verified=sum("error" not in R[c] and bool(R[c].get("converged")) for c in cases),
        raises=sum("error" in R[c] for c in cases),
        time_s=round(sum(R[c]["elapsed_s"] for c in cases), 1),
    )


def regressions(new, base):
    out = []
    for c in cases:
        a, b = new[c], base[c]
        if "error" in a or "error" in b or not (a.get("converged") and b.get("converged")):
            continue
        if a["F"] - b["F"] > DISTINCT:
            out.append(dict(case=c, F_new=a["F"], F_base=b["F"]))
    return out


rows = []
for s in SOLVERS:
    dd = runs[("datadriven", s)]
    row = dict(solver=s)
    for key in ("linear_k5_f337eb0", "linear_21fc60f", "datadriven"):
        row[key] = tally(runs[(key, s)])
    row["covered"] = sum(dd[c].get("radii", [None, None])[1] == 0.0 for c in cases)
    row["missed"] = sorted(c for c in cases if miss(dd[c], c))
    row["newly_raised"] = sorted(
        c for c in cases if "error" in dd[c] and "error" not in runs[("linear_21fc60f", s)][c]
    )
    for key in ("linear_21fc60f", "linear_k5_f337eb0"):
        row[f"regressions_vs_{key}"] = regressions(dd, runs[(key, s)])
    row["competing_warning_cases"] = sum(dd[c].get("distinct", 0) >= 2 for c in cases)
    row["competing_warning_cases_linear"] = sum(
        runs[("linear_21fc60f", s)][c].get("distinct", 0) >= 2 for c in cases
    )
    rows.append(row)
    print(s, f"(data-driven start on {row['covered']} of {len(cases)} cases)")
    for key in ("linear_k5_f337eb0", "linear_21fc60f", "datadriven"):
        print(f"  {key:18}", row[key])
    print("  missed:", row["missed"])
    print("  newly raised:", row["newly_raised"])
    for key in ("linear_21fc60f", "linear_k5_f337eb0"):
        print(f"  verified regressions vs {key}:", row[f"regressions_vs_{key}"])
    print(
        "  cases with >= 2 distinct verified objectives:",
        row["competing_warning_cases_linear"], "->", row["competing_warning_cases"],
    )
(HERE / "comparison.json").write_text(json.dumps(dict(rows=rows), indent=1))
