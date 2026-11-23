"""Linear start vs data-driven start on the 62 truncated cases, one tree (#234).

Usage: ``python research/truncated-search-default/compare_234.py``

Every run in ``results/234`` was made on ``f337eb0``:

- ``linear_k1_*``: ``corpus.py before`` (package start, ``search_budget=1``, seed 0);
- ``linear_k5_*``: ``corpus.py after`` (package start, default K = 5);
- ``datadriven_*``: ``rstart_corpus.py`` with the corrected ECDF (modes ``k1`` =
  ``search_budget=1``, ``k5`` = default).

A miss is a point that is not independently accepted or lies more than 0.01
above the best accepted F of the case, where "best" spans these runs and every
older run in ``results/``. "dd+linear" picks, per case, the better of the
data-driven and linear K = 1 runs (verified first, then lowest F): a simulation
of a start set holding both, not a measured search. Writes
``results/234/comparison.json``.
"""

import json
from pathlib import Path

T = Path(__file__).resolve().parent / "results"
N = T / "234"
SOLVERS = ("auglag", "slsqp", "trust-constr")


def load(p, mode=None):
    recs = json.loads(p.read_text())["records"]
    return {r["case"]: r for r in recs if mode is None or r.get("mode") == mode}


runs = {}
for s in SOLVERS:
    runs[("linear", "k1", s)] = load(N / f"linear_k1_{s}.json")
    runs[("linear", "k5", s)] = load(N / f"linear_k5_{s}.json")
    runs[("datadriven", "k1", s)] = load(N / f"datadriven_{s}.json", "k1")
    runs[("datadriven", "k5", s)] = load(N / f"datadriven_{s}.json", "k5")
older = [load(p) for p in T.glob("*.json") if p.name.startswith(("before_", "after_", "faa6edf_"))]
older += [{r["case"]: r} for r in json.loads((T / "rstart.json").read_text())["records"]]
everything = [*runs.values(), *older]
cases = list(runs[("linear", "k5", "slsqp")])


def best_of(c):
    v = [R[c]["F_ind"] for R in everything if c in R and R[c].get("independent_verdict") == "accepted"]
    return min(v) if v else None


best = {c: best_of(c) for c in cases}


def miss(r, c):
    if r.get("independent_verdict") != "accepted" or best[c] is None:
        return True
    return r["F_ind"] - best[c] > 0.01


def rank(r):
    return (2, 0.0) if "error" in r else (0 if r.get("converged") else 1, r["F_ind"])


def tally(R):
    return dict(
        misses=sum(miss(R[c], c) for c in cases),
        accepted=sum(R[c].get("independent_verdict") == "accepted" for c in cases),
        verified=sum("error" not in R[c] and bool(R[c].get("converged")) for c in cases),
        raises=sum("error" in R[c] for c in cases),
        time_s=round(sum(R[c]["elapsed_s"] for c in cases), 1),
    )


rows = []
for s in SOLVERS:
    row = dict(solver=s)
    for start in ("linear", "datadriven"):
        for k in ("k1", "k5"):
            row[f"{start}_{k}"] = tally(runs[(start, k, s)])
    dd1, lin1 = runs[("datadriven", "k1", s)], runs[("linear", "k1", s)]
    pick = {c: min((dd1[c], lin1[c]), key=rank) for c in cases}
    row["dd_plus_linear_k1_simulated_misses"] = sum(miss(pick[c], c) for c in cases)
    for k in ("k1", "k5"):
        R = runs[("datadriven", k, s)]
        row[f"datadriven_{k}_missed"] = sorted(c for c in cases if miss(R[c], c))
        row[f"datadriven_{k}_raised"] = sorted(c for c in cases if "error" in R[c])
    rows.append(row)
    print(s)
    for key in ("linear_k1", "datadriven_k1", "linear_k5", "datadriven_k5"):
        print(f"  {key:14}", row[key])
    print("  dd+linear K=1 (simulated) misses:", row["dd_plus_linear_k1_simulated_misses"])
    print("  data-driven K=1 missed:", row["datadriven_k1_missed"])
(N / "comparison.json").write_text(json.dumps(dict(rows=rows), indent=1))
