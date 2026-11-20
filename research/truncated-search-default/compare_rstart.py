"""Score the R-start runs against the package-start runs (#224).

Usage: ``python research/truncated-search-default/compare_rstart.py``

Package start: ``before_*.json`` (K = 1) and ``after_*.json`` (K = 5, ``0dcab8d``);
auglag K = 5 uses the ``faa6edf`` re-run (after the active-set polish).
R start: ``rstart.json``. A miss is a point that is not independently accepted
or lies more than 0.01 above the best accepted F of the case, where "best" now
spans every recorded run, including the R-start runs. That bar is lower than in
ADR 0007, so package-start misses here exceed its table. "pkg+R" picks, per
case, the better of the two recorded runs (verified first, then lowest F): a
simulation of a start set that keeps both starts, not a measured search.
"""

import json
from collections import defaultdict
from pathlib import Path

T = Path(__file__).resolve().parent / "results"
SOLVERS = ("auglag", "trust-constr", "slsqp")


def load(name):
    return {r["case"]: r for r in json.loads((T / name).read_text())["records"]}


pkg = {("k1", s): load(f"before_{s}.json") for s in SOLVERS}
pkg.update({("k5", s): load(f"after_{s}.json") for s in ("slsqp", "trust-constr")})
pkg[("k5", "auglag")] = load("faa6edf_auglag.json")
new = defaultdict(dict)
for r in json.loads((T / "rstart.json").read_text())["records"]:
    new[(r["mode"], r["solver"])][r["case"]] = r
cases = list(pkg[("k5", "slsqp")])
runs = [*pkg.values(), *new.values(), load("after_auglag.json")]
best = {}
for c in cases:
    vals = [R[c]["F_ind"] for R in runs if R[c].get("independent_verdict") == "accepted"]
    best[c] = min(vals) if vals else None


def miss(r, c):
    if r.get("independent_verdict") != "accepted" or best[c] is None:
        return True
    return r["F_ind"] - best[c] > 0.01


def rank(r):
    return (2, 0.0) if "error" in r else (0 if r.get("converged") else 1, r["F_ind"])


rows = []
for mode in ("k1", "k5"):
    for s in SOLVERS:
        P, N = pkg[(mode, s)], new[(mode, s)]
        pick = {c: min((P[c], N[c]), key=rank) for c in cases}
        row = dict(mode=mode, solver=s)
        for label, R in (("package", P), ("r_start", N), ("pkg_plus_r", pick)):
            row[label] = dict(
                misses=sum(miss(R[c], c) for c in cases),
                accepted=sum(R[c].get("independent_verdict") == "accepted" for c in cases),
                verified=sum("error" not in R[c] and bool(R[c].get("converged")) for c in cases),
                raises=sum("error" in R[c] for c in cases),
            )
            if label != "pkg_plus_r":
                row[label]["time_s"] = round(sum(R[c]["elapsed_s"] for c in cases), 1)
        row["newly_missed"] = [c for c in cases if not miss(P[c], c) and miss(N[c], c)]
        row["fixed"] = sum(miss(P[c], c) and not miss(N[c], c) for c in cases)
        rows.append(row)
print(json.dumps(rows, indent=1))
(T / "rstart_comparison.json").write_text(json.dumps(dict(rows=rows), indent=1))
