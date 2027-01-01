"""One table from the 09 evaluations: the CSV and the counts quoted in the report.

    python 09-summarise.py <out.csv> <referee csvs, comma separated> <evaluate.json> ...

``dnll`` is the point's NLL minus the lowest NLL of any gate-verified point on the
design (every optimiser of both packages counts). ``repaired`` is the gate's verdict after
R's near-active increments (< 1e-5) are moved onto their bound.
"""

from __future__ import annotations

import collections
import csv
import json
import sys
from typing import Any  # heterogeneous JSON records

import numpy as np

recs: list[dict[str, Any]] = []
for path in sys.argv[3:]:
    recs += json.load(open(path))["records"]
ref = {}
for path in sys.argv[2].split(","):
    for r in csv.DictReader(open(path)):
        ref[r["file"], r["who"]] = float(r["nll_R"])
by: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
for r in recs:
    by[r["file"]].append(r)
rows = []
for f, rs in sorted(by.items()):
    ok = [r["nll"] for r in rs if r.get("verdict") == "verified"]
    best = min(ok) if ok else float("nan")
    lib = [r["nll"] for r in rs if r["who"].startswith("mltpy") and r.get("nll") is not None]
    for r in rs:
        name, seed = f[:-5].split("__")
        stat = [r.get(f"stat_{t}") for t in ("1e-08", "1e-07", "1e-06")]
        rows.append({
            "design": name, "seed": int(seed), "group": ("stress: " if name.startswith("x_") else "") + r["group"],
            "dist": r["dist"], "n": r["n"], "p": r["p"], "fit": r["who"], "reports_convergence": r.get("reported"),
            "gate": r.get("verdict"), "reason": r.get("reason"), "certificate": r.get("certificate"),
            "nll": r.get("nll"), "nll_in_R": ref.get((f, r["who"])),
            "dnll": None if r.get("nll") is None else r["nll"] - best,
            "primal_violation": r.get("primal"), "stationarity_min": min((s for s in stat if s is not None), default=None),
            "stationarity_max": max((s for s in stat if s is not None), default=None), "n_active": r.get("n_active"),
            "n_rows": r.get("n_rows"), "repaired_gate": r.get("rep_verdict"), "repaired_stationarity": r.get("rep_stat_1e-06"),
            "score_gap": r.get("score_gap"), "seconds_shared_machine": round(r["seconds"], 4),
            "error": r.get("error"), "warnings": "; ".join(r["warnings"]) if isinstance(r["warnings"], list) else r["warnings"]})
with open(sys.argv[1], "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print("max |NLL(mltpy) - NLL(R)| at one theta:", max(abs(r["nll"] - r["nll_in_R"]) for r in rows if r["nll_in_R"] is not None))
print("max |score(R) - gradient(mltpy)| / W:", max(r["score_gap"] for r in rows if r["score_gap"] is not None))
whos = sorted({r["fit"] for r in rows})
for label, keep in [("main 25 designs", lambda r: not r["design"].startswith("x_")),
                    ("stress", lambda r: r["design"].startswith("x_"))]:
    n = len({(r["design"], r["seed"]) for r in rows if keep(r)})
    print(f"\n## {label}: {n} data sets")
    print("fit | reports conv | verified | reported & not verified | reported & repaired verified | reported, dnll>1e-6 | >1e-3 | >0.01 | >0.1 | >1 | median dnll | max dnll")
    for who in whos:
        s = [r for r in rows if keep(r) and r["fit"] == who]
        rep = [r for r in s if r["reports_convergence"]]
        d = np.array([r["dnll"] for r in rep if r["dnll"] is not None])
        print(who, "|", len(rep), "|", sum(r["gate"] == "verified" for r in s), "|", sum(r["gate"] != "verified" for r in rep), "|",
              sum(r["repaired_gate"] == "verified" for r in rep), "|", " | ".join(str(int((d > t).sum())) for t in (1e-6, 1e-3, 1e-2, 0.1, 1)),
              f"| {np.median(d):.1e} | {d.max():.1e}" if d.size else "| - | -")
    d18 = {(r["design"], r["seed"]): r for r in rows if r["fit"] == "mlt1.8.4_default" and keep(r)}
    d19 = {(r["design"], r["seed"]): r for r in rows if r["fit"] == "mlt1.9.0_default" and keep(r)}
    print("1.8.4 and 1.9.0 default NLL identical:", sum(d18[k]["nll"] == d19[k]["nll"] for k in d18), "of", len(d18))
print("\n## mltpy default (auglag): every point that is not verified or lies > 1e-6 above the best")
for r in rows:
    if r["fit"] == "mltpy_auglag" and (r["gate"] != "verified" or not r["dnll"] <= 1e-6):
        print({k: r[k] for k in ("design", "seed", "reports_convergence", "gate", "reason", "dnll", "stationarity_max", "error")})
print("\n## R points below mltpy's default point by > 1e-6")
mine = {(r["design"], r["seed"]): r for r in rows if r["fit"] == "mltpy_auglag"}
for r in rows:
    m = mine[r["design"], r["seed"]]
    if r["fit"].startswith("mlt1") and r["nll"] is not None and m["nll"] is not None and r["nll"] < m["nll"] - 1e-6:
        print({k: r[k] for k in ("design", "seed", "fit", "reports_convergence", "gate", "primal_violation", "stationarity_max")}, r["nll"] - m["nll"])
