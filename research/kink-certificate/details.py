"""#271: what the not-certified kink points are (diagnostics, not gates).

    python details.py results/holdout_*.jsonl --r results/r_reference.json

On the convex stratum the best F is known (as in K2). It lists, per solver,
the not-certified returned points by their gap to that best F, so a point at
the optimum that fails certification (a power loss of the certificate) is told
apart from one that has stopped short (a solver's). It also prints every point
whose smooth gradient disagrees with the oracle, with its smallest |h|.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--r", required=True)
    args = ap.parse_args()
    runs: dict[tuple[str, str], dict[str, Any]] = {}
    for p in args.runs:
        for line in open(p):
            r = json.loads(line)
            if "case" in r:
                runs[(r["case"], r["solver"])] = r
    r_ref = {f["case"]: f.get("F") for f in json.load(open(args.r))["fits"]}
    best: dict[str, float] = defaultdict(lambda: float("inf"))
    for (case, _), r in runs.items():
        if r.get("raised"):
            continue
        fs = [r["F"]] + [c["F"] for c in r["candidates"] if c["class"] < 2]
        best[case] = min(best[case], *fs, r_ref.get(case) or float("inf"))

    print("## Convex stratum: returned points by verdict and gap to the best F")
    bins = (1e-9, 1e-6, 1e-4, float("inf"))
    table: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for (case, solver), r in runs.items():
        if r["stratum"] != "convex" or r.get("raised"):
            continue
        j = r.get("returned") or {}
        gap = r["F"] - best[case]
        b = next(x for x in bins if gap <= x)
        table[(solver, j.get("kink"))][f"gap <= {b:g}"] += 1
    for key, c in sorted(table.items(), key=str):
        print(" ", key, dict(sorted(c.items())))

    print("\n## Not-certified convex points within 1e-9 of the best F")
    for (case, solver), r in sorted(runs.items()):
        if r["stratum"] != "convex" or r.get("raised"):
            continue
        for which, F in (("returned", r["F"]), ("low", r.get("low_F"))):
            j = r.get(which) or {}
            if j.get("kink") == "not certified" and F - best[case] <= 1e-9:
                print(f"  {case} {solver} {which}: {j['kink_reasons']} "
                      f"n_kink={j['n_kink']} stat={j['stationarity']} "
                      f"min|h|={j['min_abs_h']:.2e}")  # fmt: skip

    print("\n## Smooth gradient disagreements")
    for (case, solver), r in sorted(runs.items()):
        for which in ("returned", "low"):
            j = r.get(which) or {}
            if any("gradient" in x for x in j.get("kink_reasons", [])):
                print(f"  {case} {solver} {which}: err={j['grad_err_max']} "
                      f"min|h|={j['min_abs_h']:.2e} n_kink={j['n_kink']}")  # fmt: skip


if __name__ == "__main__":
    main()
