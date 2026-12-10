"""#279: gates L1-L3, the holdout half of L4 and the cost gate of ADR 0018.

    python judge.py "results/fresh_change_*" "results/fresh_base_*"

F is per unit weight; the best is the lowest return of any solver on either
tree. L4's bit-identity clause is checked by ``research/kink-polish/identity.py``
and ``compare_identity.py``, and on the suite by
``research/kink-certificate/suite_log.py`` and ``suite_diff.py``.
"""

from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import Counter, defaultdict
from statistics import median
from typing import Any

SOLVERS = ("auglag", "slsqp", "trust-constr")


def load(pattern: str) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for path in sorted(glob.glob(pattern)):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if "case" in r:
                    out[r["case"], r["solver"]] = r
    return out


def main() -> int:
    change, base = load(sys.argv[1]), load(sys.argv[2])
    assert set(change) == set(base), "the trees ran different fits"
    print(f"{len(change)} fits on each tree")
    gates: dict[str, bool] = {}

    raised = [(k, t[k]["raised"]) for t in (change, base) for k in t if t[k]["raised"]]
    errors = [k for t in (change, base) for k in t if "checker_error" in t[k]]
    print("raised:", raised or "none", "| checker errors:", errors or "none")
    keys = [k for k in change if not change[k]["raised"] and not base[k]["raised"]]
    best: dict[str, float] = {}
    for t in (change, base):
        for k in keys:
            best[k[0]] = min(best.get(k[0], float("inf")), t[k]["F"])

    # L1
    bad = []
    n_ret = n_low = 0
    for k in keys:
        r = change[k]
        if r["verdict"] == "verified":
            n_ret += 1
            if not (r.get("returned") or {}).get("accepted"):
                bad.append((k, "returned", r.get("returned")))
        if r.get("low_library") == "verified":
            n_low += 1
            if not (r.get("low") or {}).get("accepted"):
                bad.append((k, "lowest held", r.get("low")))
    gates["L1"] = not bad and not errors
    print(f"\nL1: {n_ret} verified returns, {n_low} verified lowest held points;")
    print(f"    refused by the checker: {len(bad)}")
    for item in bad:
        print("   ", item)

    # L2
    flaw = {}
    for name, t in (("base", base), ("change", change)):
        flaw[name] = [
            k for k in keys if any(h["accepted"] for h in t[k].get("held_lower") or [])
        ]
    gates["L2"] = not flaw["change"]
    print(
        "\nL2: verified returns > 1e-6 above a checker-certified held point: "
        f"base {len(flaw['base'])}, change {len(flaw['change'])} {flaw['change']}"
    )
    print(
        "    verified returns > 1e-6 above any held point: "
        + ", ".join(
            f"{n} {sum(bool(t[k].get('held_lower')) for k in keys)}"
            for n, t in (("base", base), ("change", change))
        )
    )

    # L3
    rises = [(k, change[k]["F"] - base[k]["F"]) for k in keys]
    rises = sorted(((k, d) for k, d in rises if d > 1e-9), key=lambda x: -x[1])
    harm = [k for k, _ in rises if change[k]["n_restarts"] >= base[k]["n_restarts"]]
    print(f"\nL3: returned F rises > 1e-9: {len(rises)}; without fewer retries: {harm}")
    for k, d in rises:
        b, c = base[k], change[k]
        print(
            f"    {k[1]:12s} {k[0]:42s} +{d:.2e}  retries {b['n_restarts']} -> "
            f"{c['n_restarts']}, {b['verdict']} -> {c['verdict']}, above best "
            f"{b['F'] - best[k[0]]:.1e} -> {c['F'] - best[k[0]]:.1e}"
        )
    misses_ok = True
    for s in SOLVERS:
        n = [
            sum(t[k]["F"] - best[k[0]] > 1e-4 for k in keys if k[1] == s)
            for t in (base, change)
        ]
        falls = sum(change[k]["F"] < base[k]["F"] - 1e-9 for k in keys if k[1] == s)
        misses_ok &= n[1] <= n[0]
        print(f"    {s:12s} > 1e-4 above the best: {n[0]} -> {n[1]}; F falls: {falls}")
    gates["L3"] = not harm and misses_ok

    # L4, holdout half: no shared candidate leaves ``verified``.
    lost, shared = [], 0
    moves: Counter[str] = Counter()
    for k in keys:
        b = {c["sha"]: c["verdict"] for c in base[k]["candidates"] if c["sha"]}
        c_ = {c["sha"]: c["verdict"] for c in change[k]["candidates"] if c["sha"]}
        for sha in set(b) & set(c_):
            shared += 1
            if b[sha] != c_[sha]:
                moves[f"{b[sha]} -> {c_[sha]}"] += 1
            if b[sha] == "verified" and c_[sha] != "verified":
                lost.append((k, sha))
    gates["L4 (holdout)"] = not lost
    print(f"\nL4: {shared} shared candidates; moves {dict(moves)}; lost: {lost}")

    # Cost
    ratios: dict[tuple[str, str], list[float]] = defaultdict(list)
    for k in keys:
        ratios[k[1], change[k]["stratum"]].append(
            change[k]["time_s"] / base[k]["time_s"]
        )
    gates["Cost"] = all(median(v) <= 1.0 for v in ratios.values())
    print("\nCost: median wall-time ratio change / base")
    for (s, st), v in sorted(ratios.items()):
        print(f"    {s:12s} {st:20s} {median(v):.2f}  (n = {len(v)}, max {max(v):.2f})")

    # Recorded
    print("\nRecorded, not gated")
    for s in SOLVERS:
        ks = [k for k in keys if k[1] == s]
        print(
            f"  {s}: verdicts",
            dict(
                Counter(f"{base[k]['verdict']} -> {change[k]['verdict']}" for k in ks)
            ),
        )
        by: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for k in ks:
            row = by[change[k]["stratum"]]
            row[0] += base[k]["verdict"] == "verified"
            row[1] += change[k]["verdict"] == "verified"
            row[2] += 1
        print(
            "    verified by stratum:",
            {a: f"{b} -> {c} of {n}" for a, (b, c, n) in by.items()},
        )
        print(
            "    retries:",
            *(sum(t[k]["n_restarts"] for k in ks) for t in (base, change)),
        )
        trunc = [k for k in ks if change[k]["stratum"].startswith("truncated")]
        n_c = [sum((t[k]["distinct"] or 0) >= 2 for k in trunc) for t in (base, change)]
        print(
            f"    competing solutions (truncated): {n_c[0]} -> {n_c[1]} of {len(trunc)}"
        )
        print(
            "    certificate, cq:",
            dict(Counter(f"{change[k]['certificate']}/{change[k]['cq']}" for k in ks)),
        )
        missed = [
            k
            for k in ks
            if change[k]["verdict"] != "verified"
            and (change[k].get("returned") or {}).get("accepted")
        ]
        print("    checker-accepted but unverified returns:", missed)

    print(
        "\n" + ", ".join(f"{g}: {'PASS' if ok else 'FAIL'}" for g, ok in gates.items())
    )
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
