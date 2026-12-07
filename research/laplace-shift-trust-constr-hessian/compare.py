"""#259: apply the pre-registered criteria to measure.py's records.

    python compare.py results/grid_*.jsonl [--r results/r_reference.json]

Criteria (pre-registered, issue #259):
1. No fit leaves ``verified`` (library) or ``accept`` (checker): hess -> bfgs.
2. Kink fits (positive-weight exact rows): BFGS ends more than 1e-6 above the
   lowest route in strictly fewer designs than the Hessian route, with a median
   gap no larger.
3. No fit's F is worse than the Hessian route's by more than 1e-4 per unit
   weight. A raise is F = +inf; a design where both raise is excluded.
4. Median time bfgs / hess <= 1.5 in every cell (a cell is a design without
   its seed).
5. R parity on vcov_laplace_* (run separately with bfgs_route.py).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

GAP = 1e-6
WORSE = 1e-4
COST = 1.5


def load(paths: list[str]) -> dict[str, dict[str, dict[str, Any]]]:
    by: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for p in paths:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            if "case" in r:
                by[r["case"]][r["route"]] = r
    return by


def F(r: dict[str, Any]) -> float:
    return float("inf") if r.get("raised") else float(r["F"])


def verified(r: dict[str, Any]) -> bool:
    return not r.get("raised") and r.get("verdict") == "verified"


def accepted(r: dict[str, Any]) -> bool:
    return not r.get("raised") and bool(r.get("checker", {}).get("accepted"))


def cell(name: str) -> str:
    return re.sub(r"_(seed|s)\d+$", "", name)


def stratum(routes: dict[str, dict[str, Any]]) -> str:
    return "kink" if routes["hess"]["has_exact"] else "censored-only"


def fmt(x: float) -> str:
    return "inf" if x == float("inf") else f"{x:.2g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--r", default=None)
    args = ap.parse_args()
    by = load(args.paths)
    designs = {k: v for k, v in by.items() if {"hess", "bfgs"} <= v.keys()}
    print(f"designs with both trust-constr routes: {len(designs)}")
    missing = sorted(k for k, v in by.items() if len(v) < 4)
    if missing:
        print(f"designs missing a route: {missing}")

    # ---- overview per stratum and route
    print("\n## Verdicts per stratum and route\n")
    print(
        "| stratum | designs | route | verified | accepted | raised | >1e-6 above lowest | median gap | worst gap |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    gaps: dict[tuple[str, str], list[float]] = defaultdict(list)
    for name, rs in designs.items():
        lowest = min(F(r) for r in rs.values())
        for route, r in rs.items():
            gaps[(stratum(rs), route)].append(F(r) - lowest)
    for st in ("kink", "censored-only"):
        names = [k for k, v in designs.items() if stratum(v) == st]
        for route in ("hess", "bfgs", "auglag", "slsqp"):
            rows = [designs[k][route] for k in names if route in designs[k]]
            g = gaps[(st, route)]
            print(
                f"| {st} | {len(names)} | {route} | {sum(map(verified, rows))} | "
                f"{sum(map(accepted, rows))} | {sum(bool(r.get('raised')) for r in rows)} | "
                f"{sum(x > GAP for x in g)} | {fmt(median(g))} | {fmt(max(g))} |"
            )

    # ---- criterion 1
    c1 = []
    for name, rs in designs.items():
        h, b = rs["hess"], rs["bfgs"]
        if verified(h) and not verified(b):
            c1.append(
                (
                    name,
                    "verified",
                    h.get("verdict"),
                    b.get("raised") or b.get("verdict"),
                )
            )
        if accepted(h) and not accepted(b):
            c1.append((name, "accept", "accepted", b.get("raised") or b.get("checker")))
    gained = [
        name
        for name, rs in designs.items()
        if (verified(rs["bfgs"]) and not verified(rs["hess"]))
        or (accepted(rs["bfgs"]) and not accepted(rs["hess"]))
    ]
    print(f"\n## C1: fits leaving verified/accept on BFGS: {len(c1)}")
    for row in c1:
        print("  ", row)
    print(f"   (fits gaining verified/accept on BFGS: {len(gained)}: {gained})")

    # ---- criterion 2
    kink = [k for k, v in designs.items() if stratum(v) == "kink"]
    gh = gaps[("kink", "hess")]
    gb = gaps[("kink", "bfgs")]
    nh, nb = sum(x > GAP for x in gh), sum(x > GAP for x in gb)
    c2 = nb < nh and median(gb) <= median(gh)
    print(
        f"\n## C2 (kink fits, {len(kink)}): >1e-6 above lowest: hess {nh}, bfgs {nb}; "
        f"median gap hess {fmt(median(gh))}, bfgs {fmt(median(gb))} -> "
        f"{'passes' if c2 else 'fails'}"
    )

    # ---- criterion 3
    c3, both_raise = [], []
    for name, rs in sorted(designs.items()):
        fh, fb = F(rs["hess"]), F(rs["bfgs"])
        if fh == fb == float("inf"):
            both_raise.append(name)
            continue
        if fb - fh > WORSE:
            c3.append(
                (
                    name,
                    fmt(fb - fh),
                    rs["hess"].get("verdict"),
                    rs["bfgs"].get("raised") or rs["bfgs"].get("verdict"),
                )
            )
    print(
        f"\n## C3: fits where BFGS is > 1e-4 worse than hess: {len(c3)} (both raise, excluded: {both_raise})"
    )
    for row in c3:
        print("  ", row)
    rev = [
        (
            name,
            fmt(F(rs["hess"]) - F(rs["bfgs"])),
            rs["hess"].get("raised") or rs["hess"].get("verdict"),
            rs["bfgs"].get("verdict"),
        )
        for name, rs in sorted(designs.items())
        if F(rs["hess"]) - F(rs["bfgs"]) > WORSE
    ]
    print(f"   (reverse: hess > 1e-4 worse than BFGS: {len(rev)})")
    for row in rev:
        print("    ", row)

    # ---- criterion 4
    ratios: dict[str, list[float]] = defaultdict(list)
    for name, rs in designs.items():
        ratios[cell(name)].append(rs["bfgs"]["time_s"] / rs["hess"]["time_s"])
    over = {c: median(v) for c, v in ratios.items() if median(v) > COST}
    allm = sorted(median(v) for v in ratios.values())
    print(
        f"\n## C4: cells {len(ratios)}; median bfgs/hess per cell: min {allm[0]:.2f}, "
        f"median {median(allm):.2f}, max {allm[-1]:.2f}; cells over {COST}: {len(over)}"
    )
    for c, v in sorted(over.items(), key=lambda kv: -kv[1]):
        print(f"   {c}: x{v:.2f}")
    tot = {
        route: sum(rs[route]["time_s"] for rs in designs.values())
        for route in ("hess", "bfgs", "auglag", "slsqp")
        if all(route in rs for rs in designs.values())
    }
    print(f"   total time per route (s): { {k: round(v, 1) for k, v in tot.items()} }")

    # ---- by group / censoring for the kink gap
    print("\n## Gap > 1e-6 above lowest, per censoring type (grid) / corpus\n")
    print(
        "| censoring | designs | hess | bfgs | auglag | slsqp | hess median | bfgs median |"
    )
    print("|---|---|---|---|---|---|---|---|")
    groups: dict[str, list[str]] = defaultdict(list)
    for name, rs in designs.items():
        groups[rs["hess"].get("censoring", "corpus")].append(name)
    for g, names in sorted(groups.items()):
        cnt = {}
        meds = {}
        for route in ("hess", "bfgs", "auglag", "slsqp"):
            gg = [
                F(designs[k][route]) - min(F(r) for r in designs[k].values())
                for k in names
                if route in designs[k]
            ]
            cnt[route] = sum(x > GAP for x in gg)
            meds[route] = median(gg)
        print(
            f"| {g} | {len(names)} | {cnt['hess']} | {cnt['bfgs']} | {cnt['auglag']} | {cnt['slsqp']} | {fmt(meds['hess'])} | {fmt(meds['bfgs'])} |"
        )

    # ---- R reference
    if args.r:
        rr = json.loads(Path(args.r).read_text())
        print(f"\n## R reference ({rr['env']})\n")
        print("| case | F_R - lowest mltpy | hess - F_R | bfgs - F_R |")
        print("|---|---|---|---|")
        for fit in rr["fits"]:
            rs = designs.get(fit["case"])
            if rs is None or "F" not in fit:
                continue
            lowest = min(F(r) for r in rs.values())
            print(
                f"| {fit['case']} | {fit['F'] - lowest:.2e} | "
                f"{F(rs['hess']) - fit['F']:.2e} | {F(rs['bfgs']) - fit['F']:.2e} |"
            )

    verdict = not c1 and c2 and not c3 and not over
    print(
        f"\n## Overall (C1-C4): {'BFGS adopted' if verdict else 'Hessian stays'}"
        f" (C1 {'ok' if not c1 else 'fails'}, C2 {'ok' if c2 else 'fails'},"
        f" C3 {'ok' if not c3 else 'fails'}, C4 {'ok' if not over else 'fails'})"
    )


if __name__ == "__main__":
    main()
