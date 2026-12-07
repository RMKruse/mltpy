"""#259: detail behind the failing criteria (C1, C3, C4), for the ticket.

python details.py results/grid_*.jsonl
"""

from __future__ import annotations

import sys
from statistics import median

from compare import COST, F, accepted, cell, load, verified


def main() -> None:
    by = load(sys.argv[1:])

    def lowest(rs: dict) -> float:
        return min(F(r) for r in rs.values())

    print("## C1 and C3 designs: F above the lowest route, verdicts, kink rows\n")
    print(
        "| design | hess gap | bfgs gap | auglag gap | slsqp gap | hess | bfgs | bfgs on-kink rows |"
    )
    print("|---|---|---|---|---|---|---|---|")
    names = set()
    for name, rs in by.items():
        h, b = rs["hess"], rs["bfgs"]
        if (verified(h) and not verified(b)) or (accepted(h) and not accepted(b)):
            names.add(name)
        if F(b) - F(h) > 1e-4:
            names.add(name)
    for name in sorted(names):
        rs = by[name]
        lo = lowest(rs)
        g = {k: F(r) - lo for k, r in rs.items()}
        print(
            f"| {name} | {g['hess']:.2g} | {g['bfgs']:.2g} | {g['auglag']:.2g} | "
            f"{g['slsqp']:.2g} | {rs['hess'].get('verdict')} | {rs['bfgs'].get('verdict')} | "
            f"{rs['bfgs'].get('checker', {}).get('on_kink')} |"
        )

    print("\n## C4 cells over the bound: median seconds per route\n")
    print("| cell | bfgs/hess | hess s | bfgs s | auglag s | slsqp s |")
    print("|---|---|---|---|---|---|")
    cells: dict[str, list[dict]] = {}
    for name, rs in by.items():
        cells.setdefault(cell(name), []).append(rs)
    rows = []
    for c, lst in cells.items():
        ratio = median(rs["bfgs"]["time_s"] / rs["hess"]["time_s"] for rs in lst)
        if ratio > COST:
            t = {
                k: median(rs[k]["time_s"] for rs in lst)
                for k in ("hess", "bfgs", "auglag", "slsqp")
            }
            rows.append((ratio, c, t))
    for ratio, c, t in sorted(rows, reverse=True):
        print(
            f"| {c} | {ratio:.2f} | {t['hess']:.3f} | {t['bfgs']:.3f} | "
            f"{t['auglag']:.3f} | {t['slsqp']:.3f} |"
        )

    print("\n## Kink designs: hess raw trust-constr exits\n")
    stat: dict[tuple[str, int], int] = {}
    for rs in by.values():
        if not rs["hess"]["has_exact"]:
            continue
        for route in ("hess", "bfgs"):
            for e in rs[route]["events"]:
                if e["event"] == "trust-constr":
                    key = (route, e.get("status", -1))
                    stat[key] = stat.get(key, 0) + 1
    for k in sorted(stat):
        print(f"  {k[0]} status {k[1]}: {stat[k]} attempts")


if __name__ == "__main__":
    main()
