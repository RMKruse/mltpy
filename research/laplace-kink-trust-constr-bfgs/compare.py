"""#265: apply the pre-registered criteria to measure.py's holdout records.

    python compare.py results/holdout_*.jsonl [--r results/r_reference.json]

Pre-registered (https://github.com/RMKruse/mltpy/issues/265#issuecomment-7490398327).
Gaps are F per unit weight above the lowest of the four routes.

Untruncated kink fits (#259's per-design criteria):
  U1. no fit leaves ``verified`` or ``accept`` (hess -> bfgs);
  U2. BFGS is more than 1e-6 above the lowest route in strictly fewer designs
      than the Hessian, with a median gap no larger;
  U3. no fit's F is worse than the Hessian's by more than 1e-4 (a raise is
      F = +inf; a design where both raise is excluded).
Truncated kink fits (aggregate):
  T1. BFGS > 1e-6 above the lowest route in no more designs than the Hessian;
  T2. its median gap is no larger;
  T3. its worst gap is no larger;
  T4. #(BFGS > 1e-4 worse than hess) <= #(hess > 1e-4 worse than BFGS);
  T5. its net ``verified`` count is no lower.
Cost (all kink cells; a cell is a design without its seed):
  C. the median per-cell bfgs/hess median-time ratio <= 1.5, and the total
     BFGS time no larger than the Hessian's. Cells over 1.5 are reported.
R parity is run separately (kink_route.py); the R reference is not a gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "laplace-shift-trust-constr-hessian"))
from compare import F, accepted, cell, fmt, load, verified  # noqa: E402  (#259)

ROUTES = ("hess", "bfgs", "auglag", "slsqp")
GAP = 1e-6
WORSE = 1e-4
COST = 1.5


def gaps(designs: dict[str, dict[str, Any]], route: str) -> dict[str, float]:
    out = {}
    for k, rs in designs.items():
        lo = min(F(rs[r]) for r in ROUTES if r in rs)
        out[k] = F(rs[route]) - lo if F(rs[route]) != float("inf") else float("inf")
    return out


def overview(name: str, designs: dict[str, dict[str, Any]]) -> None:
    print(f"\n### {name} ({len(designs)} designs)\n")
    print(
        "| route | verified | accepted | raised | >1e-6 above lowest | median gap | worst gap |"
    )
    print("|---|---|---|---|---|---|---|")
    for r in ROUTES:
        g = gaps(designs, r)
        rs = [v[r] for v in designs.values()]
        print(
            f"| {r} | {sum(map(verified, rs))} | {sum(map(accepted, rs))} "
            f"| {sum(bool(x.get('raised')) for x in rs)} "
            f"| {sum(v > GAP for v in g.values())} | {fmt(median(g.values()))} "
            f"| {fmt(max(g.values()))} |"
        )


def worse(
    designs: dict[str, dict[str, Any]], a: str, b: str
) -> list[tuple[str, float]]:
    """Designs where route a's F is worse than route b's by more than WORSE."""
    out = []
    for k, rs in designs.items():
        fa, fb = F(rs[a]), F(rs[b])
        if fa == fb == float("inf"):
            continue
        if fa - fb > WORSE:
            out.append((k, fa - fb))
    return sorted(out)


def verdict(ok: bool) -> str:
    return "passes" if ok else "FAILS"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--r", default=None)
    args = ap.parse_args()
    by = load(args.paths)
    designs = {k: v for k, v in by.items() if set(ROUTES) <= v.keys()}
    missing = sorted(k for k in by if k not in designs)
    print(f"# #265 holdout: {len(designs)} designs with all four routes")
    if missing:
        print(f"\nmissing a route: {missing}")
    not_kink = sorted(k for k, v in designs.items() if not v["hess"]["has_exact"])
    if not_kink:
        print(f"\nnot kink fits (excluded): {not_kink}")
    kink = {k: v for k, v in designs.items() if v["hess"]["has_exact"]}
    untr = {k: v for k, v in kink.items() if not v["hess"]["truncated"]}
    trunc = {k: v for k, v in kink.items() if v["hess"]["truncated"]}

    print("\n## Verdicts and gaps per stratum")
    overview("untruncated kink", untr)
    overview("truncated kink", trunc)

    # ---- untruncated
    print("\n## Untruncated kink fits")
    left = [
        (k, what)
        for k, rs in sorted(untr.items())
        for what, test in (("verified", verified), ("accept", accepted))
        if test(rs["hess"]) and not test(rs["bfgs"])
    ]
    gained = [
        (k, what)
        for k, rs in sorted(untr.items())
        for what, test in (("verified", verified), ("accept", accepted))
        if test(rs["bfgs"]) and not test(rs["hess"])
    ]
    print(
        f"\nU1 {verdict(not left)}: leaving {left or 'none'}; gaining {gained or 'none'}"
    )
    gh, gb = gaps(untr, "hess"), gaps(untr, "bfgs")
    nh, nb = sum(v > GAP for v in gh.values()), sum(v > GAP for v in gb.values())
    mh, mb = median(gh.values()), median(gb.values())
    print(
        f"\nU2 {verdict(nb < nh and mb <= mh)}: >1e-6 above lowest hess {nh}, bfgs {nb};"
        f" median gap hess {fmt(mh)}, bfgs {fmt(mb)}"
    )
    w = worse(untr, "bfgs", "hess")
    print(
        f"\nU3 {verdict(not w)}: BFGS >1e-4 worse than hess: {[(k, fmt(g)) for k, g in w] or 'none'}"
    )
    print(
        f"   (reverse, hess >1e-4 worse than BFGS: {len(worse(untr, 'hess', 'bfgs'))})"
    )
    untr_ok = not left and nb < nh and mb <= mh and not w

    # ---- truncated
    print("\n## Truncated kink fits")
    th, tb = gaps(trunc, "hess"), gaps(trunc, "bfgs")
    t1 = (sum(v > GAP for v in tb.values()), sum(v > GAP for v in th.values()))
    t2 = (median(tb.values()), median(th.values()))
    t3 = (max(tb.values()), max(th.values()))
    wb, wh = worse(trunc, "bfgs", "hess"), worse(trunc, "hess", "bfgs")
    vb = sum(verified(v["bfgs"]) for v in trunc.values())
    vh = sum(verified(v["hess"]) for v in trunc.values())
    print(
        f"\nT1 {verdict(t1[0] <= t1[1])}: >1e-6 above lowest bfgs {t1[0]}, hess {t1[1]}"
    )
    print(
        f"T2 {verdict(t2[0] <= t2[1])}: median gap bfgs {fmt(t2[0])}, hess {fmt(t2[1])}"
    )
    print(
        f"T3 {verdict(t3[0] <= t3[1])}: worst gap bfgs {fmt(t3[0])}, hess {fmt(t3[1])}"
    )
    print(
        f"T4 {verdict(len(wb) <= len(wh))}: BFGS >1e-4 worse {len(wb)}, hess >1e-4 worse {len(wh)}"
    )
    for k, g in wb:
        print(
            f"   bfgs worse: {k} {fmt(g)} (hess {trunc[k]['hess']['verdict']}, bfgs {trunc[k]['bfgs']['verdict']})"
        )
    for k, g in wh:
        print(
            f"   hess worse: {k} {fmt(g)} (hess {trunc[k]['hess']['verdict']}, bfgs {trunc[k]['bfgs']['verdict']})"
        )
    lv = [
        k
        for k, v in sorted(trunc.items())
        if verified(v["hess"]) and not verified(v["bfgs"])
    ]
    gv = [
        k
        for k, v in sorted(trunc.items())
        if verified(v["bfgs"]) and not verified(v["hess"])
    ]
    print(
        f"T5 {verdict(vb >= vh)}: verified bfgs {vb}, hess {vh}; leaving {lv or 'none'}; gaining {gv or 'none'}"
    )
    trunc_ok = (
        t1[0] <= t1[1]
        and t2[0] <= t2[1]
        and t3[0] <= t3[1]
        and len(wb) <= len(wh)
        and vb >= vh
    )

    # ---- cost
    print("\n## Cost (kink cells)")
    cells: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for k, rs in kink.items():
        for r in ROUTES:
            cells[cell(k)][r].append(rs[r]["time_s"])
    ratios = {c: median(v["bfgs"]) / median(v["hess"]) for c, v in cells.items()}
    tot = {r: sum(sum(v[r]) for v in cells.values()) for r in ROUTES}
    med = median(ratios.values())
    cost_ok = med <= COST and tot["bfgs"] <= tot["hess"]
    print(
        f"\nC {verdict(cost_ok)}: {len(cells)} cells; median ratio {med:.2f}; "
        f"total s hess {tot['hess']:.1f}, bfgs {tot['bfgs']:.1f} "
        f"(auglag {tot['auglag']:.1f}, slsqp {tot['slsqp']:.1f})"
    )
    over = sorted(((r, c) for c, r in ratios.items() if r > COST), reverse=True)
    print("\n| cell over 1.5x | bfgs/hess | hess s | bfgs s |\n|---|---|---|---|")
    for r, c in over:
        print(
            f"| {c} | {r:.2f} | {median(cells[c]['hess']):.3f} | {median(cells[c]['bfgs']):.3f} |"
        )

    # ---- raw exits
    print("\n## Raw trust-constr exits on kink fits (attempts)\n")
    for route in ("hess", "bfgs"):
        st: dict[int, int] = defaultdict(int)
        for rs in kink.values():
            for e in rs[route]["events"]:
                if e.get("event") == "trust-constr" and "status" in e:
                    st[e["status"]] += 1
        print(
            f"- {route}: "
            + ", ".join(f"status {s}: {n}" for s, n in sorted(st.items()))
        )

    # ---- R
    if args.r:
        rr = json.loads(Path(args.r).read_text())
        print(f"\n## R reference (not a gate): {rr['env']}\n")
        print(
            "| cell | R F | hess - R | bfgs - R | auglag - R |\n|---|---|---|---|---|"
        )
        for f in rr["fits"]:
            if "F" not in f or f["case"] not in designs:
                print(f"| {f['case']} | {f.get('error', 'missing')} | | | |")
                continue
            rs = designs[f["case"]]
            print(
                f"| {f['case']} | {f['F']:.6f} | {F(rs['hess']) - f['F']:.2g} "
                f"| {F(rs['bfgs']) - f['F']:.2g} | {F(rs['auglag']) - f['F']:.2g} |"
            )

    print("\n## Outcome\n")
    print(f"- untruncated kink fits: {verdict(untr_ok)}")
    print(f"- truncated kink fits: {verdict(trunc_ok)}")
    print(f"- cost: {verdict(cost_ok)}")


if __name__ == "__main__":
    main()
