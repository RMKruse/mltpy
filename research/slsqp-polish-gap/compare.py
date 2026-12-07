"""#264: SLSQP base versus candidate under the pre-registered criteria.

    python compare.py corpus results/corpus_base.jsonl results/corpus_rule.jsonl
    python compare.py grid results/grid_base.jsonl results/grid_rule.jsonl

Adapted from ``research/trust-constr-polish-widening/compare.py`` (#258); only
the scopes differ. SLSQP polishes nowhere on the base, so there is no control
scope: corpus fits split into Laplace, support-row fits with n ≥ 1000 (above
1000 rows: the rule's branch on raw successes) and the rest.

Criteria (agreed with RMKruse before measuring):

1. No fit leaves ``verified`` (library) or ``accept`` (checker).
2. No fit verified on both trees has a verified F worse than the base by more
   than 1e-4 per unit weight; every |ΔF| above 1e-9 is listed.
3. R parity: judged on the test suite, not here.
4. Cost: the candidate's median fit time is at most 1.5× the base's in every
   cell; per-case slowdowns above 1.5× (and 0.05 s) are listed.

Gains (fits that move into ``verified`` or ``accept``) are reported.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from typing import Any  # heterogeneous JSON records

F_MATERIAL, F_LIST = 1e-4, 1e-9
TIME_RATIO, TIME_FLOOR = 1.5, 0.05


def load(path: str) -> tuple[dict[str, Any], dict[tuple[Any, ...], dict[str, Any]]]:
    env: dict[str, Any] = {}
    recs: dict[tuple[Any, ...], dict[str, Any]] = {}
    for line in open(path):
        r = json.loads(line)
        if "env" in r:
            env = r["env"]
            continue
        recs[key(r)] = r
    return env, recs


MODE = sys.argv[1]


def key(r: dict[str, Any]) -> tuple[Any, ...]:
    if MODE == "corpus":
        return (r["case"],)
    if MODE == "grid":
        return (r["oy"], r["ox"], r["n"], r["scaled"], r["weighted"], r["dist"], r["route"])
    return (r["seed"], r["route"])


def cell(r: dict[str, Any]) -> tuple[Any, ...]:
    if MODE == "corpus":
        size = "n<=1000" if r["n"] <= 1000 else "n>1000"
        return (r["kind"], r["link"], size)
    if MODE == "grid":
        return (f"{r['oy']}x{r['ox']}", r["n"], r["dist"] == "laplace")
    return (r["route"],)


def scope(r: dict[str, Any], b: dict[str, Any]) -> str:
    """Which part of the decision the fit belongs to.

    Above 1000 constraint rows the SLSQP refinement skips every attempt, raw
    successes included, so the rule polishes them all. A support-row fit has
    one row per observation plus the monotonicity rows, so n = 1000 is
    already above 1000 rows.
    """
    if MODE == "corpus":
        if r["link"] == "laplace":
            return "laplace"
        if r["support_rows"] and r["n"] >= 1000:
            return "support rows, n >= 1000"
        return "in scope"
    if MODE == "grid":
        return "laplace" if r["dist"] == "laplace" else "in scope"
    return "in scope" if r["route"] == "library" else "control (auglag)"


def verified(r: dict[str, Any]) -> bool:
    return r.get("raised") is None and r.get("verdict") == "verified"


def accepted(r: dict[str, Any]) -> bool:
    return r.get("raised") is None and bool((r.get("checker") or {}).get("accepted"))


def name(k: tuple[Any, ...]) -> str:
    return " ".join(str(v) for v in k)


def polish_events(r: dict[str, Any]) -> tuple[int, int, int, int]:
    ev = r.get("events", [])
    pol = [e for e in ev if e.get("event") == "active_set_polish"]
    ref = [e for e in ev if e.get("event") == "slsqp_refinement"]
    return (
        len(pol),
        sum(e["accepted"] for e in pol),
        len(ref),
        sum(e["changed"] for e in ref),
    )


def main() -> None:
    env_b, base = load(sys.argv[2])
    env_c, cand = load(sys.argv[3])
    print(f"base: {env_b.get('mltpy_file')}  candidate: {env_c.get('mltpy_file')}")
    keys = sorted(set(base) & set(cand), key=str)
    only = sorted(set(base) ^ set(cand), key=str)
    print(f"paired fits: {len(keys)}; unpaired: {len(only)} {only[:5]}")
    groups: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    for k in keys:
        groups[scope(cand[k], base[k])].append(k)
    for sc, ks in sorted(groups.items()):
        print(f"\n## {sc}: {len(ks)} fits")
        lost_v = [k for k in ks if verified(base[k]) and not verified(cand[k])]
        lost_a = [k for k in ks if accepted(base[k]) and not accepted(cand[k])]
        gain_v = [k for k in ks if verified(cand[k]) and not verified(base[k])]
        gain_a = [k for k in ks if accepted(cand[k]) and not accepted(base[k])]
        raised_b = sum(base[k].get("raised") is not None for k in ks)
        raised_c = sum(cand[k].get("raised") is not None for k in ks)
        print(
            f"verified {sum(map(verified, (base[k] for k in ks)))} -> "
            f"{sum(map(verified, (cand[k] for k in ks)))}; "
            f"accepted {sum(map(accepted, (base[k] for k in ks)))} -> "
            f"{sum(map(accepted, (cand[k] for k in ks)))}; raised {raised_b} -> {raised_c}"
        )
        print(f"C1 lost verified: {len(lost_v)} {[name(k) for k in lost_v]}")
        print(f"C1 lost accepted: {len(lost_a)} {[name(k) for k in lost_a]}")
        print(f"gains verified: {len(gain_v)} {[name(k) for k in gain_v]}")
        print(f"gains accepted: {len(gain_a)} {[name(k) for k in gain_a]}")
        for k in gain_v + [k for k in lost_v if k not in gain_v]:
            b, c = base[k], cand[k]
            print(
                f"   {name(k)}: {b.get('raised') or b.get('verdict')} F={b.get('F')} -> "
                f"{c.get('raised') or c.get('verdict')} F={c.get('F')}"
            )
        both = [k for k in ks if verified(base[k]) and verified(cand[k])]
        dF = {k: cand[k]["F"] - base[k]["F"] for k in both}
        worse = [k for k in both if dF[k] > F_MATERIAL]
        listed = sorted((k for k in both if abs(dF[k]) > F_LIST), key=lambda k: dF[k])
        identical = sum(
            base[k].get("theta") == cand[k].get("theta") and base[k]["F"] == cand[k]["F"]
            for k in both
        )
        print(
            f"C2 verified on both: {len(both)}, bit-identical theta and F: {identical}; "
            f"worse by >{F_MATERIAL:g}: {len(worse)}; |dF|>{F_LIST:g}: {len(listed)}"
        )
        if both:
            print(f"   dF range [{min(dF.values()):.3g}, {max(dF.values()):.3g}]")
        for k in listed:
            print(f"   {name(k)}: dF = {dF[k]:+.3g}")
        # Returned F whatever the verdict (Laplace has no verified route).
        ret = [
            k
            for k in ks
            if base[k].get("raised") is None and cand[k].get("raised") is None
        ]
        dR = sorted(cand[k]["F"] - base[k]["F"] for k in ret)
        if dR:
            print(
                f"   returned F, any verdict ({len(dR)} fits): dF range "
                f"[{dR[0]:.3g}, {dR[-1]:.3g}], median {statistics.median(dR):.3g}; "
                f"worse by >{F_LIST:g}: {sum(d > F_LIST for d in dR)}, "
                f"better by >{F_LIST:g}: {sum(d < -F_LIST for d in dR)}"
            )
        # Cost by cell.
        cells: dict[tuple[Any, ...], list[tuple[float, float]]] = defaultdict(list)
        for k in ks:
            cells[cell(cand[k])].append((base[k]["time_s"], cand[k]["time_s"]))
        worst = []
        for c, ts in sorted(cells.items(), key=str):
            mb = statistics.median(t[0] for t in ts)
            mc = statistics.median(t[1] for t in ts)
            worst.append((mc / mb if mb > 0 else float("nan"), c, mb, mc, len(ts)))
        worst.sort(key=lambda w: -w[0])
        over = [w for w in worst if w[0] > TIME_RATIO]
        print(f"C4 cells with median ratio > {TIME_RATIO}: {len(over)} of {len(worst)}")
        for w in worst[:6]:
            print(
                f"   {name(w[1])}: median {w[2]:.3f}s -> {w[3]:.3f}s (x{w[0]:.2f}, {w[4]} fits)"
            )
        slow = [
            k
            for k in ks
            if cand[k]["time_s"] > TIME_RATIO * base[k]["time_s"]
            and cand[k]["time_s"] - base[k]["time_s"] > TIME_FLOOR
        ]
        print(f"   per-fit slowdowns > {TIME_RATIO}x and > {TIME_FLOOR}s: {len(slow)}")
        for k in slow:
            print(
                f"   {name(k)}: {base[k]['time_s']:.3f}s -> {cand[k]['time_s']:.3f}s "
                f"({cand[k].get('raised') or cand[k].get('verdict')})"
            )
        tb = sum(base[k]["time_s"] for k in ks)
        tc = sum(cand[k]["time_s"] for k in ks)
        print(f"   total time {tb:.1f}s -> {tc:.1f}s")
        if MODE == "corpus":
            agg = [0, 0, 0, 0]
            for k in ks:
                for i, v in enumerate(polish_events(cand[k])):
                    agg[i] += v
            print(
                f"candidate attempts: polish run {agg[0]}, accepted {agg[1]}; "
                f"SLSQP refinement run {agg[2]}, changed {agg[3]}"
            )


if __name__ == "__main__":
    main()
