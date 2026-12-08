"""#274: gates P1-P4, cost, demotion rules and recorded quantities.

Usage::

    python summarise.py --change "results/fresh_change_*.jsonl" \
        --base "results/fresh_base_*.jsonl" --r results/r_reference_fresh.json

Pre-registered in ADR 0008's amendment of 2026-12-08 (and #273's resolution).
Gaps are per unit weight, against the best returned F of any route: each
solver on either tree, and mlt 1.8.4 where it has a reference.

Readings, decided by RMKruse on 2026-12-08 after the development run and
before the fresh holdout ran (#274):

- P1's "on auglag and on the truncated strata it at least halves": auglag
  halves on its own; the truncated strata halve on the count pooled over the
  three solvers. The per-solver counts are reported too.
- P3's "no strict, convex or MFCQ verdict moves": no certification is lost,
  i.e. no strict ``accepted``, convex ``certified`` or MFCQ ``certified``
  verdict of the base becomes anything else at the same fit. Every move is
  reported.

Cost's "<= 1.5 per solver x stratum cell, and <= 3 in the worst cell" is
gated on reading A, every cell's median ratio <= 1.5, the stricter one;
reading B, the median over cells <= 1.5 and the worst cell's median <= 3, is
reported beside it.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
from collections import Counter, defaultdict
from statistics import median
from typing import Any  # heterogeneous JSON records

SOLVERS = ("auglag", "slsqp", "trust-constr")
STRATA = ("convex", "scaled", "interaction", "truncated", "truncated_weighted")
TRUNC = ("truncated", "truncated_weighted")
MISS = 1e-9


def load(pattern: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(glob.glob(pattern)):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if "case" in r:
                    out[(r["case"], r["solver"])] = r
    return out


def ok(r: dict[str, Any] | None) -> bool:
    return r is not None and r.get("raised") is None and r.get("F") is not None


def kink_cert(j: dict[str, Any] | None, aligned: bool = False) -> bool:
    if not j:
        return False
    if j.get("kink") == "certified":
        return True
    return aligned and j.get("sign_aligned") == "certified"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--change", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--r", default=None)
    args = ap.parse_args()
    ch, ba = load(args.change), load(args.base)
    r_ref: dict[str, float] = {}
    if args.r:
        with open(args.r) as fh:
            r_ref = {f["case"]: f["F"] for f in json.load(fh)["fits"] if f.get("F")}
    keys = sorted(set(ch) | set(ba))
    cases = sorted({k[0] for k in keys})
    stratum = {k[0]: (ch.get(k) or ba[k])["stratum"] for k in keys}
    best: dict[str, float] = {}
    for c in cases:
        vals = [t[(c, s)]["F"] for t in (ch, ba) for s in SOLVERS if ok(t.get((c, s)))]
        if c in r_ref:
            vals.append(r_ref[c])
        best[c] = min(vals)

    def gap(r: dict[str, Any]) -> float:
        return r["F"] - best[r["case"]]

    print(f"designs {len(cases)}; fits change {len(ch)}, base {len(ba)}")
    raised = Counter(
        (tree, k[1]) for tree, t in (("change", ch), ("base", ba))
        for k, r in t.items() if not ok(r)
    )  # fmt: skip
    print("raised:", dict(raised) or "none")

    # ---------------------------------------------------------------- P1
    print("\nP1 precision: returns more than 1e-9 above the best")
    p1 = True
    pooled = {"base": 0, "change": 0}
    for s in SOLVERS:
        cnt = {}
        for tree, t in (("change", ch), ("base", ba)):
            cnt[tree] = Counter(
                stratum[c] for c in cases if ok(t.get((c, s))) and gap(t[(c, s)]) > MISS
            )
        tot_c, tot_b = sum(cnt["change"].values()), sum(cnt["base"].values())
        falls = tot_c < tot_b
        halves = tot_c <= tot_b / 2 if s == "auglag" else True
        line = f"  {s:12s} base {tot_b:3d} -> change {tot_c:3d}  falls={falls}"
        if s == "auglag":
            line += f" halves={halves}"
        per = {st: (cnt["base"][st], cnt["change"][st]) for st in STRATA}
        print(line, " per stratum (base, change):", per)
        trunc_b = sum(cnt["base"][st] for st in TRUNC)
        trunc_c = sum(cnt["change"][st] for st in TRUNC)
        pooled["base"] += trunc_b
        pooled["change"] += trunc_c
        print(f"    truncated strata (reported): {trunc_b} -> {trunc_c}")
        p1 &= falls and halves
    trunc_halves = pooled["change"] <= pooled["base"] / 2
    print(
        f"  truncated strata pooled over solvers: {pooled['base']} -> "
        f"{pooled['change']}, halves={trunc_halves}"
    )
    p1 &= trunc_halves
    print(f"  P1 {'pass' if p1 else 'FAIL'}")
    p1_by_stratum = {}
    for st in STRATA:
        good = True
        for s in SOLVERS:
            b = sum(
                1 for c in cases if stratum[c] == st and ok(ba.get((c, s)))
                and gap(ba[(c, s)]) > MISS
            )  # fmt: skip
            n = sum(
                1 for c in cases if stratum[c] == st and ok(ch.get((c, s)))
                and gap(ch[(c, s)]) > MISS
            )  # fmt: skip
            good &= n < b or (b == 0 and n == 0)
        p1_by_stratum[st] = good
    print("  per-stratum falls (all solvers):", p1_by_stratum)

    # ---------------------------------------------------------------- P2
    worse = [
        (ch[k]["F"] - ba[k]["F"], k) for k in keys
        if ok(ch.get(k)) and ok(ba.get(k)) and ch[k]["F"] - ba[k]["F"] > 1e-12
    ]  # fmt: skip
    newly_raised = [k for k in keys if ok(ba.get(k)) and not ok(ch.get(k))]
    print(f"\nP2 never worse: {len(worse)} returns rise by more than 1e-12; "
          f"{len(newly_raised)} newly raise")  # fmt: skip
    for d, k in sorted(worse, reverse=True)[:15]:
        print(f"    +{d:.3e}  {k}")
    for k in newly_raised:
        print(f"    newly raises: {k} {ch[k].get('raised')}")
    p2 = not worse and not newly_raised
    print(f"  P2 {'pass' if p2 else 'FAIL'}")

    # ---------------------------------------------------------------- P3
    ver_moves = [
        (k, ba[k].get("verdict"), ch[k].get("verdict")) for k in keys
        if ok(ch.get(k)) and ok(ba.get(k))
        and (ba[k].get("verdict") == "verified") != (ch[k].get("verdict") == "verified")
    ]  # fmt: skip
    print(f"\nP3 soundness: verified verdict moves {len(ver_moves)}")
    for m in ver_moves[:10]:
        print("   ", m)
    checker_moves: Counter[str] = Counter()
    lost: list[tuple[Any, str]] = []
    examples: dict[str, list[Any]] = defaultdict(list)
    for k in keys:
        if not (ok(ch.get(k)) and ok(ba.get(k))):
            continue
        for which in ("returned", "low"):
            jb, jc = ba[k].get(which), ch[k].get(which)
            if not jb or not jc:
                continue
            for v in ("strict", "convex", "mfcq"):
                if jb.get(v) != jc.get(v):
                    tag = f"{which}.{v} {jb.get(v)}->{jc.get(v)}"
                    checker_moves[tag] += 1
                    examples[tag].append(k)
                    if jb.get(v) in ("accepted", "certified"):
                        lost.append((k, tag))
    print("  strict/convex/MFCQ moves:", dict(checker_moves) or "none")
    for tag, ks in examples.items():
        print(f"    {tag}: {ks[:4]}")
    print(f"  certifications lost: {len(lost)}")
    for k, tag in lost:
        print(f"    {k}: {tag}")
    moved_verified = Counter(
        k[1] for k in keys
        if ok(ch.get(k)) and ok(ba.get(k)) and ba[k].get("verdict") == "verified"
        and ch[k]["sha"] != ba[k]["sha"]
    )  # fmt: skip
    print(f"  verified returns whose θ moved (recorded): {dict(moved_verified)}")
    p3 = not ver_moves and not lost
    print(f"  P3 (holdout part) {'pass' if p3 else 'FAIL'}; bit-identity is "
          "judged on the suite and corpora (compare_identity.py)")  # fmt: skip

    # ---------------------------------------------------------------- P4
    print("\nP4 R: exact cells more than 1e-9 above mlt 1.8.4")
    p4 = True
    for c in sorted(r_ref):
        for s in SOLVERS:
            rc, rb = ch.get((c, s)), ba.get((c, s))
            if not ok(rc):
                p4 = False
                print(f"    {c} {s}: change raised")
                continue
            dc = rc["F"] - r_ref[c]
            db = rb["F"] - r_ref[c] if ok(rb) else float("inf")
            if dc > MISS and not db > MISS:
                p4 = False
            if dc > MISS or db > MISS:
                print(f"    {c} {s}: change {dc:+.2e}, base {db:+.2e}")
    print(f"  {len(r_ref)} cells; P4 {'pass' if p4 else 'FAIL'}")

    # ---------------------------------------------------------------- Cost
    print("\nCost: median wall-time ratio change/base per solver x stratum")
    cells: dict[tuple[str, str], float] = {}
    for s in SOLVERS:
        for st in STRATA:
            ratios = [
                ch[(c, s)]["time_s"] / ba[(c, s)]["time_s"] for c in cases
                if stratum[c] == st and (c, s) in ch and (c, s) in ba
                and ba[(c, s)]["time_s"] > 0
            ]  # fmt: skip
            if ratios:
                cells[(s, st)] = median(ratios)
                print(f"    {s:12s} {st:20s} median {median(ratios):5.2f} "
                      f"max {max(ratios):6.2f} (n={len(ratios)})")  # fmt: skip
    worst = max(cells.values())
    cost_a = all(v <= 1.5 for v in cells.values())
    cost_b = median(cells.values()) <= 1.5 and worst <= 3
    print(f"  worst cell median {worst:.2f}; reading A (every cell <= 1.5) "
          f"{'pass' if cost_a else 'FAIL'}; reading B (median of cells <= 1.5, "
          f"worst <= 3) {'pass' if cost_b else 'FAIL'}")  # fmt: skip
    cost_by_solver = {
        s: all(v <= 1.5 for (s2, _), v in cells.items() if s2 == s) for s in SOLVERS
    }
    cost_by_stratum = {
        st: all(v <= 1.5 for (_, st2), v in cells.items() if st2 == st) for st in STRATA
    }
    print("  reading A by solver:", cost_by_solver, " by stratum:", cost_by_stratum)

    # ---------------------------------------------------------------- Demotion
    print("\nDemotion rules")
    slsqp_improves = any(
        ok(ch.get((c, "slsqp"))) and ok(ba.get((c, "slsqp")))
        and ba[(c, "slsqp")]["F"] - ch[(c, "slsqp")]["F"] > MISS
        for c in cases
    )  # fmt: skip
    cert = {
        tree: sum(kink_cert(t[(c, "slsqp")].get("returned")) for c in cases
                  if ok(t.get((c, "slsqp"))))
        for tree, t in (("change", ch), ("base", ba))
    }  # fmt: skip
    print(f"  SLSQP: cost (reading A) {cost_by_solver['slsqp']}; some return improves "
          f"by > 1e-9: {slsqp_improves}; kink-certified returns base {cert['base']} "
          f"-> change {cert['change']}")  # fmt: skip
    demote_slsqp = (not cost_by_solver["slsqp"]) or (
        not slsqp_improves and cert["change"] <= cert["base"]
    )
    print(f"  SLSQP demoted (reading A): {demote_slsqp}")
    others = [st for st in STRATA if st != "scaled"]
    scaled_fails = not p1_by_stratum["scaled"] or not cost_by_stratum["scaled"]
    others_pass = all(p1_by_stratum[st] and cost_by_stratum[st] for st in others)
    print(f"  scaled stratum: fails P1/cost {scaled_fails}; others pass {others_pass}; "
          f"demoted {scaled_fails and others_pass}")  # fmt: skip

    # ---------------------------------------------------------------- Recorded
    print("\nRecorded: kink-certified returned / lowest held points (sign-aligned)")
    for tree, t in (("base", ba), ("change", ch)):
        for s in SOLVERS:
            parts = []
            for st in STRATA:
                rs = [
                    t[(c, s)] for c in cases if stratum[c] == st and ok(t.get((c, s)))
                ]
                ret = sum(kink_cert(r.get("returned")) for r in rs)
                ret_a = sum(kink_cert(r.get("returned"), True) for r in rs)
                low = sum(kink_cert(r.get("low")) for r in rs)
                low_a = sum(kink_cert(r.get("low"), True) for r in rs)
                parts.append(f"{st[:9]} {ret}({ret_a})/{low}({low_a}) of {len(rs)}")
            print(f"  {tree:6s} {s:12s} " + "; ".join(parts))
    print("\nRecorded: kink-aware polish convergence, truncated vs untruncated")
    for s in SOLVERS:
        for group in ("untruncated", "truncated"):
            ev = [
                e for c in cases
                if (stratum[c] in TRUNC) == (group == "truncated") and (c, s) in ch
                for e in ch[(c, s)].get("polish", []) if e.get("kink")
            ]  # fmt: skip
            conv = sum(1 for e in ev if e.get("converged"))
            reasons = Counter(
                e.get("reason") or e.get("error") for e in ev if not e.get("converged")
            )
            print(f"  {s:12s} {group:11s} {conv}/{len(ev)} converged; "
                  f"others: {dict(reasons.most_common(4))}")  # fmt: skip
    print("\nRecorded: trust-constr returns more than 1e-4 above the best, by cause")
    for tree, t in (("base", ba), ("change", ch)):
        causes: Counter[str] = Counter()
        for c in cases:
            r = t.get((c, "trust-constr"))
            if not ok(r) or gap(r) <= 1e-4:
                continue
            if r.get("verdict") == "verified":
                causes["verified smooth point"] += 1
            elif "kink rows" in r.get("message", ""):
                causes["polished onto the kink (other basin)"] += 1
            else:
                causes["unpolished (polish declined or did not converge)"] += 1
        print(f"  {tree:6s} {dict(causes) or 'none'}")
    print("\nRecorded: verified returns above a held lower point (> 1e-6)")
    for tree, t in (("base", ba), ("change", ch)):
        n = Counter(
            s for (c, s), r in t.items() if ok(r) and r.get("verdict") == "verified"
            and r.get("low_F") is not None and r["F"] - r["low_F"] > 1e-6
        )  # fmt: skip
        print(f"  {tree:6s} {dict(n)}")
    flips = Counter(
        (k[1], which) for k, r in ch.items() for which in ("returned", "low")
        if (r.get(which) or {}).get("sign_flips")
    )  # fmt: skip
    print("\nSign artefact (diagnostic): judged points with h rounding to opposite "
          f"signs: {dict(flips) or 'none'}")  # fmt: skip
    print(
        "\nSummary: "
        + ", ".join(f"{g} {'pass' if v else 'FAIL'}" for g, v in
                    (("P1", p1), ("P2", p2), ("P3", p3), ("P4", p4),
                     ("cost A", cost_a), ("cost B", cost_b)))
    )  # fmt: skip


if __name__ == "__main__":
    main()
