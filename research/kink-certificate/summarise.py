"""#271: K2, K3 and power on the holdout, as pre-registered in #268.

    python summarise.py results/holdout_*.jsonl --base BASE_*.jsonl \
        --r results/r_reference.json

``holdout_*`` are this tree's runs (with the checker); ``--base`` are the base
tree's runs of the same script with ``--no-checker`` (library verdicts only).
F is the NLL per unit weight throughout.

- K2 (convex stratum): no kink-certified point lies more than 1e-6 above the
  lowest F that any solver (returned point or held candidate) or mlt 1.8.4
  reaches on its design.
- K3 (holdout): fits are bit-identical across the two trees; no returned point
  leaves ``verified``; every moved library label, over every scored candidate,
  is ``rejected`` -> ``inconclusive`` with the near-kink reason; no returned
  point leaves ``accept`` (the strict, convex and MFCQ verdicts are the
  unchanged code; acceptance can only gain the kink certificate).
- Power (recorded, not a gate): kink certification of the lowest held
  candidate on truncated fits that returned a point more than 1e-6 above it,
  and of returned points per solver and stratum.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any

K2_TOL = 1e-6
NEAR_KINK = "unverified: Laplace exact-row kink; a positive-weight exact row"


def load(paths: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for p in paths:
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                if "case" in r:
                    out[(r["case"], r["solver"])] = r
    return out


def base_accept(j: dict[str, Any]) -> bool:
    return (
        j["strict"] == "accepted"
        or j["convex"] == "certified"
        or j["mfcq"] == "certified"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--r", required=True)
    args = ap.parse_args()
    runs, base = load(args.runs), load(args.base)
    with open(args.r) as f:
        r_ref = {fit["case"]: fit.get("F") for fit in json.load(f)["fits"]}
    print(f"{len(runs)} fits ({len({c for c, _ in runs})} designs), base {len(base)}")
    errors = [k for k, r in runs.items() if r.get("checker_error")]
    print(f"checker errors: {len(errors)} {errors[:5]}")

    # ---------------- returned points per stratum and solver ----------------
    print("\n## Returned points")
    print("| stratum | solver | fits | raised | library verified | kink in class "
          "| kink certified | accepted | accepted via kink only |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|")
    table: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for (_, solver), r in runs.items():
        c = table[(r["stratum"], solver)]
        c["fits"] += 1
        if r.get("raised"):
            c["raised"] += 1
            continue
        c["verified"] += r.get("verdict") == "verified"
        j = r.get("returned") or {}
        if not j:
            continue
        c["in_class"] += j["kink"] != "out of class"
        c["certified"] += j["kink"] == "certified"
        c["accepted"] += j["accepted"]
        c["kink_only"] += j["accepted"] and not base_accept(j)
    for (st, solver), c in sorted(table.items()):
        print(f"| {st} | {solver} | {c['fits']} | {c['raised']} | {c['verified']} | "
              f"{c['in_class']} | {c['certified']} | {c['accepted']} | "
              f"{c['kink_only']} |")  # fmt: skip

    # ---------------- K2 ----------------
    print("\n## K2: soundness on the convex stratum")
    best: dict[str, float] = {}
    for (case, _), r in runs.items():
        if r["stratum"] != "convex" or r.get("raised"):
            continue
        fs = [r["F"]] + [c["F"] for c in r["candidates"] if c["class"] < 2]
        best[case] = min(best.get(case, float("inf")), *fs)
    for case in best:
        if r_ref.get(case) is not None:
            best[case] = min(best[case], r_ref[case])
    k2_points, k2_fail = 0, []
    for (case, solver), r in runs.items():
        if r["stratum"] != "convex" or r.get("raised"):
            continue
        for which, F in (("returned", r.get("F")), ("low", r.get("low_F"))):
            j = r.get(which) or {}
            if j.get("kink") != "certified":
                continue
            k2_points += 1
            gap = F - best[case]
            if gap > K2_TOL:
                k2_fail.append((case, solver, which, gap))
    print(f"kink-certified convex points: {k2_points}; above best by > 1e-6: "
          f"{len(k2_fail)} {k2_fail[:10]}")  # fmt: skip
    r_gaps = [
        min(runs[(c, s)]["F"] for s in ("auglag", "slsqp", "trust-constr")
            if not runs[(c, s)].get("raised")) - r_ref[c]
        for c in best if r_ref.get(c) is not None
    ]  # fmt: skip
    print(f"best mltpy returned F - mlt 1.8.4 F on the {len(r_gaps)} exact cells: "
          f"min {min(r_gaps):.3g}, max {max(r_gaps):.3g}")  # fmt: skip
    print("K2:", "PASS" if not k2_fail else "FAIL")

    # ---------------- K3 ----------------
    print("\n## K3: library labels against the base tree")
    k3_ok = True
    moved: Counter[str] = Counter()
    for key, r in runs.items():
        b = base.get(key)
        if b is None:
            print("missing in base:", key)
            k3_ok = False
            continue
        if (r.get("raised") is None) != (b.get("raised") is None):
            print("raised differs:", key)
            k3_ok = False
            continue
        if r.get("raised") is None and r["sha"] != b["sha"]:
            print("returned point differs:", key)
            k3_ok = False
        cr, cb = r["candidates"], b["candidates"]
        if [c["sha"] for c in cr] != [c["sha"] for c in cb]:
            print("candidate sequence differs:", key)
            k3_ok = False
            continue
        for x, y in zip(cb, cr, strict=True):
            if x["verdict"] == y["verdict"]:
                continue
            label = f"{x['verdict']} -> {y['verdict']}"
            moved[label] += 1
            if not (
                x["verdict"] == "rejected"
                and y["verdict"] == "inconclusive"
                and str(y["reason"]).startswith(NEAR_KINK[:60])
            ):
                print("BAD label move:", key, label, y["reason"])
                k3_ok = False
        if b.get("verdict") == "verified" and r.get("verdict") != "verified":
            print("left verified:", key)
            k3_ok = False
        j = r.get("returned") or {}
        if j and base_accept(j) and not j["accepted"]:
            print("left accept:", key)
            k3_ok = False
    ret_moved = [
        (k, (runs[k].get("returned") or {}).get("min_abs_h"))
        for k in runs
        if runs[k].get("verdict") != base[k].get("verdict")
    ]
    print(f"candidate labels moved: {dict(moved)}")
    print(f"returned labels moved: {len(ret_moved)}; largest min |h| among them: "
          f"{max((h for _, h in ret_moved if h), default=None)}")  # fmt: skip
    print("K3 (holdout):", "PASS" if k3_ok else "FAIL")

    # ---------------- power ----------------
    print("\n## Power (recorded, not a gate)")
    lower: Counter[str] = Counter()
    for (_, solver), r in runs.items():
        if not r["stratum"].startswith("truncated") or r.get("raised"):
            continue
        if r.get("low_F") is None or r["F"] - r["low_F"] <= 1e-6:
            continue
        j = r.get("low") or {}
        lower["fits"] += 1
        lower[f"fits {solver}"] += 1
        lower["low on kink (1e-8)"] += (j.get("on_kink_1e-8") or 0) > 0
        lower["low in class"] += j.get("kink") not in (None, "out of class")
        lower["low certified"] += j.get("kink") == "certified"
        lower[f"low certified {solver}"] += j.get("kink") == "certified"
        lower["low library " + str(r.get("low_library"))] += 1
        k = j.get("kink")
        if k == "not certified":
            reasons = j["kink_reasons"]
            if any("gradient" in x for x in reasons):
                k += ": smooth gradient (oracle Richardson step)"
            else:
                k += ": gates fail at tau = " + reasons[0].split("tau = ")[1]
        lower[f"low verdict {solver}: {k}"] += 1
    for k, v in sorted(lower.items()):
        print(f"  {k}: {v}")
    reasons: Counter[str] = Counter()
    for r in runs.values():
        for which in ("returned", "low"):
            j = r.get(which) or {}
            if j.get("kink") == "not certified":
                for why in j["kink_reasons"]:
                    reasons[f"{which}: {why.split(' at tau')[0]}"] += 1
    print("\nnot-certified reasons:")
    for k, v in reasons.most_common():
        print(f"  {v} x {k}")


if __name__ == "__main__":
    main()
