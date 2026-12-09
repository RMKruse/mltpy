"""#275: #274's fresh holdout rejudged under the kink certificate's roundoff rule.

    python rejudge.py "../kink-polish/results/fresh_change_*" "results/fresh_rejudge_*"

The first glob is #274's fresh change run, judged with ADR 0017's checker as
it was; the second is the same tree's fits rejudged by ``holdout.py`` with
this checker (the library is unchanged, so every fit must replay bit for
bit). Records are keyed by (case, solver). The script checks that each fit
replays (raise, θ hash, F, library verdict and the lowest held point), then
lists every checker verdict that moves at the returned point and at the
lowest held point, and whether #274's ``sign_aligned`` diagnostic predicted
it. Last, the kink-certified counts per solver and stratum, before → after.
"""

from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import Counter
from typing import Any

VERDICTS = ("accepted", "strict", "convex", "mfcq", "kink")
REPLAY = ("raised", "sha", "F", "verdict", "low_sha", "low_F", "low_library")


def load(pattern: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(glob.glob(pattern)):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if "case" in r:
                    out[(r["case"], r["solver"])] = r
    return out


def main() -> None:
    before, after = load(sys.argv[1]), load(sys.argv[2])
    if before.keys() != after.keys():
        raise SystemExit(f"fit sets differ: {len(before)} vs {len(after)}")
    replay = [k for k in before if any(before[k][f] != after[k][f] for f in REPLAY)]
    print(f"fits: {len(before)}; fits that do not replay: {len(replay)}")
    for k in replay:
        print("  does not replay:", k)

    moves: Counter[tuple[str, str, str, str, str]] = Counter()
    lines = []
    for k in sorted(before):
        for point in ("returned", "low"):
            b, a = before[k].get(point) or {}, after[k].get(point) or {}
            for v in VERDICTS:
                if b.get(v) != a.get(v):
                    move = (point, k[1], v, str(b.get(v)), str(a.get(v)))
                    moves[move] += 1
                    lines.append(
                        f"  {point:8} {k[1]:12} {k[0]:45} {v}: {b.get(v)} -> "
                        f"{a.get(v)} (#274 sign_aligned: {b.get('sign_aligned')}, "
                        f"sign_flips: {b.get('sign_flips')})"
                    )
    print(f"checker verdict moves: {sum(moves.values())}")
    for key, n in sorted(moves.items()):
        print(f"  {n:3}  {key}")
    print("\n".join(lines))

    print("\nkink-certified, before -> after, by solver x stratum")
    for point in ("returned", "low"):
        cb: Counter[tuple[str, str]] = Counter()
        ca: Counter[tuple[str, str]] = Counter()
        tot: Counter[tuple[str, str]] = Counter()
        for k in before:
            key = (before[k]["solver"], before[k]["stratum"])
            tot[key] += 1
            cb[key] += (before[k].get(point) or {}).get("kink") == "certified"
            ca[key] += (after[k].get(point) or {}).get("kink") == "certified"
        print(f" {point}")
        for solver in sorted({s for s, _ in tot}):
            row = [
                f"{st} {cb[(solver, st)]}->{ca[(solver, st)]}/{tot[(solver, st)]}"
                for s, st in sorted(tot)
                if s == solver
            ]
            b = sum(cb[(solver, st)] for s, st in tot if s == solver)
            a = sum(ca[(solver, st)] for s, st in tot if s == solver)
            print(f"  {solver:12} {b} -> {a}: " + "; ".join(row))


if __name__ == "__main__":
    main()
