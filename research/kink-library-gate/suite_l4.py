"""#279, gate L4 on the suite: diff two ``suite_log.py`` logs, base vs change.

    PYTHONPATH=<tree>/src:research/kink-certificate SUITE_LOG=OUT.jsonl \
        pytest tests/ -p suite_log                # on each tree
    python suite_l4.py before.jsonl after.jsonl

Points are keyed by (test, SHA-1 of θ). L4 holds if

- no library verdict leaves ``verified``;
- every other library verdict that moves does so at a Laplace point the base
  tree called an exact-row kink, and the change judged by the kink certificate
  or named unresolved at roundoff;
- no test-checker verdict moves.

A key in one run only is a retry that no longer runs, a new or renamed test, or
a test whose data are drawn afresh. They are counted per test where both trees
run the test.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from typing import Any

OLD = "unverified: Laplace exact-row kink"
NEW = ("kink certificate: ", "unverified: unresolved roundoff at a Laplace")

type Log = dict[str, dict[tuple[str, str], list[dict[str, Any]]]]


def load(path: str) -> Log:
    out: Log = defaultdict(lambda: defaultdict(list))
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            out[r["kind"]][r["test"], r["theta"]].append(r)
    return out


def main() -> int:
    before, after = load(sys.argv[1]), load(sys.argv[2])
    ok = True
    for kind in ("lib", "strict", "accept"):
        b, a = before[kind], after[kind]
        shared = sorted(set(b) & set(a))
        print(f"{kind}: {len(b)} keys before, {len(a)} after, {len(shared)} shared")
        moves: Counter[str] = Counter()
        for key in shared:
            field = "accepted" if kind == "accept" else "verdict"
            vb, va = {r[field] for r in b[key]}, {r[field] for r in a[key]}
            if vb == va:
                continue
            good = False
            if kind == "lib":
                good = "verified" not in vb and all(
                    r["reason"].startswith(OLD) for r in b[key]
                )
                good &= all(r["reason"].startswith(NEW) for r in a[key])
            ok &= good
            moves[f"{sorted(vb)} -> {sorted(va)}{'' if good else '  NOT ALLOWED'}"] += 1
            if not good:
                print("   NOT ALLOWED", key, vb, va)
        for move, count in moves.items():
            print(f"   {count} x {move}")
        tests_b, tests_a = {k[0] for k in b}, {k[0] for k in a}
        only: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for key in set(b) - set(a):
            if key[0] in tests_a:
                only[key[0]][0] += 1
        for key in set(a) - set(b):
            if key[0] in tests_b:
                only[key[0]][1] += 1
        print(f"   tests on both trees with keys in one run only: {len(only)}")
        for test, (n_b, n_a) in sorted(only.items()):
            print(f"     {test}: {n_b} before only, {n_a} after only")
    print("\nL4 (suite):", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
