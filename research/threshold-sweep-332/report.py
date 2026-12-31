"""Summarise a ``gate_diff.py`` run: verdict moves and record differences (#332).

Usage::

    python report.py LOG_DIR

Exit status 1 when a verdict moved, or when a record differs in anything but the
``ranks`` that the smooth gate now also records per threshold under LICQ.
"""

from __future__ import annotations

import glob
import json
import re
import sys
from collections import Counter

EXPECTED = re.compile(r"^/per_threshold/[^/]+/ranks: only new$")


def main() -> int:
    calls: Counter[tuple[str, str, str]] = Counter()
    fields: Counter[str] = Counter()
    moves, others = [], []
    for name in sorted(glob.glob(f"{sys.argv[1]}/gate.*.jsonl")):
        with open(name) as f:
            for line in f:
                r = json.loads(line)
                calls[(r["gate"], str(r["qualification"]), str(r["new"]))] += 1
                if r["base"] != r["new"]:
                    moves.append(r)
                fields.update(r["differences"])
                licq = r["gate"] == "verify" and r["qualification"] == "LICQ"
                rest = [d for d in r["differences"] if not (licq and EXPECTED.match(d))]
                if rest:
                    others.append((r["test"], r["gate"], rest))
    print(f"gate calls compared: {sum(calls.values())}")
    for (gate, qualification, verdict), n in sorted(calls.items()):
        print(f"  {gate:12} {qualification:5} {verdict}: {n}")
    print(f"verdict moves: {len(moves)}")
    for r in moves:
        print(f"  {r['test']}: {r['gate']} {r['base']!r} -> {r['new']!r}")
    print("differing fields:", dict(sorted(fields.items())) or "none")
    print(f"records with an unexpected difference: {len(others)}")
    for test, gate, rest in others:
        print(f"  {test}: {gate} {rest}")
    return 1 if moves or others else 0


if __name__ == "__main__":
    sys.exit(main())
