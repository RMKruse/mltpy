"""Compare two ``corpus_parity.py`` runs (before / after #297) bit for bit.

Usage::

    python corpus_diff.py BEFORE_GLOB AFTER_GLOB

Keys each fit on (case, configured solver); every field of the record (θ,
log-likelihood and search records as bytes, verdict, solver, seed, counts,
message or the raised error, and the ordered library-gate calls) must be
identical. Exit status 1 on any difference.
"""

from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from typing import Any


def load(pattern: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                out[(rec["case"], rec["solver_cfg"])] = rec
    return out


def main() -> int:
    before, after = load(sys.argv[1]), load(sys.argv[2])
    keys = sorted(set(before) | set(after))
    missing = [k for k in keys if k not in before or k not in after]
    moves = []
    for k in keys:
        if k in before and k in after and before[k] != after[k]:
            a, b = before[k], after[k]
            fields = sorted(f for f in set(a) | set(b) if a.get(f) != b.get(f))
            moves.append((k, fields))
    raised = sum("raised" in before[k] for k in before)
    verdicts = Counter(str(r.get("verdict")) for r in before.values())
    gates = sum(len(r["gates"]) for r in before.values())
    fallbacks = sum(r.get("fallback_search") is not None for r in before.values())
    print(f"fits: {len(before)} before, {len(after)} after; missing: {len(missing)}")
    print(f"raised: {raised}; verdicts: {dict(verdicts)}; gate calls: {gates}")
    print(f"fits with an ADR 0016 fallback search: {fallbacks}")
    print(f"moves: {len(moves)}")
    for k, fields in moves:
        print(f"  MOVE {k}: {fields}")
    for k in missing:
        print(f"  missing {k}")
    return 1 if moves or missing else 0


if __name__ == "__main__":
    sys.exit(main())
