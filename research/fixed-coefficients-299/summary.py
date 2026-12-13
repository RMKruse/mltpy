"""Count the pin_parity.py lines of one run; exit 1 on any disagreement.

``python summary.py <dir>`` reads every ``<dir>/*.jsonl``.
"""

from __future__ import annotations

import collections
import glob
import json
import os
import sys


def main(directory: str) -> int:
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    tests: dict[str, set[str]] = collections.defaultdict(set)
    bad = []
    for path in sorted(glob.glob(os.path.join(directory, "*.jsonl"))):
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                pinned = "pinned" if rec["n_pins"] else "unpinned"
                counts[(rec["kind"], pinned)] += 1
                tests[rec["kind"]].add(rec["test"])
                if not rec["ok"]:
                    bad.append(rec)
    for (kind, pinned), n in sorted(counts.items()):
        print(f"{kind:8s} {pinned:9s} {n:7d}")
    for kind, names in sorted(tests.items()):
        print(f"{kind:8s} tests     {len(names):7d}")
    print(f"disagreements {len(bad)}")
    for rec in bad[:20]:
        print(json.dumps(rec))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
