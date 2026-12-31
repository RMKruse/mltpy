"""Compare two ``kernels.py`` outputs (before / after #327) bit for bit.

Usage::

    python compare_kernels.py BEFORE.json AFTER.json

Prints, per method, how many evaluations are bit-identical (same bytes, or
the same error type and message) and lists the others. Score rows under the
Laplace smooth part are expected to move: before #327 they used ``_neg_score``
where the gradient used ``_exact_neg_score``.
"""

from __future__ import annotations

import json
import sys
from collections import Counter


def main() -> int:
    with open(sys.argv[1]) as f:
        before = json.load(f)
    with open(sys.argv[2]) as f:
        after = json.load(f)
    assert not before["new"] and after["new"]
    same: Counter[str] = Counter()
    moved: list[tuple[str, str]] = []
    for key, outputs in before["results"].items():
        for method, value in outputs.items():
            if after["results"][key][method] == value:
                same[method] += 1
            else:
                moved.append((key, method))
    total = len(before["results"])
    for method in sorted(same | Counter(m for _, m in moved)):
        print(f"{method}: {same[method]} / {total} identical")
    unexpected = [
        (k, m) for k, m in moved if not (m == "score_rows" and "laplace_smooth" in k)
    ]
    print(f"moved: {len(moved)} (unexpected: {len(unexpected)})")
    for key, method in unexpected:
        print(f"  {method} {key}")
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
