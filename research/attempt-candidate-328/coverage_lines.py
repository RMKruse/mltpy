"""List uncovered lines new after a change, by source text (#328).

Usage::

    python coverage_lines.py BEFORE_REPORT BEFORE_TREE AFTER_REPORT AFTER_TREE

Each report is pytest-cov's ``term-missing`` output. Line numbers move with
an edit, so each uncovered line is keyed by its module and stripped text;
a line uncovered after the change whose key is not uncovered before (as a
multiset) is printed.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path


def uncovered(report: str, tree: str) -> Counter[tuple[str, str]]:
    out: Counter[tuple[str, str]] = Counter()
    for line in Path(report).read_text().splitlines():
        m = re.match(r"^(src/\S+\.py)\s+\d+\s+\d+\s+\d+%\s*(.*)$", line)
        if not m or not m.group(2):
            continue
        source = (Path(tree) / m.group(1)).read_text().splitlines()
        for part in m.group(2).split(","):
            part = part.strip()
            if "->" in part or not part:
                continue
            lo, _, hi = part.partition("-")
            for n in range(int(lo), int(hi or lo) + 1):
                out[(m.group(1), source[n - 1].strip())] += 1
    return out


def main() -> int:
    before = uncovered(sys.argv[1], sys.argv[2])
    after = uncovered(sys.argv[3], sys.argv[4])
    new = after - before
    print(
        f"uncovered lines before: {sum(before.values())}; after: {sum(after.values())}"
    )
    print(f"new uncovered lines: {sum(new.values())}")
    for (module, text), count in sorted(new.items()):
        print(f"  {module}: {text!r} x{count}")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
