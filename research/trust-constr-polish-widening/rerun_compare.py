"""#263: the implementation's rerun against the measured rule (c) records.

    python rerun_compare.py measured.jsonl rerun.jsonl

Records pair in file order (the runners are deterministic in their design
order). Every field but wall-clock ``time_s`` must be equal, which covers θ
(corpus and grid), F, the library verdict, the per-attempt events and the
whole checker record. ``traceback_tail`` (the contract probes) is compared
from its innermost ``src/mltpy/`` frame on, since each tree was a different
checkout. The first line (environment) is skipped. Exits non-zero on any
difference.
"""

from __future__ import annotations

import json
import sys

IGNORED = {"time_s"}


def load(path: str) -> list[dict[str, object]]:
    with open(path) as fh:
        rows = [json.loads(line) for line in fh]
    for r in rows:
        tail = r.get("traceback_tail")
        if isinstance(tail, str):
            # The tail is cut by length, so compare from the innermost frame.
            r["traceback_tail"] = tail.rsplit("src/mltpy/", 1)[-1]
    return [r for r in rows if "env" not in r]


def main() -> None:
    measured, rerun = load(sys.argv[1]), load(sys.argv[2])
    diffs: list[str] = []
    if len(measured) != len(rerun):
        diffs.append(f"record count {len(measured)} != {len(rerun)}")
    for i, (a, b) in enumerate(zip(measured, rerun, strict=False)):
        for key in sorted((set(a) | set(b)) - IGNORED):
            if a.get(key) != b.get(key):
                diffs.append(f"record {i}: field {key!r} differs")
    fields = sorted({k for r in measured for k in r} - IGNORED)
    print(f"{len(measured)} measured / {len(rerun)} rerun records")
    print(f"compared fields: {', '.join(fields)}")
    print(f"differences: {len(diffs)}")
    for d in diffs[:50]:
        print("  " + d)
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
