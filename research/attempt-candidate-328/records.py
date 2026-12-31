"""Fit records of two runs compared as sets, whatever test logged them (#328).

Usage::

    python records.py BEFORE_DIR AFTER_DIR --noise BEFORE_RERUN_DIR

Under xdist the fits of a class- or module-scoped fixture are logged by
whichever test sets the fixture up, so ``diff.py`` reports fit-count moves
between sibling tests. Here a record (every field ``fit_log.py`` writes, θ and
the multipliers as bytes) counts as moved only if both base runs logged it and
no test of the after run did. Each moved record is printed with the tests that
logged it and, if its test ran, the fields in which the closest after record
differs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

from diff import load


def index(path: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for test, kinds in load(path).items():
        for rec in kinds["fit"]:
            out[json.dumps(rec, sort_keys=True)].add(test)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--noise", required=True)
    args = parser.parse_args()
    before, after = index(args.before), index(args.after)
    noise, after_log = index(args.noise), load(args.after)
    moved = [k for k in before if k in noise and k not in after]
    print(
        f"distinct records: {len(before)} before, {len(after)} after, "
        f"{len(set(before) & set(after))} common"
    )
    print(f"in both base runs but not after: {len(moved)}")
    by_test: dict[str, list[str]] = defaultdict(list)
    for key in moved:
        rec = json.loads(key)
        test = min(before[key])
        best: list[str] | None = None
        for other in after_log.get(test, {"fit": []})["fit"]:
            keys = sorted(k for k in rec if rec[k] != other.get(k))
            if best is None or len(keys) < len(best):
                best = keys
        same = best is not None and not {"theta", "loglik"} & set(best)
        label = f"{rec['solver']} {rec['verdict']}; θ and loglik "
        label += f"{'same' if same else 'MOVED'}; differs in {best}"
        by_test[test].append(label)
    for test, labels in sorted(by_test.items()):
        for label in labels:
            print(f"  {test}: {label}")
    return 1 if moved else 0


if __name__ == "__main__":
    sys.exit(main())
