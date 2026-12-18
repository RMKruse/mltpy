"""Compare every interaction fit's θ bytes and verdict between two runs (#327).

Usage::

    python interaction_fits.py BEFORE_DIR AFTER_DIR [--noise RERUN_DIR ...]

Per test, the ordered list of interaction fits (θ hex, verdict) must match.
Tests whose interaction fits differ between the before run and a rerun of
the same tree are listed as noise.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict


def load(path: str) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for name in sorted(glob.glob(f"{path}/fits.*.jsonl")):
        with open(name) as f:
            for line in f:
                rec = json.loads(line)
                if rec["kind"] == "fit" and rec.get("interaction"):
                    out[rec["test"]].append((rec["theta"], rec["verdict"]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--noise", action="append", default=[])
    args = parser.parse_args()
    before, after = load(args.before), load(args.after)
    reruns = [load(p) for p in args.noise]
    noisy = {t for t in before for r in reruns if t in r and r[t] != before[t]}
    common = sorted(set(before) & set(after))
    fits = sum(len(before[t]) for t in common)
    print(f"tests with interaction fits: {len(common)} ({fits} fits)")
    moved = [t for t in common if before[t] != after[t]]
    print(f"moved: {len(moved)}; of them noisy: {len(set(moved) & noisy)}")
    for t in moved:
        same_verdicts = [v for _, v in before[t]] == [v for _, v in after[t]]
        tag = "noise" if t in noisy else "MOVE "
        print(f"  {tag} {t} (verdicts identical: {same_verdicts})")
    print(f"only before: {sorted(set(before) - set(after))}")
    print(f"only after: {sorted(set(after) - set(before))}")
    return 1 if set(moved) - noisy else 0


if __name__ == "__main__":
    sys.exit(main())
