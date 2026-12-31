"""Diff two ``fit_log.py`` runs (before / after #327): bit for bit.

Copy of ``research/attempt-298/diff.py``; each run is a directory of
per-worker ``fits.*.jsonl`` files, and the summary counts interaction fits.

Usage::

    python diff.py BEFORE_DIR AFTER_DIR [--noise BEFORE_RERUN_DIR ...]

Per test, the fit records are compared in call order and must be identical
(θ, log-likelihood, search records as bytes; verdict, solver, counts,
message; not the seed an unseeded fit draws), and so must the ordered list
of library-gate calls (θ bytes and verdict). ``--noise`` takes further runs
of the *before* tree: a test whose records differ between the before run and
any rerun that logged it is nondeterministic, and its differences are listed
as noise.

Exit status 1 when a deterministic test differs.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from typing import Any

Log = dict[str, dict[str, list[dict[str, Any]]]]


def load(path: str) -> Log:
    out: Log = defaultdict(lambda: {"fit": [], "gate": []})
    for name in sorted(glob.glob(f"{path}/fits.*.jsonl")):
        with open(name) as f:
            for line in f:
                rec = json.loads(line)
                kind = rec.pop("kind")
                # Unseeded fits draw a fresh seed per run; the seed's effect
                # on θ is what the comparison and the noise reruns judge.
                rec.pop("seed", None)
                out[rec.pop("test")][kind].append(rec)
    return out


def first_difference(a: dict[str, Any], b: dict[str, Any]) -> str | None:
    for kind in ("fit", "gate"):
        if len(a[kind]) != len(b[kind]):
            return f"{kind} count {len(a[kind])} != {len(b[kind])}"
        for i, (x, y) in enumerate(zip(a[kind], b[kind], strict=True)):
            if x != y:
                keys = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
                return f"{kind} #{i} differs in {keys}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--noise", action="append", default=[])
    args = parser.parse_args()
    before, after = load(args.before), load(args.after)
    reruns = [load(p) for p in args.noise]
    noisy = {
        t
        for t in before
        for r in reruns
        if t in r and first_difference(before[t], r[t]) is not None
    }
    common = sorted(set(before) & set(after))
    fits = sum(len(before[t]["fit"]) for t in common)
    gates = sum(len(before[t]["gate"]) for t in common)
    moves, noise = [], []
    for t in common:
        why = first_difference(before[t], after[t])
        if why is not None:
            (noise if t in noisy else moves).append((t, why))
    only_before = sorted(set(before) - set(after))
    only_after = sorted(set(after) - set(before))
    inter = sum(
        sum(1 for r in before[t]["fit"] if r.get("interaction")) for t in common
    )
    print(f"tests compared: {len(common)} ({fits} fits, {gates} gate calls)")
    print(f"interaction fits compared: {inter}")
    print(f"nondeterministic tests (from {len(reruns)} reruns): {len(noisy)}")
    print(f"moves: {len(moves)}; noise moves: {len(noise)}")
    for t, why in moves:
        print(f"  MOVE  {t}: {why}")
    for t, why in noise:
        print(f"  noise {t}: {why}")
    print(f"only before: {len(only_before)}; only after: {len(only_after)}")
    for t in only_before:
        print(f"  before only: {t}")
    for t in only_after:
        print(f"  after only: {t}")
    return 1 if moves else 0


if __name__ == "__main__":
    sys.exit(main())
