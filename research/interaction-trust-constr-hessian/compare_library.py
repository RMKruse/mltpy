"""#256: the implemented route against the #255 measurement.

Compares each ``library`` record of ``results/library.jsonl`` (trust-constr on
the implementation, no patch) with the measurement run ``results/grid.jsonl``:
with route ``hess`` on the smooth bases, with route ``bfgs`` on Laplace.

    python compare_library.py results/grid.jsonl results/library.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

KEY = ("oy", "ox", "n", "scaled", "weighted", "dist")


def load(path: str) -> tuple[dict[str, Any], dict[tuple[Any, ...], dict[str, Any]]]:
    env: dict[str, Any] = {}
    recs: dict[tuple[Any, ...], dict[str, Any]] = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if "env" in r:
            env = r["env"]
            continue
        recs[(*(r[k] for k in KEY), r["route"])] = r
    return env, recs


def main() -> None:
    env_grid, grid = load(sys.argv[1])
    env_lib, lib = load(sys.argv[2])
    rows = sorted(k[:-1] for k in lib if k[-1] == "library")
    print(f"measurement: {env_grid.get('commit')}  implementation: {env_lib.get('commit')}"
          f" (src dirty: {env_lib.get('dirty_src')})")
    for group, ref in (("smooth", "hess"), ("laplace", "bfgs")):
        keys = [k for k in rows if (k[-1] == "laplace") == (group == "laplace")]
        tally: Counter[str] = Counter()
        gaps: list[float] = []
        mismatch: list[str] = []
        for k in keys:
            new, old = lib[(*k, "library")], grid[(*k, ref)]
            tally["n"] += 1
            tally["raised"] += new["raised"] is not None
            ev = [e for e in new["events"] if e["event"] == "trust-constr"]
            tally["status 4"] += sum(e.get("status") == 4 for e in ev)
            tally["attempts"] += len(ev)
            tally["attempts with hess"] += sum(bool(e["hess"]) for e in ev)
            tally["verified"] += new.get("verdict") == "verified"
            tally["checker accepted"] += bool(new.get("checker", {}).get("accepted"))
            same = (
                new["raised"] == old["raised"]
                and new.get("theta") == old.get("theta")
                and new.get("loglik") == old.get("loglik")
                and new.get("verdict") == old.get("verdict")
                and new.get("checker") == old.get("checker")
            )
            tally[f"bit-identical to {ref}"] += same
            if not same:
                d = (
                    float(np.max(np.abs(np.subtract(new["theta"], old["theta"]))))
                    if new.get("theta") and old.get("theta")
                    else float("nan")
                )
                mismatch.append(
                    f"  {k}: verdict {old.get('verdict')} -> {new.get('verdict')}, "
                    f"max|dθ| {d:.2e}"
                )
            if new.get("verdict") == "verified":
                best = min(
                    r["F"]
                    for r in (
                        new,
                        *(grid.get((*k, rt)) for rt in ("bfgs", "hess", "auglag")),
                    )
                    if r is not None and r.get("verdict") == "verified"
                )
                gaps.append(new["F"] - best)
        print(f"\n{group} (reference route: {ref})")
        for name, v in tally.items():
            print(f"  {name}: {v}")
        if gaps:
            print(f"  worst verified F above the best verified F of all routes: {max(gaps):.2e}")
        times = [lib[(*k, "library")]["time_s"] for k in keys]
        ref_times = [grid[(*k, ref)]["time_s"] for k in keys]
        print(f"  median time library / {ref}: {np.median(times):.3f} / "
              f"{np.median(ref_times):.3f} s")
        if mismatch:
            print("  not bit-identical:")
            print("\n".join(mismatch))


if __name__ == "__main__":
    main()
