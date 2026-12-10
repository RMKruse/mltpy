"""Compare two ``intervals.py`` outputs side by side, and against continuation.

    python compare.py BASE.jsonl NEW.jsonl [CONTINUATION.jsonl]
"""

from __future__ import annotations

import collections
import json
import math
import sys
from typing import Any


def load(path: str) -> list[dict[str, Any]]:
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def ci(rec: dict[str, Any]) -> list[float] | None:
    return [float.fromhex(v) for v in rec["ci"]] if "ci" in rec else None


def main() -> None:
    base, new = load(sys.argv[1]), load(sys.argv[2])
    ref = {}
    if len(sys.argv) > 3:
        for r in load(sys.argv[3]):
            ref[r["case"], r["j"]] = r["cont"].get("ci")
    tally: collections.Counter[str] = collections.Counter()
    for b, n in zip(base, new, strict=True):
        key = (b["case"], b["j"])
        assert key == (n["case"], n["j"])
        group = "trunc" if b["case"].startswith("trunc") else "core"
        x, y = ci(b), ci(n)
        if x is None or y is None:
            kind = [
                "interval" if v is not None else r["raised"].split(":")[0]
                for r, v in ((b, x), (n, y))
            ]
            tally[f"{group}: call {kind[0]} -> {kind[1]}"] += 1
            if x is None and y is None:
                continue
        x, y = x or [math.nan] * 2, y or [math.nan] * 2
        for k in (0, 1):
            if x[k] == y[k] or (math.isnan(x[k]) and math.isnan(y[k])):
                tally[f"{group}: side identical"] += 1
                continue
            change = "finite" if not math.isnan(y[k]) else "nan"
            was = "finite" if not math.isnan(x[k]) else "nan"
            tally[f"{group}: side {was} -> {change}"] += 1
            c = ref.get(key)
            print(
                f"{key[0]} j={key[1]} {'lower' if k == 0 else 'upper'}: "
                f"{x[k]:.5g} -> {y[k]:.5g}"
                + (f" (continuation {c[k]:.5g})" if c else "")
            )
        for w in n["warned"]:
            if w.startswith("Profile-CI"):
                kind = "jump" if "the profile jumps" in w else "other"
                tally[f"{group}: new tree warns, {kind}"] += 1
    for name in sorted(tally):
        print(f"{tally[name]:5d}  {name}")
    for tag, recs in (("base", base), ("new", new)):
        print(f"time {tag}: {sum(r['time_s'] for r in recs):.1f} s")


if __name__ == "__main__":
    main()
