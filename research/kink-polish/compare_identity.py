"""#274: diff two ``identity.py`` runs (gate P3, non-kink bit-identity).

Usage::

    python compare_identity.py "results/id_shift_change_*.jsonl" \
        "results/id_shift_base_*.jsonl"

Every non-kink fit must agree in its raise, returned θ, log-likelihood bits,
verdict, returned solver and full candidate sequence. Kink fits are listed
with how they moved; they are where the change acts.
"""

from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import Counter
from typing import Any  # heterogeneous JSON records

FIELDS = ("raised", "sha", "ll", "verdict", "solver_used", "candidates")


def load(pattern: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(glob.glob(pattern)):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                if "case" in rec:
                    out[(rec["case"], rec["solver"])] = rec
    return out


def main() -> None:
    change, base = load(sys.argv[1]), load(sys.argv[2])
    keys = sorted(set(change) | set(base))
    missing = [k for k in keys if k not in change or k not in base]
    non_kink = [
        k for k in keys if k in change and k in base and not base[k]["kink_fit"]
    ]
    kink = [k for k in keys if k in change and k in base and base[k]["kink_fit"]]
    broken = [
        k for k in non_kink if any(change[k].get(f) != base[k].get(f) for f in FIELDS)
    ]
    print(f"fits: {len(keys)} ({len(non_kink)} non-kink, {len(kink)} kink)")
    print(f"missing from one run: {len(missing)} {missing[:5]}")
    print(f"non-kink fits that differ: {len(broken)}")
    for k in broken[:20]:
        diffs = [f for f in FIELDS if change[k].get(f) != base[k].get(f)]
        print("  ", k, diffs)
    moved = Counter()
    for k in kink:
        c, b = change[k], base[k]
        if c.get("raised") or b.get("raised"):
            moved[
                f"raise {b.get('raised') is not None}->{c.get('raised') is not None}"
            ] += 1
            continue
        same = c["sha"] == b["sha"]
        d = float.fromhex(c["ll"]) - float.fromhex(b["ll"])
        moved[
            "theta unchanged" if same else ("ll up" if d > 0 else "ll down or equal")
        ] += 1
        if c["verdict"] != b["verdict"]:
            moved[f"verdict {b['verdict']}->{c['verdict']}"] += 1
    print("kink fits:", dict(moved))
    if broken or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
