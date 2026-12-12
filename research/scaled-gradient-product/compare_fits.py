"""Pair two record_fits.py recordings and compare θ, NLL and verdict (#221).

Usage: python compare_fits.py before.jsonl after.jsonl
"""

from __future__ import annotations

import collections
import json
import sys

import numpy as np


def _load(path: str) -> dict[tuple[str, int], dict[str, object]]:
    with open(path) as fh:
        return {(r["node"], r["index"]): r for r in map(json.loads, fh)}


before, after = _load(sys.argv[1]), _load(sys.argv[2])
print(f"recorded scaled fits: before {len(before)}, after {len(after)}")
missing = sorted(set(before) ^ set(after))
print(f"unpaired: {len(missing)}")
for key in missing[:20]:
    print("  ", key)
counts: collections.Counter[str] = collections.Counter()
worst = {"theta": 0.0, "nll": 0.0}
for key in sorted(set(before) & set(after)):
    b, a = before[key], after[key]
    counts[str(b["kind"])] += 1
    tb, ta = np.asarray(b["theta"]), np.asarray(a["theta"])
    if b["verdict"] != a["verdict"] or b["converged"] != a["converged"]:
        print(
            f"MOVED {key}: {b['verdict']}/{b['converged']} -> "
            f"{a['verdict']}/{a['converged']}"
        )
    if not np.allclose(ta, tb, rtol=1e-6, atol=1e-10):
        print(f"THETA {key}: max |Δ| {np.max(np.abs(ta - tb)):.3e}")
    if not np.isclose(a["nll"], b["nll"], rtol=1e-6, atol=1e-10):
        print(f"NLL {key}: {b['nll']!r} -> {a['nll']!r}")
    worst["theta"] = max(
        worst["theta"],
        float(np.max(np.abs(ta - tb) / np.maximum(np.abs(tb), 1e-12), initial=0.0)),
    )
    worst["nll"] = max(
        worst["nll"], abs(a["nll"] - b["nll"]) / max(abs(b["nll"]), 1e-12)
    )
print(f"paired by kind: {dict(counts)}")
print(f"max relative change: theta {worst['theta']:.2e}, nll {worst['nll']:.2e}")
verdicts = collections.Counter(str(r["verdict"]) for r in after.values())
print(f"after verdicts: {dict(verdicts)}")
