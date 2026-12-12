"""Compare two corpus.py outputs: unscaled bitwise, scaled at rtol 1e-6."""

from __future__ import annotations

import sys

import numpy as np

before, after = np.load(sys.argv[1]), np.load(sys.argv[2])
assert sorted(before.files) == sorted(after.files)
unscaled = [k for k in before.files if "-q0-" in k]
scaled = [k for k in before.files if "-q0-" not in k]
moved = [k for k in unscaled if not np.array_equal(before[k], after[k])]
print(f"unscaled arrays: {len(unscaled)}, not bitwise equal: {len(moved)}")
for k in moved:
    print("  ", k)
values = [k for k in scaled if k.endswith("-value")]
print(
    f"scaled values: {len(values)}, not bitwise equal: "
    f"{sum(not np.array_equal(before[k], after[k]) for k in values)}"
)
worst = 0.0
worst_key = ""
for k in scaled:
    if not k.endswith("-grad"):
        continue
    b, a = before[k], after[k]
    rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-10, err_msg=k)
    if rel > worst:
        worst, worst_key = rel, k
print(
    f"scaled gradients: {sum(k.endswith('-grad') for k in scaled)}, "
    f"max relative change {worst:.2e} ({worst_key})"
)
