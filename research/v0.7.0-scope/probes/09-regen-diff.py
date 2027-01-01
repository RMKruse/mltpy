"""Numeric difference between two regenerated reference trees.

    python 09-regen-diff.py <tree A> <tree B>
"""

import json
import pathlib
import re
import sys

import numpy as np

A, B = map(pathlib.Path, sys.argv[1:3])
NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def numbers(p: pathlib.Path) -> np.ndarray:
    if p.suffix == ".json":
        d = json.loads(p.read_text())
        text = json.dumps({k: v for k, v in d.items() if not k.endswith("version")}) if isinstance(d, dict) else p.read_text()
    else:
        text = p.read_text()
    return np.array([float(t) for t in NUM.findall(text)])


same = differ = 0
out = []
for a in sorted(A.rglob("*")):
    if a.suffix not in (".txt", ".csv", ".json") or not a.is_file():
        continue
    b = B / a.relative_to(A)
    if not b.exists():
        out.append((np.inf, np.inf, f"{a.relative_to(A)} only in A"))
        continue
    x, y = numbers(a), numbers(b)
    if x.shape == y.shape and np.array_equal(x, y):
        same += 1
        continue
    differ += 1
    if x.shape != y.shape:
        out.append((np.inf, np.inf, f"{a.relative_to(A)} shape {x.shape} {y.shape}"))
    else:
        d = np.abs(x - y)
        out.append((float(np.max(d / np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3))), float(d.max()), str(a.relative_to(A))))
print(f"{same} files numerically identical, {differ} differ")
over = [o for o in out if o[0] > 1e-6]
print(f"{len(over)} differ by more than rtol 1e-6")
for rel, ab, name in sorted(out, reverse=True)[:12]:
    print(f"  rel {rel:.1e} abs {ab:.1e} {name}")
