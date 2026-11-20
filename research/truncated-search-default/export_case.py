"""Write an exact-response corpus case as CSV (y, tl, tu, off) for R (#224).

Usage: ``PYTHONPATH=src python research/truncated-search-default/export_case.py \
    features_27_s1 <out.csv>``
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solver-mandatory-corpus"))
import run as A  # noqa: E402

name, out = sys.argv[1], sys.argv[2]
case = A.build(next(r for r in A.manifest()["cases"] if r["name"] == name))
y = case["y"]
if case.get("X") is not None or not np.isfinite(y.exact).all():
    raise SystemExit("export covers covariate-free cases with exact responses")
off = np.zeros(y.n) if case.get("offset") is None else case["offset"]
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["y", "tl", "tu", "off"])
    for i in range(y.n):
        w.writerow([repr(float(v)) for v in (y.exact[i], y.trunc_lower[i], y.trunc_upper[i], off[i])])
