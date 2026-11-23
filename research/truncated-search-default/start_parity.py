"""The port's pre-lift data-driven start against R's ``.mlt_start`` (#234).

Usage (from the repo root):

    PYTHONPATH=src python research/truncated-search-default/start_parity.py \
        results/234/parity_designs.csv results/234/parity_r_starts.json

Compares ``mlt_start.solve_start`` (BVLS in increments) with R's quadprog
solution at the CLAUDE.md R tolerance (rtol 1e-6, atol 1e-10).
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlt_start import solve_start  # noqa: E402

from mltpy.basis import BernsteinBasis  # noqa: E402

LINK = {
    "d1_normal_X_w_off_ties": ("normal", True),
    "d2_logistic_plain": ("logistic", False),
    "d3_exponential_X": ("exponential", True),
    "d4_minev_heavyties_w": ("min_extreme_value", True),
}
rows = defaultdict(list)
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        rows[r["design"]].append(r)
ref = json.loads(Path(sys.argv[2]).read_text())
worst = 0.0
for name, (link, has_x) in LINK.items():
    d = rows[name]
    col = lambda k: np.array([float(r[k]) for r in d])  # noqa: E731
    y, w, off = col("y"), col("w"), col("off")
    a, b = ref[name]["support"]
    B = BernsteinBasis(order=6, support=(a, b)).evaluate(y)
    M = np.hstack([B, np.c_[col("x1"), col("x2")]]) if has_x else B
    theta = solve_start(M, B.shape[1], y, w, off, link)
    r = np.asarray(ref[name]["start"], dtype=float)
    rel = float(np.max(np.abs(theta - r) / np.maximum(np.abs(r), 1e-10)))
    worst = max(worst, rel)
    ok = np.allclose(theta, r, rtol=1e-6, atol=1e-10)
    print(f"{name}: max rel diff {rel:.2e}, allclose {ok}")
print(f"worst {worst:.2e} (R {ref['r_version']}, mlt {ref['mlt_version']})")
