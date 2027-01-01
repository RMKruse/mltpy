"""Probe 03-gaps: Z at R's own coefficients, and scipy's permutation test.

Run after 03-reference.R and 03-gaps.R:
PYTHONPATH=src .venv/bin/python 03-gaps.py <refdir>
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import permutation_test

from mltpy import BernsteinBasis, CensoredData, CensoringType, hessian, score_matrix

ref_dir = Path(sys.argv[1])
raw = np.genfromtxt(ref_dir / "data.csv", delimiter=",", names=True)
sup = tuple(float(v) for v in (ref_dir / "support.txt").read_text().split())
ref: dict[tuple[str, str], list[float]] = {}
with open(ref_dir / "reference.csv") as fh:
    for row in csv.DictReader(fh):
        ref.setdefault((row["model"], row["what"]), []).append(float(row["value"]))
y, X, ev = raw["y"], np.column_stack([raw["trt"], raw["x"]]), raw["ev"] == 1
rc = CensoredData(np.where(ev, y, np.nan), y, np.where(ev, y, np.inf))
none, right = CensoringType.NONE, CensoringType.RIGHT
for name, base, yy, cens, sg in [
    ("colr", "logistic", y, none, 1),
    ("boxcox", "normal", y, none, -1),
    ("lehmann", "max_extreme_value", y, none, -1),
    ("coxph_rc", "min_extreme_value", rc, right, 1),
]:
    th = np.array(ref[name, "null.theta:trtB"])
    th[7:] *= sg
    bb = BernsteinBasis(6, sup)
    S = score_matrix(th, bb, yy, X, cens, base_distribution=base)[:, 7].sum()
    H = hessian(th, bb, yy, X, cens, base_distribution=base)
    z, r = -sg * S * np.sqrt(np.linalg.inv(H)[7, 7]), ref[name, "score.Z:trtB"][0]
    print(f"{name:<10} Z at R's theta {z:.12f}  R {r:.12f}  rel {abs(z / r - 1):.1e}")

ex = np.genfromtxt(ref_dir / "exact.csv", delimiter=",", names=True)
r, g = ex["r"], ex["g"]
mu = r.mean() * g.sum()
res = permutation_test(
    (r[g == 1], r[g == 0]),
    lambda u, v, axis: np.abs(u.sum(axis=axis) - mu),
    permutation_type="independent",
    alternative="greater",
    vectorized=True,
    n_resamples=np.inf,
)
print(f"scipy exact p {res.pvalue:.12f}  coin {ex['p'][0]:.12f}")
