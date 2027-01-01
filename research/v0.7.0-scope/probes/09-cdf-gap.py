"""How much does R's early stop move the fitted distribution?

    python 09-cdf-gap.py <data dir> <out.csv> <evaluate.json> ...

For each design: max and mean over the observations of |F_R(y_i|x_i) - F_mltpy(y_i|x_i)|,
mlt 1.9-0's default fit and its active-set fit against mltpy's default fit.
"""

import collections
import csv
import json
import pathlib
import sys

import numpy as np
from scipy import stats

from mltpy import InteractionBasis
from mltpy.basis import BernsteinBasis, OneHotBasis

F = {"normal": stats.norm.cdf, "logistic": stats.logistic.cdf, "laplace": stats.laplace.cdf,
     "cauchy": stats.cauchy.cdf, "min_extreme_value": lambda h: -np.expm1(-np.exp(h))}


def trafo(s, theta):
    y = np.array(s["y"], float)
    b = BernsteinBasis(order=s["order_y"], support=tuple(s["y_support"]))
    if s["xbasis"]:
        xb = OneHotBasis(s["K"]) if s["xbasis"] == "onehot" else BernsteinBasis(order=s["order_x"], support=tuple(s["x_support"]))
        M = InteractionBasis(b, xb).evaluate(y, np.array(s["x"], float))
    else:
        M = b.evaluate(y)
    k = M.shape[1]
    h, rest = M @ theta[:k], theta[k:]
    q_s = np.shape(s["Z"])[1] if s.get("Z") else 0
    beta, gamma = rest[: rest.size - q_s], rest[rest.size - q_s:]
    if q_s:
        h = h * np.exp(0.5 * np.array(s["Z"]) @ gamma)
    return h + (np.array(s["X"]) @ beta if s.get("X") else 0.0)


recs = [r for p in sys.argv[3:] for r in json.load(open(p))["records"]]
by = collections.defaultdict(dict)
for r in recs:
    by[r["file"]][r["who"]] = r
rows = []
for f, d in sorted(by.items()):
    s = json.loads((pathlib.Path(sys.argv[1]) / f).read_text())
    cdf = {w: F[s["dist"]](trafo(s, np.array(d[w]["theta"]))) for w in ("mltpy_auglag", "mlt1.9.0_default", "mlt1.9.0_activeset_nlminb")}
    rec = {"design": f[:-5], "group": s["group"], "mltpy_verified": d["mltpy_auglag"]["reported"]}
    for w in ("mlt1.9.0_default", "mlt1.9.0_activeset_nlminb"):
        g = np.abs(cdf[w] - cdf["mltpy_auglag"])
        rec |= {f"{w}_reports": d[w]["reported"], f"{w}_max": g.max(), f"{w}_mean": g.mean()}
    rows.append(rec)
with open(sys.argv[2], "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
for g in ("bs x bs", "onehot x bs", "scaled interaction", "shift", "scaled shift"):
    r = [x for x in rows if x["group"] == g and x["mltpy_verified"]]
    for w in ("mlt1.9.0_default", "mlt1.9.0_activeset_nlminb"):
        v = np.array([x[f"{w}_max"] for x in r if x[f"{w}_reports"]])
        if v.size:
            print(f"{g:20s} {w:28s} fits {v.size:3d}  max|dF|: median {np.median(v):.1e}  90% {np.quantile(v, .9):.1e}  max {v.max():.1e}  above 0.01: {(v > .01).sum()}")
