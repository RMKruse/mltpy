"""Fit tram's strata models y | s ~ x with the prototype and mltpy's own solvers.

Run: as 02-prototype-parity.py, on the outdir of 02-r-vignette-strata.R.
"""

import csv
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

from mltpy import (
    BernsteinBasis, CensoredData, CensoringType, InteractionBasis, OneHotBasis,
    OrdinalBasis,
)
from mltpy.likelihood import _get_dist

P = import_module("02-interaction-prototype")
F = import_module("02-prototype-fit")

# _InteractionProblem.build evaluates a(support[0]) for every base; OrdinalBasis has no
# value there. Its first cutpoint row e_0 is what the shift path would use.
_ev = OrdinalBasis.evaluate
OrdinalBasis.evaluate = lambda self, v: _ev(self, np.where(np.asarray(v) == 0, 1.0, v))

print(f"{'case':20s} {'R logLik':>14s} {'rel ll@R':>9s} {'solver':13s} {'ell - R':>10s} "
      f"{'verdict':10s} {'max|dbeta|':>10s} {'s':>5s} {'R s':>5s}")
for path in sorted(Path(sys.argv[1]).glob("*.json")):
    j = json.loads(path.read_text())
    rows = list(csv.reader(path.with_suffix(".csv").open()))
    d = np.array([[{"TRUE": 1.0, "FALSE": 0.0}.get(v) if v in ("TRUE", "FALSE") else float(v)
                   for v in r] for r in rows[1:]])
    y, ev, s, w, X = d[:, 0], d[:, 1] == 1, d[:, 2], d[:, 3], d[:, 4:]
    q = int(s.max()) + 1
    if j["order"] == 0:
        K = int(y.max())
        yb = OrdinalBasis(K)
        data = CensoredData(np.full(len(y), np.nan), np.where(y > 1, y - 1, -np.inf),
                            np.where(y < K, y, np.inf))
        cens = CensoringType.INTERVAL
    else:
        yb = BernsteinBasis(j["order"], tuple(j["support"]))
        data = CensoredData(np.where(ev, y, np.nan), y, np.where(ev, y, np.inf))
        cens = CensoringType.RIGHT
    try:
        ib = InteractionBasis(yb, OneHotBasis(q))
    except Exception as e:  # noqa: BLE001
        print(f"{j['case']:20s} {type(e).__name__}: {e}")
        continue
    sc = np.ptp(X, axis=0) if X.shape[1] else np.zeros(0)  # columns scaled to unit range
    Z = (-X if j["negative"] else X) / sc if X.shape[1] else None
    wt = None if np.all(w == 1) else w
    des = P.RowDesign.build(ib, data, s, X_shift=Z, weights=wt, censoring=cens)
    dist = _get_dist(j["dist"])
    p = ib.n_y_params
    th = P.r_to_layout(np.array(j["theta"]), p, q)
    th[p * q :] *= sc
    at = des.log_likelihood(th, dist)
    for solver in ("auglag", "slsqp", "trust-constr"):
        r, t = F.fit(des, j["dist"], len(y), solver)
        db = np.max(np.abs((r.theta - th)[p * q :] / sc)) if X.shape[1] else 0.0
        print(f"{j['case']:20s} {j['ll']:14.6f} {abs(at - j['ll']) / abs(j['ll']):9.1e} {solver:13s} "
              f"{r.log_likelihood - j['ll']:10.2e} {r.verification['verdict']:10s} {db:10.1e} {t:5.2f} {j['secs']:5.1f}")
