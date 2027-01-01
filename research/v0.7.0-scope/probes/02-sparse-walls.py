"""Numerical dangers on the prototype: Laplace kinks with censoring, the interval wall
of the exponential base, and strata without information.

Run: as 02-prototype-parity.py, on the outdir of 02-r-interaction-likelihoods.R.
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np

from mltpy._covariance import covariance
from mltpy.likelihood import _get_dist
from mltpy.variables import CensoredData, CensoringType

P = import_module("02-interaction-prototype")
Q = import_module("02-prototype-parity")
F = import_module("02-prototype-fit")
out = Path(sys.argv[1])


def show(tag, d, link, n):
    for solver in ("auglag", "slsqp", "trust-constr"):
        try:
            r, s = F.fit(d, link, n, solver)
        except Exception as e:  # noqa: BLE001
            print(f"{tag:34s} {solver:13s} {type(e).__name__}: {str(e)[-90:]}")
            continue
        v = r.verification
        th = r.theta.reshape(6, 3)
        print(f"{tag:34s} {solver:13s} ell {r.log_likelihood:.6f} {v['verdict']:12s} "
              f"cert {v.get('certificate')}  CQ {v.get('constraint_qualification')}  "
              f"Theta[:,c] {np.round(th[[0, -1], 2], 2)} {s:.2f}s")
    return r


j, y, ib, x, *_ = Q.load(out / "right_mev.json")
R, I = CensoringType.RIGHT, CensoringType.INTERVAL
d = P.RowDesign.build(ib, y, x, censoring=R)
r = show("Laplace, right-censored", d, "laplace", y.n)
f = Q.oracle(y, ib, x, None, None, "laplace")
print(f"   oracle ell at that point {-f(r.theta):.6f}")
ji, yi, _, xi, *_ = Q.load(out / "interval_logistic.json")
show("exponential, interval (wall)", P.RowDesign.build(ib, yi, xi, censoring=I), "exponential", yi.n)
show("Laplace, interval + exact", P.RowDesign.build(ib, yi, xi, censoring=I), "laplace", yi.n)


def sub(keep):
    return CensoredData(y.exact[keep], y.lower[keep], y.upper[keep]), x[keep]


for tag, keep in (("stratum c empty", x != 2),
                  ("stratum c one exact row", (x != 2) | (np.arange(y.n) == np.flatnonzero((x == 2) & np.isfinite(y.exact))[0])),
                  ("stratum c all right-censored", (x != 2) | ~np.isfinite(y.exact))):
    ys, xs = sub(keep)
    d = P.RowDesign.build(ib, ys, xs, censoring=R)
    r = show(tag, d, "min_extreme_value", ys.n)
    H = d.hessian(r.theta, _get_dist("min_extreme_value"))
    print(f"   rank of the Hessian {np.linalg.matrix_rank(H)} of {len(H)}")
