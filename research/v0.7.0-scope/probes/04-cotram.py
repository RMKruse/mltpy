"""Probe 04-cotram (mltpy side): count models as a thin layer over shift fits.

Usage: .venv/bin/python -I 04-cotram.py <outdir of 04-cotram.R> <repo>/src
"""

import sys
import time
import warnings
from dataclasses import dataclass

sys.path.insert(0, sys.argv[2])
import numpy as np

from mltpy import (
    BernsteinBasis,
    CensoredData,
    CensoringType,
    LogBernsteinBasis,
    OptimizerConfig,
)
from mltpy import ConditionalTransformationModel as CTM

OUT = sys.argv[1]
DIST = {"logit": "logistic", "cloglog": "min_extreme_value",
        "loglog": "max_extreme_value", "probit": "normal"}


def rd(name):
    return np.genfromtxt(f"{OUT}/{name}.csv", delimiter=",", names=True, dtype=None,
                         encoding="utf-8")


def counts(y, plus_one):
    """R cotram:::.R.count: y -> (y - 1, y] and 0 -> (-Inf, 0], shifted."""
    lo = np.where(y == 0, -np.inf, y - 1.0 + plus_one)
    return CensoredData(exact=np.full(y.size, np.nan), lower=lo, upper=y + plus_one)


@dataclass
class Extrapolated:
    """Scratch basis: R's linear extrapolation above the inner support."""

    inner: object
    top: float
    log: bool

    @property
    def order(self):
        return self.inner.order

    @property
    def support(self):
        return (self.inner.support[0], self.top)

    def evaluate_with_derivative(self, y):
        y = np.atleast_1d(np.asarray(y, float))
        s = self.inner.support[1]
        B, dB = self.inner.evaluate_with_derivative(np.minimum(y, s))
        B, dB = B.copy(), dB.copy()
        i = y > s
        if self.log:                        # linear in log y
            B[i] += dB[i] * s * np.log(y[i] / s)[:, None]
            dB[i] *= (s / y[i])[:, None]
        else:
            B[i] += dB[i] * (y[i] - s)[:, None]
        return B, dB

    def evaluate(self, y):
        return self.evaluate_with_derivative(y)[0]

    def derivative(self, y, order=1):
        return self.evaluate_with_derivative(y)[1]

    def integrate(self, y):
        raise NotImplementedError


d, ref = rd("birds"), rd("cotram")
xn = ["AOT", "AFS", "GST", "DBH", "DWC", "LOG"]
y = d["SG5"].astype(float)
X = np.column_stack([d[c] for c in xn]).astype(float)
cfg = OptimizerConfig(random_state=0)
print("method   log  prob  mltpy logLik     R logLik         diff      max|beta-R| conv  s")
for r in ref:
    p1 = float(r["lf"] in (True, "TRUE", b"TRUE"))
    a, b = float(r["a"]), float(r["b"])
    basis = (LogBernsteinBasis if p1 else BernsteinBasis)(6, (a, b))
    if y.max() + p1 > b:
        basis = Extrapolated(basis, float(y.max() + p1), bool(p1))
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CTM(basis, censoring=CensoringType.INTERVAL, optimizer_config=cfg,
                base_distribution=DIST[r["method"]]).fit(counts(y, p1), X=X)
    s = time.perf_counter() - t0
    beta_r = np.array([r[c] for c in xn])
    print(f"{r['method']:<8s} {bool(p1)!s:<5s}{r['pr']:<5} {m.result_.log_likelihood:.9f} "
          f"{r['ll']:.9f} {m.result_.log_likelihood - r['ll']:+.1e}  "
          f"{np.abs(-m.theta_[7:] - beta_r).max():.1e}   {m.result_.converged} {s:.2f}")
    if r["method"] == "logit" and p1 and r["pr"] == 1:
        base = m
# discrete density P(Y = q) by differencing the CDF, against predict.cotram
dens = np.column_stack([
    [base.predict(np.array([q + 1.0]), X[i:i + 1], what="distribution")[0]
     - (base.predict(np.array([float(q)]), X[i:i + 1], what="distribution")[0] if q else 0.0)
     for q in range(4)] for i in range(2)])
R = np.genfromtxt(f"{OUT}/cotram_dens.csv", delimiter=",", skip_header=1)
print("max|P(Y=q) - R|, q = 0..3, two rows:", f"{np.abs(dens - R).max():.1e}")
print("score residuals:", base.residuals("score")[:3], " vcov ok:",
      bool(np.all(np.diag(base.vcov()) > 0)))
try:
    CTM(LogBernsteinBasis(6, (1.0, 3.0)), censoring=CensoringType.INTERVAL).fit(
        counts(y, 1.0))
except ValueError as exc:
    print("count above the support ->", str(exc)[:100])
