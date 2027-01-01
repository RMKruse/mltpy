"""Probe 03-parity: tram's tests and effect measures from mltpy's public pieces.

Reads the directory written by 03-reference.R. The score statistic needs only a
pinned refit (``fixed_params``), ``estfun()`` and ``hessian_``; the asymptotic
permutation test only ``residuals()`` of that refit; PI and OVL only
``theta_`` and ``vcov()``.
Run: PYTHONPATH=src .venv/bin/python 03-parity.py <refdir>
"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

from mltpy import BoxCox, CensoredData, Colr, Coxph, Lehmann, OptimizerConfig
from mltpy._spline import approx, hyman_spline

warnings.simplefilter("ignore")
ref_dir = Path(sys.argv[1])
raw = np.genfromtxt(ref_dir / "data.csv", delimiter=",", names=True)
a, b = (float(v) for v in (ref_dir / "support.txt").read_text().split())
ref: dict[tuple[str, str], list[float]] = {}
with open(ref_dir / "reference.csv") as fh:
    for row in csv.DictReader(fh):
        ref.setdefault((row["model"], row["what"]), []).append(float(row["value"]))

y, X = raw["y"], np.column_stack([raw["trt"], raw["x"]])
ev = raw["ev"].astype(bool)
y_rc = CensoredData(
    exact=np.where(ev, y, np.nan), lower=y, upper=np.where(ev, y, np.inf)
)
trt = raw["trt"][:, None]
P = 7


def pinned(cls, yy, XX, scaling, j, v):
    cfg = OptimizerConfig(random_state=0, fixed_params={j: v})
    return cls((a, b), optimizer_config=cfg, **scaling).fit(yy, X=XX)


def z_score(m, j):
    """tram's Z (sign of R's estfun: minus the log-likelihood score)."""
    v = np.linalg.inv(m.hessian_)[j, j]
    return -m.estfun()[:, j].sum() * np.sqrt(v)


def rel(x, r):
    return float(np.max(np.abs(np.asarray(x) / np.asarray(r) - 1)))


PI = {
    "boxcox": lambda t: norm.cdf(t / np.sqrt(2)),
    "colr": lambda t: np.exp(t) * (np.expm1(t) - t) / np.expm1(t) ** 2,
    "lehmann": expit,
    "coxph_rc": expit,
}
OVL = {
    "boxcox": lambda t: 2 * norm.cdf(-abs(t) / 2),
    "colr": lambda t: 2 * expit(-abs(t) / 2),
}
OVL["lehmann"] = OVL["coxph_rc"] = lambda t: (
    1
    + np.exp(abs(t) / np.expm1(-abs(t)))
    - np.exp(-abs(t) / np.expm1(abs(t)))
)

cases = [
    ("colr", Colr, y, X, {}, "trtB", 7, 1.0),
    ("boxcox", BoxCox, y, X, {}, "trtB", 7, -1.0),
    ("lehmann", Lehmann, y, X, {}, "trtB", 7, -1.0),
    ("coxph_rc", Coxph, y_rc, X, {}, "trtB", 7, 1.0),
    ("colr_scaled", Colr, y, trt, {"scaling": trt}, "trtB", 7, 1.0),
    ("colr_scaled", Colr, y, trt, {"scaling": trt}, "scl_trtB", 8, 1.0),
]
print(f"{'model':<12}{'parm':<10}{'quantity':<22}{'mltpy':>18}{'R':>18}{'rel':>10}")
for name, cls, yy, XX, scl, parm, j, sg in cases:

    def show(q, x, r):
        x, r = np.atleast_1d(x), np.atleast_1d(r)
        for xi, ri in zip(x, r, strict=True):
            print(f"{name:<12}{parm:<10}{q:<22}{xi:>18.10f}{ri:>18.10f}{rel(xi, ri):>10.1e}")

    full = cls((a, b), optimizer_config=OptimizerConfig(random_state=0), **scl)
    full.fit(yy, X=XX)
    est, se = sg * full.theta_[j], full.standard_errors()[j]
    show("loglik", full.result_.log_likelihood, ref[name, "loglik"])
    m0 = pinned(cls, yy, XX, scl, j, 0.0)
    show("score Z", sg * z_score(m0, j), ref[name, f"score.Z:{parm}"])
    if scl:
        # R's Hessian() of a scaled model ignores its parameter argument and
        # returns the Hessian stored at the MLE (mlt.R:561-574).
        z_mle = -sg * m0.estfun()[:, j].sum() * se
        show("score Z, V at MLE", z_mle, ref[name, f"score.Z:{parm}"])

    # R's interval: Hyman spline through Z on a 25-point Wald grid, inverted
    # by linear interpolation of 3 * 25 spline points.
    alpha = 0.025
    half = norm.ppf(1 - alpha / 10) * se
    grid = np.linspace(est - half, est + half, 25)
    zg = np.array([sg * z_score(pinned(cls, yy, XX, scl, j, sg * v), j) for v in grid])
    sx, sy = hyman_spline(grid, zg)
    ci_r = approx(sy, sx, norm.ppf([alpha, 1 - alpha]))
    show("score CI (R algorithm)", ci_r, ref[name, f"score.ci:{parm}"])
    ci = [
        brentq(
            lambda v: sg * z_score(pinned(cls, yy, XX, scl, j, sg * v), j) - q,
            est - half,
            est + half,
            xtol=1e-12,
        )
        for q in norm.ppf([alpha, 1 - alpha])
    ]
    show("score CI (root)", ci, ref[name, f"score.ci:{parm}"])

    if parm == "trtB":
        # Strasser-Weber conditional mean and variance, normal reference.
        r, g = m0.residuals(), XX[:, 0]
        n = r.size
        t, e = r @ g, r.mean() * g.sum()
        v = r.var() * (n * (g @ g) - g.sum() ** 2) / (n - 1)
        z = sg * (t - e) / np.sqrt(v)
        show("perm Z (asymptotic)", z, ref[name, f"perm.Z:{parm}"])
        show("perm p (asymptotic)", 2 * norm.sf(abs(z)), ref[name, f"perm.p:{parm}"])
    if name in PI:
        t = -full.theta_[j]
        lim = t + norm.ppf(0.975) * se * np.array([0.0, -1.0, 1.0])
        show("PI, lwr, upr", PI[name](lim), ref[name, "PI.ci"])
        o = [OVL[name](v) for v in lim]
        show("OVL", o[0], ref[name, "OVL"])
        show("OVL CI", sorted(o[1:]), ref[name, "OVL.ci"][1:])
