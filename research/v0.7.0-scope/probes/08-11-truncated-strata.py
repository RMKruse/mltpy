"""Probe 08-11: why the left-truncated strata of 08-04 are `rejected`. Shift path at HEAD, one stratum at a
time (no prototype code), then the prototype on entry times that leave the risk set and the scale alone."""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
warnings.simplefilter("ignore")
R = Path(sys.argv[1])
sp = importlib.util.spec_from_file_location("gen", Path(__file__).parent / "08-04-general-interaction-design.py")
G = importlib.util.module_from_spec(sp)
sp.loader.exec_module(G)
from mltpy import BernsteinBasis, CensoredData, CensoringType, InteractionBasis, OneHotBasis, OptimizerConfig  # noqa: E402
from mltpy import ConditionalTransformationModel as CTM  # noqa: E402

np.set_printoptions(precision=3, linewidth=150, suppress=True)
c = np.genfromtxt(R / "cox.csv", delimiter=",", names=True)
e = np.loadtxt(R / "trunc.csv", skiprows=1)
sup = tuple(np.loadtxt(R / "cox_support.txt"))
t, ev, s = c["time"], c["ev"] == 1, c["s"]
yb = BernsteinBasis(4, sup)
thR = np.loadtxt(R / "strattrunc_theta.txt").reshape(2, 5)


def cdata(entry, m):
    cd = CensoredData.right_censored(t[m], ~ev[m])
    return CensoredData(exact=cd.exact, lower=cd.lower, upper=cd.upper, trunc_lower=entry[m])


for lab, entry in (("entry of 08-02 (half at 0)", e), ("no row enters at exactly 0", np.where(e == 0, -np.inf, e)), ("entry 0.1 x time", 0.1 * t)):
    print(lab)
    lls = 0.0
    for k in (0, 1):
        m = CTM(yb, censoring=CensoringType.RIGHT, base_distribution="min_extreme_value", optimizer_config=OptimizerConfig(random_state=0))
        m.fit(cdata(entry, s == k))
        v = m.result_.verification
        lls += m.result_.log_likelihood
        extra = f"  R theta {thR[k]}" if entry is e else ""
        print(f"  HEAD shift path, stratum {k}: {v['verdict']:9s} ll {m.result_.log_likelihood:.6f} theta {m.theta_}{extra}\n      {v['reason'][:110]}")
    r, _ = G.fit(InteractionBasis(yb, OneHotBasis(2)), cdata(entry, np.ones(len(t), bool)), s, CensoringType.RIGHT)
    print(f"  prototype, both strata: {r.verification['verdict']} ll {r.log_likelihood:.6f} (sum of strata {lls:.6f})")

print("against R mlt on the well-posed design (tleft = -Inf where nothing is truncated; 08-11-r-truncated-strata.R)")
en = np.where(e == 0, -np.inf, e)
th = np.loadtxt(R / "strattrunc2_theta.txt").reshape(2, 5).T.ravel()
llR = float(np.loadtxt(R / "strattrunc2_ll.txt"))
for solver in ("auglag", "trust-constr", "slsqp"):
    r, d = G.fit(InteractionBasis(yb, OneHotBasis(2)), cdata(en, np.ones(len(t), bool)), s, CensoringType.RIGHT, solver=solver)
    print(f"  {solver:13s} {r.verification['verdict']} ll-llR {r.log_likelihood - llR:+.1e} ll(thetaR)-llR {-d.nll(th, G._get_dist('min_extreme_value')) - llR:+.1e} |theta-R| {np.abs(r.theta - th).max():.1e}")
print("drift of the rejected stratum: ll along theta + shift, increments shrunk by exp(-shift) (hazard increments kept)")
m = s == 0
yy = cdata(e, m)
from mltpy import log_likelihood  # noqa: E402

base = thR[0]
for a in (0.0, 5.0, 10.0, 20.0):
    v = CTM(yb, censoring=CensoringType.RIGHT, base_distribution="min_extreme_value", optimizer_config=OptimizerConfig(random_state=0)).fit(yy).theta_
    w = v[0] + a + (v - v[0]) * np.exp(-a)
    print(f"  shift {a:4.0f}: ll {log_likelihood(w, yb, yy, base_distribution='min_extreme_value', censoring=CensoringType.RIGHT):.8f}")
