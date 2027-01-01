"""Probe 04-survtram (mltpy side): which tutorial models fit today?

Usage: .venv/bin/python -I 04-survtram.py <outdir of 04-survtram.R> <repo>/src
"""

import sys

sys.path.insert(0, sys.argv[2])
import numpy as np

from mltpy import (
    BernsteinBasis,
    CensoredData,
    CensoringType,
    InteractionBasis,
    LogBernsteinBasis,
    OneHotBasis,
    OptimizerConfig,
    log_likelihood,
)
from mltpy import ConditionalTransformationModel as CTM

O = sys.argv[1]
d = np.genfromtxt(f"{O}/surv.csv", delimiter=",", names=True)
ref = {k: (float(a), b) for k, a, b in
       (r.split(",") for r in open(f"{O}/surv_ref.csv").read().split("\n")[1:] if r)}
lo, hi = d["lo"].copy(), np.where(d["hi"] > 1e8, np.inf, d["hi"])
ex = lo == hi
y = CensoredData(exact=np.where(ex, lo, np.nan), lower=lo, upper=hi)
su = (0.01, float(max(lo.max(), hi[np.isfinite(hi)].max())))
arm, st = d["arm"][:, None], d["st"]
cfg = OptimizerConfig(random_state=0)
kw = dict(censoring=CensoringType.INTERVAL, optimizer_config=cfg)
B, IB = BernsteinBasis(6, su), InteractionBasis(BernsteinBasis(6, su), OneHotBasis(2))
mev = "min_extreme_value"
runs = {
    "weibull": lambda: CTM(LogBernsteinBasis(1, su), base_distribution=mev, **kw
                           ).fit(y, arm),
    "cox": lambda: CTM(B, base_distribution=mev, **kw).fit(y, arm),
    "cox_scale": lambda: CTM(B, base_distribution=mev, scaling=arm, **kw).fit(y, arm),
    "colr": lambda: CTM(B, base_distribution="logistic", **kw).fit(y, arm),
    "cox_strata": lambda: CTM(IB, base_distribution=mev, **kw).fit(
        y, np.column_stack([st, d["arm"]])),
    "cox_timevar": lambda: CTM(IB, base_distribution=mev, **kw).fit(y, d["arm"]),
    "cox_timevar_age": lambda: CTM(IB, base_distribution=mev, **kw).fit(
        y, np.column_stack([d["arm"], d["age"]])),
}
for k, f in runs.items():
    ll_r, c = ref[k]
    try:
        m = f()
        b = m._transformation().beta[0]
        print(f"{k:<16s} mltpy {m.result_.log_likelihood:.7f} R {ll_r:.7f} "
              f"diff {m.result_.log_likelihood - ll_r:+.1e} verified {m.result_.converged}"
              f" beta {b:.6f} R coef {c}")
    except Exception as exc:
        print(f"{k:<16s} R {ll_r:.7f}  mltpy {type(exc).__name__}: {str(exc)[:75]}")

print("Aareg without a pin: theta_0 per censoring type (exponential base, one level)")
for tag, keep in [("exact + right", ex | np.isinf(hi)), ("exact + interval + right",
                                                         np.ones(lo.size, bool))]:
    i = keep & (d["arm"] == 0)
    yi = CensoredData(exact=y.exact[i], lower=lo[i], upper=hi[i])
    m = CTM(BernsteinBasis(6, (0.0, su[1])), base_distribution="exponential", **kw).fit(yi)
    print(f"  {tag:<26s} theta_0 {m.theta_[0]:.1e} verified {m.result_.converged}")
t = lo[ex]
tr = CensoredData(exact=t, lower=t, upper=t, trunc_lower=t / 2,
                  trunc_upper=np.full(t.size, np.inf))
th = np.linspace(0.0, 3.0, 7)
b0 = BernsteinBasis(6, (0.0, su[1]))
print("  left truncation: logLik at theta, theta + 1:",
      [float(log_likelihood(th + c, b0, tr, base_distribution="exponential"))
       for c in (0.0, 1.0)])
