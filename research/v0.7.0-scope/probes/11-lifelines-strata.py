# Does lifelines fit one smooth baseline per stratum plus a shared shift by full ML?
import sys, warnings, io, contextlib
import numpy as np, pandas as pd
import lifelines
from lifelines import CoxPHFitter
print("lifelines", lifelines.__version__, "python", sys.version.split()[0])
warnings.simplefilter("ignore")
rng = np.random.default_rng(1)
n = 600
s = rng.integers(0, 2, n); x = rng.normal(size=n)
shape = np.where(s == 0, 1.0, 2.0)            # log H = shape*log t + 0.5 x : slope in log t depends on s
t = (rng.exponential(size=n) / np.exp(0.5 * x)) ** (1 / shape)
def show(tag, m):
    se = m.standard_errors_
    print(tag, "loglik", round(float(m.log_likelihood_), 3))
    print(pd.DataFrame({"est": m.params_, "se": se}).round(3).to_string())
def quiet(f):
    with contextlib.redirect_stdout(io.StringIO()): return f()
c = rng.exponential(3, n)
d = pd.DataFrame({"T": np.minimum(t, c), "E": (t <= c).astype(int), "x": x, "s": s})
for strata in (None, "s"):
    m = CoxPHFitter(baseline_estimation_method="spline", n_baseline_knots=2)
    quiet(lambda: m.fit(d, "T", "E", strata=strata)); show(f"right-censored strata={strata}", m)
g = np.array([0, .1, .25, .5, .75, 1, 1.5, 2, 3, np.inf]); k = np.searchsorted(g, t, side="left")
di = pd.DataFrame({"lo": g[k - 1], "hi": g[k], "x": x, "s": s})
m = CoxPHFitter(baseline_estimation_method="spline", n_baseline_knots=2)
try:
    quiet(lambda: m.fit_interval_censoring(di, "lo", "hi", strata="s")); show("interval-censored strata=s", m)
except Exception as e: print("interval + strata:", type(e).__name__, str(e)[:300])
print("--- controls for the interval-censored failure")
for strata in (None, "s"):
    for kn in (2, 3):
        m = CoxPHFitter(baseline_estimation_method="spline", n_baseline_knots=kn)
        try:
            quiet(lambda: m.fit_interval_censoring(di if strata else di.drop(columns="s"), "lo", "hi", strata=strata)); show(f"interval strata={strata} knots={kn}", m)
        except Exception as e: print("interval", strata, kn, type(e).__name__)
# the unit of time changes a stratified fit, because the strata share one intercept
for u in (1.0, 10.0):
    m = CoxPHFitter(baseline_estimation_method="spline", n_baseline_knots=2)
    dd = d.assign(T=d["T"] * u); quiet(lambda: m.fit(dd, "T", "E", strata="s"))
    print("time unit x", u, "loglik on the original scale", round(float(m.log_likelihood_) + np.log(u) * d["E"].sum(), 3), "beta_x", round(float(m.params_[("beta_", "x")]), 4))
