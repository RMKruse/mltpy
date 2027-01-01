"""How often does a left-truncated stratum have no finite MLE?

If every row is left-truncated, h = K + g (logistic), K + g/K (normal) or
K + exp(-K) g (min-extreme-value) gives, as K -> inf,
    log f(h(y)) h'(y) - log S(h(t))  ->  -(g(y) - g(t)) + log g'(y),
the exponential-base likelihood of g. Its maximum l_inf is therefore a supremum
at infinity. Per stratum of 02-truncated-search.py's designs, compare l_inf (a
public exponential fit) with the best public shift fit of the link.

Run: as 02-prototype-parity.py, arguments <link> <seeds>.
"""

import sys
import warnings

import numpy as np

from mltpy.model import MLT
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData

warnings.simplefilter("ignore")
link, seeds = sys.argv[1], int(sys.argv[2])


def fit(base, solver, y, t):
    try:
        r = MLT(order=5, support=(0.0, 10.0), base_distribution=base,
                optimizer_config=OptimizerConfig(solver=solver, random_state=0)
                ).fit(CensoredData(y, y, y, trunc_lower=t)).result_
    except RuntimeError:
        return -np.inf, np.nan, "raised"
    return r.log_likelihood, np.abs(r.theta).max(), r.verification["verdict"]


rows = []
for seed in range(seeds):
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 3, 400)
    y = np.array([4.0, 5.0, 6.0])[s] + np.array([1.0, 1.5, 0.8])[s] * rng.normal(size=400)
    t = rng.uniform(0, 8, 400)
    keep = (y > t) & (y > 0) & (y < 10)
    s, y, t = s[keep][:180], y[keep][:180], t[keep][:180]
    for k in range(3):
        m = s == k
        lim = fit("exponential", "auglag", y[m], t[m])
        a = fit(link, "auglag", y[m], t[m])
        b = fit(link, "trust-constr", y[m], t[m])
        best = a if a[0] >= b[0] else b
        rows.append((lim[0] - a[0], lim[0] - b[0], a[1], b[1],
                     a[2] == "verified", b[2] == "verified", lim[2] == "verified"))
r = np.array(rows, float)
gap = np.minimum(r[:, 0], r[:, 1])  # l_inf - best finite point
print(f"{link}: {len(r)} strata, exponential limit verified in {int(r[:, 6].sum())}; "
      f"quantiles 0/.25/.5/.75/1 of l_inf - best: {np.quantile(gap, [0, .25, .5, .75, 1]).round(7)}")
finite = gap < -1e-4  # some finite point beats the limit
ridge = ~finite  # best point is at, or below, the limit at infinity
print(f"  a finite point beats the limit: {finite.sum()};  best point sits on the ridge: {ridge.sum()}")
for i, name in ((0, "auglag"), (1, "trust-constr")):
    print(f"  {name:13s} verified {int(r[:, 4 + i].sum())} (on the ridge {int(r[ridge, 4 + i].sum())});"
          f" median max|theta| ridge {np.median(r[ridge, 2 + i]) if ridge.any() else 0:.3g},"
          f" else {np.median(r[finite, 2 + i]) if finite.any() else 0:.3g};"
          f" short of the best by > 1e-3: {int((r[:, i] - gap > 1e-3).sum())}")
