"""Delayed entry under the min-extreme-value link: the likelihood has a ridge at
infinity, one per stratum.

With h = K + exp(-K) g(y), exp(h) -> exp(K) + g(y) as K -> inf, so a
left-truncated row's exp(h(y)) - exp(h(t)) -> g(y) - g(t) and log h' + h ->
log g'. The limit is the *exponential-base* left-truncated likelihood of the
Bernstein polynomial g. If its maximum beats every finite stationary point, the
MEV fit has no MLE in that stratum.

Run: as 02-prototype-parity.py, with the case rightLT_mev present.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np

from mltpy.model import MLT
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData

P = import_module("02-interaction-prototype")
Q = import_module("02-prototype-parity")
from mltpy.likelihood import _get_dist

j, y, ib, x, _, _, cens = Q.load(Path(sys.argv[1]) / "rightLT_mev.json")
warnings.simplefilter("ignore")
rth = P.r_to_layout(np.array(j["mle"]["theta"]), 6, 3).reshape(6, 3)
for k in range(3):
    m = x == k
    sub = CensoredData(exact=y.exact[m], lower=y.lower[m], upper=y.upper[m],
                       trunc_lower=y.trunc_lower[m])

    def fit(base, solver):
        try:
            f = MLT(order=5, support=(0.0, 10.0), censoring=cens, base_distribution=base,
                    optimizer_config=OptimizerConfig(solver=solver, random_state=0)).fit(sub)
        except RuntimeError as e:
            return None, "raised"
        return f, f"{f.result_.log_likelihood:.5f} ({f.result_.verification['verdict'][:4]})"

    print(f"stratum {k}: n={m.sum()}")
    fits = {s: fit("min_extreme_value", s) for s in ("auglag", "slsqp", "trust-constr")}
    print("   MEV fits      ", {s: v[1] for s, v in fits.items()})
    e, txt = fit("exponential", "auglag")
    print("   limit (K=inf) ", txt)
    g = e.theta_
    from mltpy.likelihood import _log_likelihood_from_dist
    from mltpy.basis import BernsteinBasis
    b = BernsteinBasis(order=5, support=(0.0, 10.0))
    for K in (2.0, 5.0, 8.0, 11.0):
        ll = _log_likelihood_from_dist(K + np.exp(-K) * g, b, sub, None, cens,
                                       _get_dist("min_extreme_value"))
        print(f"   MEV ell at h = K + exp(-K) g, K={K:4.0f}: {ll:.5f}")
    print("   R theta       ", np.round(rth[:, k], 3))
