"""Two loose ends: InterceptBasis as x-basis against the public shift path (right- and
interval-censored, with and without β), and one larger design (n = 5000).

Run: as 02-prototype-parity.py, on the outdir of 02-r-interaction-likelihoods.R.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np

from mltpy.basis import BernsteinBasis, InteractionBasis, InterceptBasis, OneHotBasis
from mltpy.model import MLT
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData, CensoringType

P = import_module("02-interaction-prototype")
Q = import_module("02-prototype-parity")
F = import_module("02-prototype-fit")
warnings.simplefilter("ignore")
for case in ("right_shift_mev", "interval_shift_maxev"):
    j, y, _, x, Xd, _, cens = Q.load(Path(sys.argv[1]) / f"{case}.json")
    link = Q.LINK[j["dist"]]
    ib = InteractionBasis(BernsteinBasis(5, (0.0, 10.0)), InterceptBasis((0.0, 1.0)))
    for sh in (None, Xd):
        d = P.RowDesign.build(ib, y, np.zeros(y.n), X_shift=sh, censoring=cens)
        r, _ = F.fit(d, link, y.n, "auglag")
        m = MLT(order=5, support=(0.0, 10.0), censoring=cens, base_distribution=link,
                optimizer_config=OptimizerConfig(random_state=0)).fit(y, X=sh)
        print(f"intercept {case:22s} shift {sh is not None!s:5s} diff ell "
              f"{r.log_likelihood - m.result_.log_likelihood:.1e} max|dtheta| "
              f"{np.abs(r.theta - m.theta_).max():.1e}")
rng = np.random.default_rng(0)
n = 5000
s, z = rng.integers(0, 6, n), rng.normal(size=(n, 4))
t = np.clip(np.exp(0.2 * s) * rng.exponential(size=n) * np.exp(-z @ [0.3, -0.2, 0, 0.1]), 1e-3, 9.99)
c = rng.uniform(0, 8, n)
e, o = t <= c, np.minimum(t, c)
y = CensoredData(np.where(e, o, np.nan), o, np.where(e, o, np.inf))
d = P.RowDesign.build(InteractionBasis(BernsteinBasis(6, (0.0, 10.0)), OneHotBasis(6)), y,
                      s.astype(float), X_shift=z, censoring=CensoringType.RIGHT)
for solver in ("auglag", "slsqp", "trust-constr"):
    r, sec = F.fit(d, "min_extreme_value", n, solver)
    print(f"n = {n}, 6 strata, 46 parameters  {solver:13s} ell {r.log_likelihood:.6f} "
          f"{r.verification['verdict']}  {sec:.1f}s  beta {np.round(r.theta[-4:], 3)}")
