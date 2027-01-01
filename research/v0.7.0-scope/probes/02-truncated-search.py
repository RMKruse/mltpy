"""Do truncated stratified fits need ADR 0007's K = 5 and ADR 0013's data-driven start?

Exact, left-truncated data in three strata. Reference: the sum of the public
per-stratum shift fits (data-driven start, K = 5), the same likelihood by
separability. The joint fit starts from today's linear start, from R's data-driven
start (one marginal ECDF, `.mlt_start`), or from the per-stratum ECDF. Counts are fits whose
log-likelihood falls more than 1e-3 nats short of the best known value.

Run: as 02-prototype-parity.py, arguments <link> <seeds>.
"""

import sys
import warnings
from importlib import import_module

import numpy as np

from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.model import MLT
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData, CensoringType

from dataclasses import replace

from mltpy import optimizer as opt
from mltpy.likelihood import _get_dist

P = import_module("02-interaction-prototype")
warnings.simplefilter("ignore")
link, seeds = sys.argv[1], int(sys.argv[2])
ways = [(s, k, st) for s in ("auglag", "trust-constr") for k in (1, 5)
        for st in ("linear", "R", "stratum")]


def starts(basis, data, s, dist):
    """Column-wise BVLS starts: with one-hot x R's least squares separates."""
    ones, out = None, {"linear": None}
    y = data.exact
    _ecdf = opt._weighted_ecdf
    for name in ("R", "stratum"):
        cols = []
        for k in range(3):
            m = s == k
            if name == "R":  # quantiles from the marginal ECDF, rows of stratum k
                P_all = _ecdf(y, np.ones(len(y)))
                opt._weighted_ecdf = lambda v, w, P=P_all[m]: P
            cols.append(opt._data_driven_start(
                basis, CensoredData(y[m], y[m], y[m]), None, ones, None, dist))
            opt._weighted_ecdf = _ecdf
        out[name] = np.column_stack(cols).ravel()
    return out


def fit_from(d, dist, start, solver, budget):
    prob = opt._InteractionProblem.build(d, dist, n=d.n, nonneg_lower=False)
    if start is not None:
        prob = replace(prob, start=start)
    cfg, _ = opt._resolve_search(opt.OptimizerConfig(
        solver=solver, random_state=0, search_budget=budget), prob.truncated)
    return opt._optimize_interaction(prob, cfg)
short, bad, err = ({w: 0 for w in ways} for _ in range(3))
ref_short = 0
for seed in range(seeds):
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 3, 400)
    y = np.array([4.0, 5.0, 6.0])[s] + np.array([1.0, 1.5, 0.8])[s] * rng.normal(size=400)
    t = rng.uniform(0, 8, 400)
    keep = (y > t) & (y > 0) & (y < 10)
    s, y, t = s[keep][:180], y[keep][:180], t[keep][:180]
    data = CensoredData(y, y, y, trunc_lower=t)
    ref = 0.0
    for k in range(3):
        m = s == k
        r = MLT(order=5, support=(0.0, 10.0), base_distribution=link,
                optimizer_config=OptimizerConfig(random_state=0)).fit(
            CensoredData(y[m], y[m], y[m], trunc_lower=t[m]))
        ref += r.result_.log_likelihood
    ib = InteractionBasis(BernsteinBasis(5, (0.0, 10.0)), OneHotBasis(3))
    d = P.RowDesign.build(ib, data, s.astype(float), censoring=CensoringType.NONE)
    ll = {}
    dist = _get_dist(link)
    st = starts(ib.y_basis, data, s, dist)
    for w in ways:
        try:
            r = fit_from(d, dist, st[w[2]], w[0], w[1])
            ll[w] = r.log_likelihood
            bad[w] += r.verification["verdict"] != "verified"
        except RuntimeError:
            err[w] += 1
    best = max([ref, *ll.values()])
    ref_short += ref < best - 1e-3
    for w, v in ll.items():
        short[w] += v < best - 1e-3
print(f"{link}: {seeds} designs; per-stratum shift fits short of the best: {ref_short}")
for w in ways:
    print(f"  joint {w[0]:13s} K={w[1]} start {w[2]:8s}: short {short[w]:3d}, not verified {bad[w]:3d}, raised {err[w]}")
