"""Probe: scaled exponential (nonlinear support rows), dense vs sparse_jacobian."""

import resource
import sys
import time
import warnings

import numpy as np

import mltpy.optimizer as opt
from mltpy import MLT, OptimizerConfig

mode, n, solver = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if mode == "sparse":
    orig = opt._scipy_options
    opt._scipy_options = lambda c: (
        {**orig(c), "sparse_jacobian": True, "factorization_method": "AugmentedSystem"}
        if c.solver == "trust-constr"
        else orig(c)
    )
rng = np.random.default_rng(0)
X = rng.normal(size=(n, 2))
Xs = rng.normal(size=(n, 1))
y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.3 * Xs[:, 0]))
warnings.simplefilter("ignore")
m = MLT(
    order=6,
    support=(0.0, float(y.max()) * 1.01),
    base_distribution="exponential",
    scaling=Xs,
    optimizer_config=OptimizerConfig(solver=solver),
)
t = time.perf_counter()
m.fit(y, X)
dt = time.perf_counter() - t
r = m.result_
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
print(
    f"{mode:6s} {solver:12s} n={n} t={dt:.2f}s maxrss={rss:.0f}MiB "
    f"ll={r.log_likelihood:.8f} conv={r.converged}"
)
