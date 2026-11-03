"""Probe: trust-constr exponential interaction fit, dense vs sparse_jacobian."""

import resource
import sys
import time
import warnings

import numpy as np

import mltpy.optimizer as opt
from mltpy import (
    BernsteinBasis,
    ConditionalTransformationModel,
    InteractionBasis,
    OptimizerConfig,
)

mode, n, solver = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if mode == "sparse":
    orig = opt._scipy_options
    opt._scipy_options = lambda c: (
        {**orig(c), "sparse_jacobian": True} if c.solver == "trust-constr" else orig(c)
    )
rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, size=n)
y = rng.exponential(scale=np.exp(-0.5 * x))
warnings.simplefilter("ignore")
basis = InteractionBasis(
    BernsteinBasis(order=4, support=(0.0, float(y.max()) * 1.01)),
    BernsteinBasis(order=2, support=(-1.0, 1.0)),
)
m = ConditionalTransformationModel(
    basis,
    base_distribution="exponential",
    optimizer_config=OptimizerConfig(solver=solver),
)
t = time.perf_counter()
m.fit(y, X=x[:, None])
dt = time.perf_counter() - t
r = m.result_
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
print(
    f"{mode:6s} {solver:12s} n={n} t={dt:.2f}s maxrss={rss:.0f}MiB "
    f"ll={r.log_likelihood:.8f} conv={r.converged}"
)
