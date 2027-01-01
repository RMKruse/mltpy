"""Probe 08-12: vcov() of exponential interaction fits against per-stratum shift fits, at HEAD."""

import sys
import warnings

import numpy as np
from mltpy import BernsteinBasis, InteractionBasis, OneHotBasis, OptimizerConfig
from mltpy import ConditionalTransformationModel as CTM
from mltpy._covariance import binding_rows, covariance

sys.dont_write_bytecode = True
np.set_printoptions(precision=4, linewidth=150, suppress=True)
rng = np.random.default_rng(0)
n = 300
s = rng.integers(0, 2, n).astype(float)
y = rng.exponential(1 + s)
yb = BernsteinBasis(3, (0.0, 1.05 * y.max()))
CFG = OptimizerConfig(random_state=0)


def se(m):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        v = np.sqrt(np.diag(m.vcov()))
    return v, ("RIDGE" if any("not invertible" in str(x.message) for x in w) else "no ridge")


m = CTM(InteractionBasis(yb, OneHotBasis(2)), base_distribution="exponential", optimizer_config=CFG).fit(y, X=s)
v, r = se(m)
print("interaction:", m.result_.verification["verdict"], r, "SE by level\n", v.reshape(4, 2).T)
for k in (0, 1):
    mk = CTM(yb, base_distribution="exponential", optimizer_config=CFG).fit(y[s == k])
    vk, rk = se(mk)
    print(f"shift fit of level {k}: {rk}, SE {vk}, max |dtheta| {np.abs(mk.theta_ - m.theta_.reshape(4, 2)[:, k]).max():.1e}")
A, mu = m._A_ineq_, m.result_.mu_ineq
B = binding_rows(A, mu, float(n)) if mu is not None else A[:0]
print("rows of A_ineq", A.shape[0], "| binding", len(B), "| rank of the binding rows", np.linalg.matrix_rank(B) if len(B) else 0, "| distinct", len(np.unique(B, axis=0)))
Au, inv = np.unique(A, axis=0, return_inverse=True)
muu = np.bincount(inv.ravel(), weights=mu)
c = covariance(m.hessian_, A_ineq=Au, mu_ineq=muu, fixed=None, total_weight=float(n), regularize="active")
print("same fit, duplicate rows merged and their multipliers added: form", c.form, "SE by level\n", np.sqrt(np.diag(c.matrix)).reshape(4, 2).T)
