"""Shortfall of the refit pinned at theta_hat_j, over bases, data and solvers."""
import sys, warnings
import numpy as np
import common
from mltpy.basis import BernsteinBasis
from mltpy.model import ConditionalTransformationModel as C
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData, CensoringType
import inspect

def scan(tag, m):
    th = m.theta_; lh = m.result_.log_likelihood; W = float(m.n_obs_); bad=[]; fail=0
    for j in range(th.size):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); d = lh - m._profile_loglik_at(j, float(th[j]))
            bad.append(d)
        except Exception as e: fail += 1
    bad = np.array(bad)
    print(f"{tag:60s} ver={m.result_.converged} max short={bad.max() if bad.size else np.nan:.2e} n>1e-4W={int((bad>1e-4*W).sum())} n>1e-9={int((bad>1e-9).sum())} fail={fail}", flush=True)

for name, spec in common.specs().items():
    for s in ("auglag","slsqp","trust-constr"):
        scan(f"{name} {s}", common.fit(spec, s))
P = inspect.signature(CensoredData).parameters
print(list(P))
for base in ("normal","logistic","min_extreme_value","max_extreme_value","exponential","laplace"):
  for seed in range(3):
    rng = np.random.default_rng(1000+seed); n=100
    x = rng.normal(size=(n,2)); y = np.clip(5 + x@[0.5,-0.3] + rng.standard_t(3,size=n), 0.05, 14.9)
    b = BernsteinBasis(order=5, support=(0.0, 15.0))
    for s in ("auglag","slsqp","trust-constr"):
      for sc in (None, x[:, :1]):
        if base=="laplace" and sc is not None: pass
        m = C(b, base_distribution=base, scaling=sc, optimizer_config=OptimizerConfig(solver=s, random_state=0))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); m.fit(y, X=x)
            scan(f"exact {base} seed{seed} scale={sc is not None} {s}", m)
        except Exception as e: print("ERR", base, s, repr(e)[:120])
