"""Two identities.

1. Logistic base: R's shifting score residual (-dl/dalpha) equals the
   probability-scale residual (Shepherd et al. 2016; Kawaguchi et al. 2024) for
   exact, right-, left- and interval-censored rows.
2. The active-set covariance is never larger than inv(H) when H is positive
   definite, although the docstring of vcov(regularize="auglag") says it widens
   intervals.

Usage: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<repo>/src python 05-psr-and-active-vcov.py
"""

import warnings

import numpy as np
from mltpy import BernsteinBasis, InteractionBasis, OneHotBasis, OptimizerConfig
from mltpy import ConditionalTransformationModel as CTM
from scipy.stats import logistic

rng = np.random.default_rng(0)
a = rng.normal(0, 2, 1000)
b = a + rng.exponential(1.0, 1000)
F, f, S = logistic.cdf, logistic.pdf, logistic.sf
eps = 1e-5
ll = {
    "exact": (lambda t: logistic.logpdf(a + t), 2 * F(a) - 1),
    "right": (lambda t: logistic.logsf(a + t), F(a)),
    "left": (lambda t: logistic.logcdf(a + t), F(a) - 1),
    "interval": (lambda t: np.log(F(b + t) - F(a + t)), F(a) + F(b) - 1),
}
for name, (g, psr) in ll.items():
    score = -(g(eps) - g(-eps)) / (2 * eps)
    print(f"{name:9s} max |-dl/dalpha - PSR| = {np.abs(score - psr).max():.1e}")

s = np.r_[np.zeros(100), np.ones(400)]
m = CTM(InteractionBasis(BernsteinBasis(6, (-3.5, 3.5)), OneHotBasis(2)), optimizer_config=OptimizerConfig(random_state=0))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    m.fit(rng.normal(size=500).clip(-3.4, 3.4), X=s)
    V, VA = m.vcov(), m.vcov(regularize="auglag")
ev = np.linalg.eigvalsh(m.hessian_)
print(f"H eigenvalues {ev.min():.2e} .. {ev.max():.2e}; binding rows {(m.result_.mu_ineq > 1e-8 * 500).sum()}")
print("SE ratio auglag / default:", np.round(np.sqrt(np.diag(VA) / np.diag(V)), 3))
print(f"smallest eigenvalue of V - VA: {np.linalg.eigvalsh(V - VA).min():.1e}")
