"""Probe 04-mvn-cdf: is scipy's normal CDF reproducible without a seed, by dimension?"""

import numpy as np
import scipy
from scipy.stats import multivariate_normal as mvn

print("scipy", scipy.__version__)
for J in (2, 3, 4):
    S = np.full((J, J), 0.4) + 0.6 * np.eye(J)
    v = [float(mvn.cdf(np.linspace(-0.5, 1.0, J), cov=S)) for _ in range(5)]
    print(f"J = {J}: 5 calls, spread {max(v) - min(v):.1e}, value {v[0]:.10f}")
