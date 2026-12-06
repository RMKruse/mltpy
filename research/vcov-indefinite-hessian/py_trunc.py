import json
import sys
import warnings

import numpy as np

from mltpy import MLT, CensoredData
from mltpy.optimizer import OptimizerConfig

out = {}
# Witness A: truncated
rng = np.random.default_rng(1)
n = 100
X = rng.normal(size=(n, 2)) * 0.5
y = 0.05 + 0.9 / (1 + np.exp(-(X[:, 0] + rng.logistic(size=n)) / 2))
cd = CensoredData(
    exact=y.copy(),
    lower=y.copy(),
    upper=y.copy(),
    trunc_lower=np.full(n, 0.01),
    trunc_upper=np.full(n, 0.99),
)
for solver in ["auglag", "slsqp", "trust-constr"]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MLT(
            order=4, support=(0.0, 1.0), optimizer_config=OptimizerConfig(solver=solver)
        ).fit(cd, offset=np.full(n, 0.3))
    H = m.hessian_
    rec = dict(
        theta=m.theta_.tolist(),
        conv=bool(m.result_.converged),
        eig=np.linalg.eigvalsh(H).tolist(),
    )
    for reg in ["active", "auglag"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                rec[f"vdiag_{reg}"] = np.diag(m.vcov(regularize=reg)).tolist()
            except Exception as e:
                rec[f"vdiag_{reg}"] = repr(e)
    out[f"trunc_{solver}"] = rec
np.savetxt(sys.argv[1] + "/trunc_y.txt", y, fmt="%.17g")
json.dump(out, open(sys.argv[1] + "/py_trunc.json", "w"), indent=1)
print(json.dumps(out, indent=1))
