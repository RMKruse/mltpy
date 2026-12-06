import json
import sys
import warnings

import numpy as np

from mltpy import MLT
from mltpy.optimizer import OptimizerConfig

S = sys.argv[1]
out = {}
n = 1000
for scaled in [False, True]:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 2))
    Xs = rng.normal(size=(n, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    np.savetxt(f"{S}/exp_data.txt", np.column_stack([y, X, Xs]), fmt="%.17g")
    for solver in ["auglag", "slsqp", "trust-constr"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = MLT(
                order=6,
                support=(0.0, float(y.max()) * 1.01),
                base_distribution="exponential",
                scaling=Xs if scaled else None,
                optimizer_config=OptimizerConfig(solver=solver),
            ).fit(y, X, offset=np.full(n, 0.2))
        H = m.hessian_
        rec = dict(
            theta=m.theta_.tolist(),
            conv=bool(m.result_.converged),
            status=str(getattr(m.result_, "verdict", "")),
            eig=np.linalg.eigvalsh(H).tolist(),
        )
        for reg in ["active", "auglag"]:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    rec[f"vdiag_{reg}"] = np.diag(m.vcov(regularize=reg)).tolist()
                except Exception as e:
                    rec[f"vdiag_{reg}"] = repr(e)
                rec[f"warn_{reg}"] = [
                    str(x.message)[:80] for x in w if "unverified" not in str(x.message)
                ]
        out[f"exp_{'scaled' if scaled else 'unscaled'}_{solver}"] = rec
json.dump(out, open(f"{S}/py_exp.json", "w"), indent=1)
for k, r in out.items():
    print(k, "conv", r["conv"], "theta", np.round(r["theta"], 4).tolist())
    print("   eig", np.round(r["eig"], 4).tolist())
    for reg in ["active", "auglag"]:
        v = r[f"vdiag_{reg}"]
        print(
            f"   {reg}:",
            np.round(v, 4).tolist() if isinstance(v, list) else v,
            r[f"warn_{reg}"],
        )
