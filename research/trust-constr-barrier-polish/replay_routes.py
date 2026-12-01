"""Fits off the changed trust-constr routes: dump θ, ll, message, status.

Run once with the base src and once with the worktree src; diff the JSON.
Covers every auglag route (the polish-problem refactor and _polish_competes),
SLSQP, and trust-constr fits without observation-wise support rows.
"""

import json
import sys
import warnings

import numpy as np

import mltpy.optimizer as opt
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.variables import CensoredData, CensoringType

warnings.simplefilter("ignore")
rng = np.random.default_rng(238)
n = 60
y = rng.uniform(0.05, 0.95, n)
X = rng.uniform(-0.5, 0.5, (n, 2))
Xs = rng.normal(size=(n, 1)) * 0.5
off = rng.uniform(-0.2, 0.2, n)
b4 = BernsteinBasis(4, (0.0, 1.0))
cens = CensoredData.right_censored(np.minimum(y, 0.8), y > 0.8)
xi = rng.uniform(size=n)[:, None]
ib = InteractionBasis(BernsteinBasis(3, (0.0, 1.0)), BernsteinBasis(1, (0.0, 1.0)))
oh = InteractionBasis(BernsteinBasis(3, (0.0, 1.0)), OneHotBasis(K=2))
xo = rng.integers(0, 2, n).astype(float)[:, None]

cases = {
    "normal_shift": dict(basis=b4, y=y, X=X),
    "normal_scaled": dict(basis=b4, y=y, X=X, scaling=Xs),
    "exp_shift_offset": dict(
        basis=b4, y=y, X=X, offset=off, base_distribution="exponential"
    ),
    "exp_scaled_offset": dict(
        basis=b4,
        y=y,
        X=X,
        scaling=Xs,
        offset=off + 0.3,
        base_distribution="exponential",
    ),
    "exp_scale_only": dict(basis=b4, y=y, scaling=Xs, base_distribution="exponential"),
    "exp_intercept": dict(basis=b4, y=y, offset=off, base_distribution="exponential"),
    "logistic_right": dict(
        basis=b4,
        y=cens,
        X=X,
        censoring=CensoringType.RIGHT,
        base_distribution="logistic",
    ),
    "normal_pinned": dict(basis=b4, y=y, X=X, fixed={5: 0.3}),
    "exp_pinned": dict(
        basis=b4,
        y=y,
        X=X,
        offset=off + 0.3,
        base_distribution="exponential",
        fixed={5: 0.1},
    ),
    "interaction_normal": dict(basis=ib, y=y, X=xi),
    "interaction_exp": dict(
        basis=ib, y=y, X=xi, offset=off, base_distribution="exponential"
    ),
    "onehot_normal": dict(basis=oh, y=y, X=xo),
}
routes = {
    "auglag": list(cases),
    "slsqp": list(cases),
    # trust-constr only where no observation-wise support rows exist
    "trust-constr": [
        "normal_shift",
        "normal_scaled",
        "exp_scale_only",
        "exp_intercept",
        "logistic_right",
        "normal_pinned",
        "interaction_normal",
        "onehot_normal",
    ],
}
out = {}
for solver, names in routes.items():
    for name in names:
        kw = dict(cases[name])
        fixed = kw.pop("fixed", None)
        basis, yy = kw.pop("basis"), kw.pop("y")
        try:
            r = opt.optimize(
                basis,
                yy,
                config=opt.OptimizerConfig(
                    solver=solver, random_state=1, fixed_params=fixed
                ),
                **kw,
            )
            out[f"{solver}/{name}"] = dict(
                theta=r.theta.tolist(),
                ll=r.log_likelihood,
                msg=r.solver_message,
                status=r.raw_status,
                restarts=r.n_restarts,
                verdict=r.verification["verdict"],
                n_iter=r.n_iter,
            )
        except Exception as exc:  # recorded
            out[f"{solver}/{name}"] = dict(error=repr(exc))
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(len(out), "fits")
