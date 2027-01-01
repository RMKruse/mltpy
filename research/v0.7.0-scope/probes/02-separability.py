"""Validation route without R: a one-hot interaction with no shift and no γ
separates into one ordinary fit per stratum, which today's *public* shift path
already supports for every censoring type and for truncation.

Compares the prototype's joint fit with the sum of per-stratum `MLT` fits.
Run: as 02-prototype-parity.py.
"""

import sys
import warnings
from importlib import import_module
from pathlib import Path

import numpy as np

from mltpy.model import MLT
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData

P = import_module("02-interaction-prototype")
Q = import_module("02-prototype-parity")
F = import_module("02-prototype-fit")

if __name__ == "__main__":
    solver = sys.argv[2] if len(sys.argv) > 2 else "auglag"
    print(f"{'case':22s} {'joint ell':>15s} {'sum of strata':>15s} {'diff':>9s} "
          f"{'max|dTheta|':>11s} joint / per-stratum verdicts, max|theta|")
    for path in sorted(Path(sys.argv[1]).glob("*.json")):
        j, y, ib, x, Xd, Xs, cens = Q.load(path)
        if j["inter"] != "s" or j["shift"] or j["scale"]:
            continue
        d = P.RowDesign.build(ib, y, x, censoring=cens)
        r, _ = F.fit(d, Q.LINK[j["dist"]], y.n, solver)
        Th = r.theta.reshape(ib.n_y_params, ib.n_x_params)
        ll, cols, verd = 0.0, [], []
        for k in range(3):
            m = x == k
            sub = CensoredData(
                exact=y.exact[m], lower=y.lower[m], upper=y.upper[m],
                trunc_lower=None if y.trunc_lower is None else y.trunc_lower[m],
                trunc_upper=None if y.trunc_upper is None else y.trunc_upper[m])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = MLT(order=j["order"], support=tuple(j["support"]), censoring=cens,
                          base_distribution=Q.LINK[j["dist"]],
                          optimizer_config=OptimizerConfig(solver=solver, random_state=0),
                          ).fit(sub)
            ll += fit.result_.log_likelihood
            cols.append(fit.theta_)
            verd.append(fit.result_.verification["verdict"][:4])
        print(f"{j['case']:22s} {r.log_likelihood:15.8f} {ll:15.8f} "
              f"{r.log_likelihood - ll:9.1e} {np.max(np.abs(Th - np.column_stack(cols))):11.1e} "
              f"{r.verification['verdict'][:4]} / {','.join(verd)}  {np.max(np.abs(Th)):.3g}")
