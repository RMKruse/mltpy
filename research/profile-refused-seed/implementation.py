"""Profile every coefficient at the #240 exponential vertex witnesses (#266).

Usage: python implementation.py <out.json>

Fits the unscaled (``vcov()`` is R's ridge) and scaled (``vcov()`` refused)
witnesses on auglag, SLSQP and trust-constr with ``random_state=0``, then
records ``vcov()``'s status, ``confint(type="profile")`` for every
coefficient, the number of pinned refits, the wall time and every warning.
Run once on the code before #266 and once after, then ``compare.py``.
"""

import json
import sys
import time
import warnings

import numpy as np

from mltpy import MLT
from mltpy.optimizer import OptimizerConfig

N = 1000


def fit(scaled: bool, solver: str) -> MLT:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(N, 2))
    Xs = rng.normal(size=(N, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MLT(
            order=6,
            support=(0.0, float(y.max()) * 1.01),
            base_distribution="exponential",
            scaling=Xs if scaled else None,
            optimizer_config=OptimizerConfig(solver=solver, random_state=0),
        ).fit(y, X, offset=np.full(N, 0.2))


recs = []
for scaled in (False, True):
    for solver in ("auglag", "slsqp", "trust-constr"):
        m = fit(scaled, solver)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m.vcov()
                vstat = "ok"
            except RuntimeError as e:
                vstat = "refused: " + str(e)[:80]
        vw = [str(x.message)[:60] for x in w]
        calls = [0]
        inner = m._profile_loglik_at

        def counted(j, v, _inner=inner):
            calls[0] += 1
            return _inner(j, v)

        m._profile_loglik_at = counted
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                ci = m.confint(type="profile").tolist()
                err = None
            except RuntimeError as e:
                ci, err = None, str(e)[:200]
        rec = dict(
            scaled=scaled,
            solver=solver,
            verdict=m.result_.verification["verdict"],
            theta=m.theta_.tolist(),
            fixed=None if m._fixed_idx_ is None else m._fixed_idx_.tolist(),
            vcov=vstat,
            vcov_warnings=vw,
            ci=ci,
            error=err,
            refits=calls[0],
            seconds=round(time.perf_counter() - t0, 1),
            profile_warnings=[str(x.message)[:120] for x in w],
        )
        print(json.dumps(rec), flush=True)
        recs.append(rec)

with open(sys.argv[1], "w") as fh:
    json.dump(recs, fh, indent=1)
