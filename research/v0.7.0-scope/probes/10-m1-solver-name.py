"""M1c: what OptimizerConfig(solver=<anything>) does today."""
import warnings

import numpy as np
from mltpy import BernsteinBasis, ConditionalTransformationModel, InteractionBasis, OneHotBasis, OptimizerConfig, BoxCox
from mltpy import _attempt
from scipy import optimize as so

rng = np.random.default_rng(0)
x = rng.uniform(size=200); y = x + rng.normal(size=200)
g = (x > 0.5).astype(float)
calls = []
real_min, real_aug = _attempt.minimize, _attempt.auglag_minimize if hasattr(_attempt, "auglag_minimize") else None
def spy(*a, **k):
    calls.append(k.get("method")); return real_min(*a, **k)
for path in ("shift", "interaction"):
    for name in ("slsqp", "SLSQP", "trust-constr", "auglag", "AUGLAG", "nonsense", None):
        calls.clear()
        try:
          with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            cfg = OptimizerConfig(solver=name, random_state=0)
            with _attempt.using_solvers(_attempt.Solvers(minimize=spy, auglag=_attempt.solvers_in_use().auglag)):
                if path == "shift":
                    m = ConditionalTransformationModel(BernsteinBasis(6, (y.min() - .1, y.max() + .1)), optimizer_config=cfg).fit(y, X=x[:, None])
                else:
                    m = ConditionalTransformationModel(InteractionBasis(BernsteinBasis(6, (y.min() - .1, y.max() + .1)), OneHotBasis(2)), optimizer_config=cfg).fit(y, X=g)
            r = m.result_
            print(f"{path:11s} solver={name!r:15} result.solver={r.solver!r:15} scipy methods={sorted(set(map(str, calls)))} n_iter={r.n_iter} "
                  f"verdict={r.verification['verdict']} converged={r.converged} ll={r.log_likelihood:.8f} msg={r.solver_message[:70]!r}")
            print('            warnings:', sorted({str(i.message)[:90] for i in w}) or 'none')
        except Exception as e:
            print(f"{path:11s} solver={name!r:15} {type(e).__name__}: {str(e)[:150]}")
