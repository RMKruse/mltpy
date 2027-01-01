"""M1c continued: above 1000 rows the SLSQP refinement is skipped, so nothing repairs 'SLSQP'."""
import warnings
import numpy as np
from mltpy import BernsteinBasis, ConditionalTransformationModel, OptimizerConfig
for seed in range(4):
    rng = np.random.default_rng(seed); n = 1500
    x = rng.uniform(size=n); y = x + rng.gumbel(size=n)
    for name in ("slsqp", "SLSQP", "COBYLA"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = ConditionalTransformationModel(BernsteinBasis(6, (y.min() - .1, y.max() + .1)),
                optimizer_config=OptimizerConfig(solver=name, random_state=0)).fit(y, X=x[:, None])
        r = m.result_
        print(f"seed {seed} {name:7s} verdict={r.verification['verdict']:12s} ll={r.log_likelihood:.8f} warnings={sorted({type(i.message).__name__ + ': ' + str(i.message)[:60] for i in w})}")
