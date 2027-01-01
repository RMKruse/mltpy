"""M4: the same Aareg models through mltpy's public API (InteractionBasis, exponential base)."""
import csv
import sys
import warnings

import numpy as np

from mltpy import BernsteinBasis, ConditionalTransformationModel as CTM, InteractionBasis, OneHotBasis, OptimizerConfig, log_likelihood

W = sys.argv[1]; R = lambda f: list(csv.DictReader(open(f"{W}/{f}")))
d = R("m4_data.csv"); col = lambda k: np.array([float(r[k]) for r in d]); s = R("m4_sup.csv"); ll = [float(v) for v in open(f"{W}/m4_ll.txt")]; cf = np.array([float(v) for v in open(f"{W}/m4_coef.txt")])
x, g, t, u = col("x"), col("g"), col("t"), col("s"); S1, S2 = (0.0, float(s[1]["a"])), (0.0, float(s[1]["b"])); xs = (x.min(), x.max())
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    for lab, y, X, sup, xb, r, c in (("t | x", t, x, S1, BernsteinBasis(1, xs), ll[0], cf[:10]), ("s | 0 + g", u, g, S2, OneHotBasis(2), ll[1], cf[10:])):
        ib = InteractionBasis(BernsteinBasis(4, sup), xb)
        for sv in ("auglag", "trust-constr", "slsqp"):
            m = CTM(ib, base_distribution="exponential", optimizer_config=OptimizerConfig(solver=sv, random_state=0)).fit(y, X=X)
            print(f"{lab:10s} {sv:13s} {m.result_.verification['verdict']} logLik {m.result_.log_likelihood:.9f}, R {r:.9f}, mltpy - R {m.result_.log_likelihood - r:+.2e}; Theta[0] {m.Theta_[0]}; free params {m.n_free_params_} (R's df pins Bs1)")
        C = c.reshape(2, 5)  # R: response index fastest; for ~x: intercept curve, slope curve
        Th = np.column_stack([C[0] + C[1] * xs[0], C[0] + C[1] * xs[1]]) if xb.__class__ is BernsteinBasis else C.T
        try: print(f"{'':10s} mltpy log-likelihood at R's coefficients: {log_likelihood(Th.ravel(), ib, y, X=X, base_distribution='exponential'):.9f}")
        except Exception as e: print(f"{'':10s} at R's coefficients: {type(e).__name__}: {str(e)[:140]}")
        if lab == "t | x":
            H = R("m4_H.csv"); m = CTM(ib, base_distribution="exponential", optimizer_config=OptimizerConfig(random_state=0)).fit(y, X=X); q = np.array([float(h["q"]) for h in H])
            for j, v in enumerate((1.2, 2.0, 2.8)):
                mine = m.predict(q, what="cumhazard", X_new=np.full(len(q), v)); th = np.array([float(h[f"X{j + 1}"]) for h in H])
                print(f"{'':10s} x = {v:.3f}: max |H mltpy - H R| {np.abs(mine - th).max():.1e}, truth at the last time {(.2 + .3 * v) * q[-1] + .1 * q[-1]**2:.3f}, fit {mine[-1]:.3f}")
print("warnings:", sorted({str(i.message)[:80] for i in w}))
