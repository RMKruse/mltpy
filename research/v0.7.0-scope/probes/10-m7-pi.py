"""M7: PI = P(Y_r <= Y_n) = int F(h_r) f(h_n) h_n' dy. (1) my own evaluation at R's coefficients,
with linear extrapolation outside the support; (2) mltpy's fit through predict() only; (3) simulate()."""
import csv
import math
import sys
import warnings

import numpy as np
from scipy.stats import logistic, norm

from mltpy import BernsteinBasis, ConditionalTransformationModel as CTM, InteractionBasis, OneHotBasis, OptimizerConfig

warnings.simplefilter("ignore"); W = sys.argv[1]; R = lambda f: list(csv.DictReader(open(f"{W}/{f}")))
d = R("m7_data.csv"); y, x, g = (np.array([float(r[k]) for r in d]) for k in ("y", "x", "g")); a, b = (float(v) for v in open(f"{W}/m7_sup.txt"))
nd, wt = np.polynomial.legendre.leggauss(2000); M = 5


def bern(v):
    u = (np.clip(v, a, b) - a) / (b - a); f = lambda m: np.stack([math.comb(m, k) * u**k * (1 - u) ** (m - k) for k in range(m + 1)], 1)
    L = f(M - 1) * M / (b - a); D = np.zeros((len(v), M + 1)); D[:, 1:] += L; D[:, :-1] -= L
    return f(M) + D * (v - np.clip(v, a, b))[:, None], D


def pi_(tr, tn, F, lo, hi):
    s = 0.0
    for l, h in lo, hi:
        t = l + (h - l) / 2 * (1 + nd); B, D = bern(t); s += (h - l) / 2 * np.sum(wt * F.cdf(B @ tr) * F.pdf(B @ tn) * (D @ tn))
    return s


L = b - a
for k, F, dist, xb, X in (("oh", logistic, "logistic", OneHotBasis(2), g), ("lin", norm, "normal", BernsteinBasis(1, (x.min(), x.max())), x)):
    c = [r for r in R("m7_coef.csv") if r["model"] == k]; C = np.array([float(r["theta"]) for r in c]).reshape(2, M + 1)
    tr, tn = (C[0], C[1]) if k == "oh" else (C[0] + .1 * C[1], C[0] + .9 * C[1])
    full = pi_(tr, tn, F, (a - 3 * L, a), (a, b)) + pi_(tr, tn, F, (b, b + 1.5 * L), (b + 1.5 * L, b + 3 * L)); sup = pi_(tr, tn, F, (a, (a + b) / 2), ((a + b) / 2, b))
    print(f"{k}: at R's coefficients: mine {full:.12f}, R {float(c[0]['pi']):.12f}, diff {full - float(c[0]['pi']):.1e}; support only {sup:.12f}, R {float(c[0]['pis']):.12f}, diff {sup - float(c[0]['pis']):.1e}; mass left out {full - sup:.1e}")
    m = CTM(InteractionBasis(BernsteinBasis(M, (a, b)), xb), base_distribution=dist, optimizer_config=OptimizerConfig(random_state=0)).fit(y, X=X)
    r, n = (0.0, 1.0) if k == "oh" else (.1, .9); t = a + L / 2 * (1 + nd); p = lambda w, v: m.predict(t, what=w, X_new=np.full(len(t), v))
    val = L / 2 * np.sum(wt * p("distribution", r) * p("density", n)); rng = np.random.default_rng(0)
    print(f"   end to end, mltpy predict() on the support: {val:.9f} (logLik mltpy - R {m.result_.log_likelihood - float(c[0]['ll']):+.1e}); missing atom F_r(a) F_n(a) = {p('distribution', r)[0] * p('distribution', n)[0]:.1e}")
    yr, yn = y[g == 0], y[g == 1]
    if k == "oh": print(f"   Mann-Whitney estimate from the data: {np.mean(yr[:, None] <= yn[None, :]):.4f}")
    for what in ("distribution", "density"):
        try: print(f"   predict({what!r}) one unit beyond both ends: {m.predict(np.array([a - 1, b + 1]), what=what, X_new=np.array([n, n]))}")
        except Exception as e: print(f"   predict({what!r}) beyond the support: {type(e).__name__}: {str(e)[:110]}")
    fb, gb = (float(m.predict(np.array([b]), what="distribution", X_new=np.array([v]))[0]) for v in (r, n)); fa, ga = (float(m.predict(np.array([a]), what="distribution", X_new=np.array([v]))[0]) for v in (r, n))
    print(f"   tail mass of Y_n beyond the support {1 - gb:.2e}; PI lies in [{val + (1 - gb) * fb:.6f}, {val + (1 - gb) + ga * fa:.6f}] whatever the tails are")
