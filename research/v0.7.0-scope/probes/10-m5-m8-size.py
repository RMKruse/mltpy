"""M5 and M8: size at nominal 5 % of two tests of "shift effect only" against the interaction
bs(order) x bs(1), on my own design: x ~ U(0, 1), h(y|x) = h0(y) + beta x exactly.

  LR    anova-type statistic, chi2(order)
  Rao   score of the interaction model at the shift fit, chi2(order)
  Rao*  the same on the null space of the shift fit's binding rows (each row in both columns),
        chi2(order - number of binding rows); p = 1 when nothing is left
Design "lin": h0 linear (inside every order's span), support = data range +- 0.1.
Design "grp": as "lin" with two equal groups and a one-hot x-basis (report 03's kind of design, my own code and seed).
Design "cur": h0 an order-6 Bernstein polynomial on a fixed support, used with order 6 only.
Usage: 10-m5-m8-size.py <design> <order> <n> <reps> <seed>
"""
import sys
import warnings

import numpy as np
from scipy.stats import chi2

from mltpy import BernsteinBasis, ConditionalTransformationModel as CTM, InteractionBasis, OneHotBasis, OptimizerConfig, hessian, score_matrix

warnings.simplefilter("ignore")
design, M, n, reps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
cfg = OptimizerConfig(random_state=0)
rng = np.random.default_rng(seed)
C = np.array([-5.0, -3.2, -1.8, -0.4, 0.9, 2.6, 6.0]); SUP = (0.0, 1.0)
grid = np.linspace(0, 1, 20001); H0 = BernsteinBasis(6, SUP).evaluate(grid) @ C
rows = []
for _ in range(reps):
    x = rng.uniform(size=n) if design != "grp" else np.arange(n) % 2.0; e = rng.logistic(size=n)
    if design in ("lin", "grp"):
        y = -1.0 * x + e; sup = (y.min() - 0.1, y.max() + 0.1)
    else:
        y = np.interp(e - 1.0 * x, H0, grid); sup = SUP; y = np.clip(y, 1e-6, 1 - 1e-6)
    yb = BernsteinBasis(M, sup); ib = InteractionBasis(yb, BernsteinBasis(1, (0.0, 1.0)) if design != "grp" else OneHotBasis(2))
    m0 = CTM(yb, base_distribution="logistic", optimizer_config=cfg).fit(y, X=x[:, None])
    m1 = CTM(ib, base_distribution="logistic", optimizer_config=cfg).fit(y, X=x)
    lr = 2 * (m1.result_.log_likelihood - m0.result_.log_likelihood)
    t, b = m0.theta_[:-1], m0.theta_[-1]; th = np.column_stack([t, t + b]).ravel()
    U = score_matrix(th, ib, y, x, base_distribution="logistic").sum(0); H = hessian(th, ib, y, x, base_distribution="logistic")
    rao = U @ np.linalg.solve(H, U)
    act = np.flatnonzero(np.diff(t) < 1e-6); D = np.kron(np.diff(np.eye(M + 1), axis=0), np.eye(2))
    act1 = int((np.diff(m1.Theta_, axis=0) < 1e-6).sum())
    if len(act):
        A = D[np.r_[2 * act, 2 * act + 1]]; Z = np.linalg.svd(A)[2][len(A):].T; u = Z.T @ U; raoz = u @ np.linalg.solve(Z.T @ H @ Z, u)
    else:
        raoz = rao
    df = M - len(act)
    rows.append((lr, rao, raoz, len(act), act1, chi2.sf(lr, M), chi2.sf(rao, M), chi2.sf(raoz, df) if df > 0 else 1.0,
                 m0.result_.converged and m1.result_.converged))
r = np.array(rows, float); free = r[:, 3] == 0
f = lambda v: f"{v.mean():.4f}+-{np.sqrt(v.mean() * (1 - v.mean()) / len(v)):.4f}" if len(v) else "none"
print(f"{design} order {M} n {n} reps {reps} seed {seed}: shift fits with a binding row {1 - free.mean():.3f}, interaction fits {np.mean(r[:, 4] > 0):.3f}, unverified {int((r[:, 8] == 0).sum())} | "
      f"LR {f(r[:, 5] < .05)} Rao {f(r[:, 6] < .05)} Rao* {f(r[:, 7] < .05)} | without binding rows in the shift fit ({int(free.sum())}): LR {f(r[free, 5] < .05)} Rao {f(r[free, 6] < .05)}"
      f" | mean LR {r[:, 0].mean():.2f} (df {M})", flush=True)
