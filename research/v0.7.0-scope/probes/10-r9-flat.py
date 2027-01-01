"""R9 (e): report 09's flat-direction point x_sc_oh6_order10 (data recipe copied from 09-corpus.py),
and bsbs-like slsqp cases, judged by my own numpy likelihood and my own first-order residual."""
import warnings

import numpy as np
from scipy.optimize import nnls
from scipy.stats import logistic

from mltpy import BernsteinBasis, ConditionalTransformationModel as CTM, InteractionBasis, OneHotBasis, OptimizerConfig

warnings.simplefilter("ignore")


def own(th, A, dA, z):
    """logistic, h = exp(z g / 2) * A theta; returns log-likelihood and gradient (hand-derived)."""
    t, g = th[:-1], th[-1]; s = np.exp(.5 * z * g); h0, hp = A @ t, dA @ t; h = s * h0
    ll = np.sum(-h - 2 * np.logaddexp(0, -h) + .5 * z * g + np.log(hp)); psi = -np.tanh(h / 2)
    return ll, np.r_[A.T @ (psi * s) + dA.T @ (1 / hp), np.sum(.5 * z * (psi * h + 1))]


for seed in (3, 4):
    r = np.random.default_rng([91, 4, seed]); g = r.integers(0, 6, 240).astype(float); z = r.standard_normal(240)
    y = 0.5 * g + np.exp(0.5 * z) * r.logistic(size=240); p = np.ptp(y) * .02; sup = (y.min() - p, y.max() + p)
    yb = BernsteinBasis(10, sup); ib = InteractionBasis(yb, OneHotBasis(6)); Z = np.eye(6)[g.astype(int)]
    B, dB = yb.evaluate_with_derivative(y); K = lambda M: np.einsum("ij,ik->ijk", M, Z).reshape(240, -1); A, dA = K(B), K(dB)
    D = np.c_[np.kron(np.diff(np.eye(11), axis=0), np.eye(6)), np.zeros(60)]; F = {}
    for s in ("auglag", "slsqp", "trust-constr"):
        F[s] = CTM(ib, base_distribution="logistic", scaling=z[:, None], optimizer_config=OptimizerConfig(solver=s, random_state=0)).fit(y, X=g)
    best = max(own(m.result_.theta, A, dA, z)[0] for m in F.values()); ref = max(F.values(), key=lambda m: own(m.result_.theta, A, dA, z)[0])
    print(f"seed {seed}: strata sizes {np.bincount(g.astype(int))}, 67 coefficients for 240 rows")
    for s, m in F.items():
        th = m.result_.theta; ll, gr = own(th, A, dA, z); slack = D @ th; act = slack < 1e-7
        mu, _ = nnls(D[act].T, -gr / 240); res = np.abs(-gr / 240 - D[act].T @ mu).max()
        H = m.hessian_; V = np.linalg.svd(D[act])[2][int(act.sum()):].T if act.any() else np.eye(67); Hz = V.T @ H @ V; gz = V.T @ gr; ev = np.linalg.eigvalsh(Hz)
        dec = .5 * gz @ np.linalg.pinv(Hz, rcond=1e-13) @ gz
        grid = np.linspace(*np.quantile(y, (.02, .98)), 80); G = yb.evaluate(grid); dc = np.abs(logistic.cdf(G @ th[:-1].reshape(11, 6)) - logistic.cdf(G @ ref.result_.theta[:-1].reshape(11, 6))).max(0)
        print(f"   {s:13s} {m.result_.verification['verdict']:9s} own ll {ll:.6f} (lib {m.result_.log_likelihood:.6f}) short by {best - ll:.4f} | own KKT residual {res:.1e}, active {act.sum()} | "
              f"reduced Hessian eigenvalues {ev.min():.1e} .. {ev.max():.1e} | predicted gain {dec:.3f} | gamma {th[-1]:.4f} | max CDF difference per stratum {np.round(dc, 4)}")
