"""R9: R's fits against mltpy's point on my nine designs.
Usage: 10-r9-compare.py <dir> ; writes <dir>/theta_mltpy.csv for the R referee (10-r9-referee.R)."""
import csv
import pathlib
import sys
import warnings

import numpy as np
from scipy.optimize import nnls
from scipy.stats import norm

from mltpy import BernsteinBasis, ConditionalTransformationModel, InteractionBasis, OneHotBasis, OptimizerConfig, log_likelihood

W = pathlib.Path(sys.argv[1]); DIST = dict(Normal="normal", Logistic="logistic", MinExtrVal="min_extreme_value")
rd = lambda f: list(csv.DictReader(open(W / f)))
coef, score, fits = {}, {}, {}
for tag in ("v18", "v19"):
    for r in rd(f"fits_{tag}.csv"): fits[r["name"], r["fit"]] = r
    for r in rd(f"coef_{tag}.csv"):
        coef.setdefault((r["name"], r["fit"]), []).append(float(r["theta"])); score.setdefault((r["name"], r["fit"]), []).append(float(r["nscore"]))


def kkt(g, D, th, tau):
    """min over mu >= 0 on rows with slack <= tau of |g - D'mu|_inf (g = negative score / n)."""
    act = D @ th <= tau
    r = g.copy()
    if act.any():
        mu, _ = nnls(D[act].T, g); r = g - D[act].T @ mu
    return np.abs(r).max(), int(act.sum())


def null_cov(H, A):
    if not len(A): return np.linalg.inv(H)
    u, s, vt = np.linalg.svd(A); Z = vt[int((s > 1e-10 * s[0]).sum()):].T
    return Z @ np.linalg.solve(Z.T @ H @ Z, Z.T)


mine, summary = [], []
for d in rd("designs.csv"):
    name = d["name"]; a = rd(name + ".csv"); y = np.array([float(r["y"]) for r in a]); x = np.array([float(r["x"]) for r in a]); n = len(y)
    M, sup = int(d["My"]), (float(d["a"]), float(d["b"])); dist = DIST[d["dist"]]
    onehot = d["Mx"] == "NA"; xb = OneHotBasis(int(x.max()) + 1) if onehot else BernsteinBasis(int(d["Mx"]), (float(d["xa"]), float(d["xb"])))
    b = InteractionBasis(BernsteinBasis(M, sup), xb); q = int(x.max()) + 1 if onehot else int(d["Mx"]) + 1
    F = {}
    for s in ("auglag", "slsqp", "trust-constr"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F[s] = ConditionalTransformationModel(b, base_distribution=dist, optimizer_config=OptimizerConfig(solver=s, random_state=0)).fit(y, X=x)
    m = F["auglag"]; th = m.theta_; D = np.kron(np.diff(np.eye(M + 1), axis=0), np.eye(q)); ll = m.result_.log_likelihood
    perm = np.arange((M + 1) * q).reshape(q, M + 1).T.ravel()  # R's order -> vec_C(Theta)
    mine += [(name, j, repr(float(v))) for j, v in enumerate(th[np.argsort(perm)])]
    g0 = -m.estfun().sum(0) / n if np.abs((-m.estfun()).sum(0)).max() < np.inf else None
    act = D @ th < 1e-7; V = null_cov(m.hessian_, D[act])
    print(f"\n{name}: n {n}, p {len(th)}, {act.sum()} of {len(D)} rows active | mltpy auglag {m.result_.verification['verdict']} ll {ll:.6f} (slsqp {F['slsqp'].result_.log_likelihood - ll:+.1e}, trust-constr {F['trust-constr'].result_.log_likelihood - ll:+.1e}); own KKT residual {kkt(g0, D, th, 1e-7)[0]:.1e}")
    grid = np.linspace(*np.quantile(y, (.01, .99)), 60); xs = np.arange(q, dtype=float) if onehot else np.quantile(x, (.1, .5, .9))
    BY = BernsteinBasis(M, sup).evaluate(grid); BX = np.eye(q) if onehot else xb.evaluate(xs)
    K = np.stack([np.kron(BY[i], BX[k]) for k in range(len(xs)) for i in range(len(grid))]); se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", K, V, K), 0))
    from scipy.stats import gumbel_l, logistic
    pd = dict(normal=norm, logistic=logistic, min_extreme_value=gumbel_l)[dist]
    fine = np.linspace(*sup, 20001); BF = BernsteinBasis(M, sup).evaluate(fine)
    Q = lambda t, pr: np.array([np.interp(pd.ppf(pr), np.maximum.accumulate(BF @ (t.reshape(M + 1, q) @ v)), fine) for v in BX])
    hdr = f"   {'fit':26s} {'gap nats':>10s} conv {'KKT 1e-7':>9s} {'1e-4':>8s} {'1e-2':>8s} {'decr.':>8s} | {'dtheta/SE':>9s} {'dh/SE':>6s} {'dCDF':>7s} {'dq50/sd':>8s} {'dq90/sd':>8s} {'CI shift':>8s}  inner hits maxit"
    print(hdr)
    for (nm, fit), t in coef.items():
        if nm != name: continue
        r = fits[nm, fit]; t = np.array(t)[perm]; g = np.array(score[nm, fit])[perm] / n
        gap = ll - float(r["ll"]); own = float(log_likelihood(t, b, y, X=x, base_distribution=dist)) if np.isfinite(float(r["ll"])) else np.nan
        assert not np.isfinite(own) or abs(own - float(r["ll"])) < 1e-6 * abs(own), (own, r["ll"])
        k = [kkt(g, D, t, tau)[0] for tau in (1e-7, 1e-4, 1e-2)]
        nz = D[D @ t <= 1e-4]; Vt = null_cov(m.hessian_, nz); dec = 0.5 * n * n * g @ Vt @ g
        dh = np.abs(K @ (t - th)); dc = np.abs(pd.cdf(K @ t) - pd.cdf(K @ th)).max(); big = se > 1e-6 * np.median(se)
        sdj = np.sqrt(np.diag(np.linalg.pinv(m.hessian_))); dq = [np.abs(Q(t, pr) - Q(th, pr)).max() / y.std() for pr in (.5, .9)]
        # one Wald interval: h(median y | middle x); shift of its centre in units of its length
        i0 = len(grid) // 2 + len(grid) * (len(xs) // 2); ci = dh[i0] / (2 * 1.96 * se[i0]) if se[i0] > 0 else np.nan
        e = (np.abs(t - th) / sdj).max()
        print(f"   {fit:26s} {gap:10.2e} {r['conv']:>4s} {k[0]:9.1e} {k[1]:8.1e} {k[2]:8.1e} {dec:8.1e} | {e:9.2g} {np.max(dh[big] / se[big]):6.2f} {dc:7.4f} {dq[0]:8.1e} {dq[1]:8.1e} {ci:8.3f}  {r['inner1']}/{r['inner']} {r['warn'][:60]}")
        summary.append((name, fit, gap))
with open(W / "theta_mltpy.csv", "w") as f:
    f.write("name,j,theta\n"); f.writelines(",".join(map(str, r)) + "\n" for r in mine)
print("\nGap by fit: designs more than 1e-3 / 1e-2 / 0.1 nats short, largest")
for fit in dict.fromkeys(s[1] for s in summary):
    v = np.array([s[2] for s in summary if s[1] == fit]); v[~np.isfinite(v)] = np.inf
    print(f"   {fit:26s} {len(v)} fits: {(v > 1e-3).sum()} / {(v > 1e-2).sum()} / {(v > .1).sum()}, max {v.max():.3g}, min {v.min():.1e}")
