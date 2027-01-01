"""Quantile bands by inverting a simultaneous band for h (Chernozhukov, Fernandez-Val, Melly &
Wuethrich 2020, Theorems 1 and 2), two-group interaction CTM.  Q-band at p: [U^-1(z_p), L^-1(z_p)]."""
from p06_common import *
R, n = int(sys.argv[1]), int(sys.argv[2])
S = (-6.0, 8.0); P = 6; rng = np.random.default_rng(7)
g0 = rng.integers(0, 2, 8000); y0 = np.where(g0 == 1, 1.0 + 1.6 * rng.normal(size=8000), rng.gamma(4.0, 0.5, 8000) - 2)
mk = lambda: CTM(InteractionBasis(BernsteinBasis(P, S), OneHotBasis(2)))
truth = mk().fit(y0, g0.astype(float)); ib = truth.basis
G = 400; lo, hi = np.quantile(y0, [.01, .99]); grid = np.linspace(lo, hi, G); p = np.linspace(.1, .9, 33); zp = stats.norm.ppf(p)
A = [np.asarray(ib.evaluate(grid, np.full(G, float(j)))) for j in (0, 1)]
K = np.vstack(A)                                            # one band over both groups at once
Q0 = [truth.predict(p, np.full(len(p), float(j)), what="quantile") for j in (0, 1)]
def inv(curve, z):                                          # first grid point with curve >= z; +-inf outside
    i = np.searchsorted(curve, z, side="left"); return np.where(i == 0, -np.inf, np.where(i == G, np.inf, grid[np.minimum(i, G - 1)]))
res = []; t0 = time.perf_counter()
for r in range(R):
    g = np.tile([0.0, 1.0], n // 2); y = truth.simulate(n, g, random_state=rng); m = mk().fit(y, g); V = m.vcov()
    w, E = np.linalg.eigh(V); L = E * np.sqrt(np.clip(w, 0, None)); Z = rng.normal(size=(4000, len(w))) @ L.T
    se = np.sqrt(np.einsum("ij,jk,ik->i", K, V, K)); c = np.quantile((np.abs(Z @ K.T) / se).max(1), .95)
    h = K @ m.theta_; ht = K @ truth.theta_
    fcov = np.all(np.abs(h - ht) <= c * se); qcov = True; ql = []; qu = []
    for j in (0, 1):
        s = slice(j * G, (j + 1) * G); up = np.minimum.accumulate((h + c * se)[s][::-1])[::-1]; dn = np.maximum.accumulate((h - c * se)[s])  # h is monotone: tightens, never loses coverage
        a, b = inv(up, zp), inv(dn, zp); step = grid[1] - grid[0]; a = a - step                 # outward rounding to the grid
        ql.append(a); qu.append(b); qcov &= np.all((Q0[j] >= a) & (Q0[j] <= b))
    d0 = Q0[1] - Q0[0]; ecov = np.all((d0 >= ql[1] - qu[0]) & (d0 <= qu[1] - ql[0]))
    res.append([fcov, qcov, ecov, c, np.mean(np.isfinite(qu[0] + ql[0]))])
a = np.mean(res, 0)
print(f"R={R} n={n}: band for h covers {a[0]:.3f}; inverted Q-band covers {a[1]:.3f}; quantile-effect band covers {a[2]:.3f}; critical value {a[3]:.3f}; finite share {a[4]:.3f}; {(time.perf_counter()-t0)/R*1e3:.0f} ms each")
print("replicates where h is covered and Q is not:", sum(1 for x in res if x[0] and not x[1]))
