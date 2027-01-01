"""Control for 06-coverage.py: truth in the interior (h linear in y, every coefficient step positive)."""
from p06_common import *
R = int(sys.argv[1]); S = (-6.0, 8.0); P = 6
mu, sd = np.array([0.0, 1.0]), np.array([1.0, 1.4])
Th = (np.linspace(*S, P + 1)[:, None] - mu) / sd                 # exact Bernstein coefficients of (y - mu)/sd
rng = np.random.default_rng(6)
mk = lambda: CTM(InteractionBasis(BernsteinBasis(P, S), OneHotBasis(2)))
grid = np.linspace(-1.5, 3.0, 20); ib = mk().basis
A = {j: np.asarray(ib.evaluate(grid, np.full(20, float(j)))) for j in (0, 1)}
assert np.allclose(A[1] @ Th.ravel(), (grid - mu[1]) / sd[1])
Ks = {"h(y|0)": A[0], "h(y|1)": A[1], "contrast": A[1] - A[0]}
for n in (100, 400, 1600):
    hit = {k: [] for k in Ks}; bind = refused = 0
    for r in range(R):
        g = np.tile([0.0, 1.0], n // 2); gi = g.astype(int)
        y = np.clip(rng.normal(mu[gi], sd[gi]), S[0] + 1e-6, S[1] - 1e-6); m = mk().fit(y, g)
        try: V = m.vcov()
        except RuntimeError: refused += 1; continue
        bind += np.diff(m.Theta_, axis=0).min() < 1e-8
        w, Q = np.linalg.eigh(V); L = Q * np.sqrt(np.clip(w, 0, None)); Z = rng.normal(size=(4000, len(w))) @ L.T
        for k, K in Ks.items():
            se = np.sqrt(np.einsum("ij,jk,ik->i", K, V, K)); t = np.abs(K @ (m.theta_ - Th.ravel())) / se
            c = np.quantile((np.abs(Z @ K.T) / se).max(1), .95); hit[k].append([np.mean(t < 1.96), np.all(t < 1.96), np.all(t < c)])
    print(f"n={n} R={R} refused={refused} fits with a binding step={bind/(R-refused):.2f}")
    for k, v in hit.items():
        a = np.mean(v, 0); print(f"   {k:9s} pointwise {a[0]:.3f} | pointwise band covers the whole curve {a[1]:.3f} | sup-t band covers the whole curve {a[2]:.3f}")
