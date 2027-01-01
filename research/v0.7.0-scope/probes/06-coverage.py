"""Coverage of pointwise and sup-t bands in a two-group interaction CTM, for h(y|g) and
for the contrast h(y|1) - h(y|0).  Truth: an order-6 Bernstein CTM with known coefficients."""
from p06_common import *
R = int(sys.argv[1])
S = (-6.0, 8.0); P = 6
rng = np.random.default_rng(5)
g0 = rng.integers(0, 2, 8000); y0 = np.where(g0 == 1, 1.0 + 1.6 * rng.normal(size=8000), rng.gamma(4.0, 0.5, 8000) - 2)
mk = lambda: CTM(InteractionBasis(BernsteinBasis(P, S), OneHotBasis(2)))
truth = mk().fit(y0, g0.astype(float))
grid = np.linspace(*np.quantile(y0, [.05, .95]), 20); ib = truth.basis
A = {j: np.asarray(ib.evaluate(grid, np.full(20, float(j)))) for j in (0, 1)}
Ks = {"h(y|0)": A[0], "h(y|1)": A[1], "contrast": A[1] - A[0]}
print("truth: min coefficient step per group", np.diff(truth.Theta_, axis=0).min(0))
for n in (100, 400, 1600):
    hit = {k: [] for k in Ks}; crit = []; bind = 0; refused = 0
    for r in range(R):
        g = np.tile([0.0, 1.0], n // 2); y = truth.simulate(n, g, random_state=rng)
        m = mk().fit(y, g)
        try: V = m.vcov()
        except RuntimeError: refused += 1; continue
        bind += np.diff(m.Theta_, axis=0).min() < 1e-8
        w, Q = np.linalg.eigh(V); L = Q * np.sqrt(np.clip(w, 0, None)); Z = rng.normal(size=(4000, len(w))) @ L.T
        for k, K in Ks.items():
            se = np.sqrt(np.einsum("ij,jk,ik->i", K, V, K)); t = np.abs(K @ (m.theta_ - truth.theta_)) / se
            c = np.quantile((np.abs(Z @ K.T) / se).max(1), .95)
            hit[k].append([np.mean(t < 1.96), np.all(t < 1.96), np.all(t < c)]); crit.append(c)
    print(f"n={n} R={R} refused={refused} fits with a binding step={bind/(R-refused):.2f} mean critical value={np.mean(crit):.3f}")
    for k, v in hit.items():
        a = np.mean(v, 0); print(f"   {k:9s} pointwise {a[0]:.3f} | pointwise band covers the whole curve {a[1]:.3f} | sup-t band covers the whole curve {a[2]:.3f}")
