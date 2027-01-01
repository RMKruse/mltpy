"""Contrast band h(y|g=1) - h(y|g=0): mltpy fit + numpy sup-t; writes the data for R."""
from p06_common import *
out = sys.argv[1]
rng = np.random.default_rng(3); n = 400
g = rng.integers(0, 2, n); y = np.where(g == 1, 1.0 + 1.6 * rng.normal(size=n), rng.gamma(4.0, 0.5, n) - 2)
S = (-6.0, 8.0)
m = CTM(InteractionBasis(BernsteinBasis(6, S), OneHotBasis(2))).fit(y, g.astype(float))
grid = np.linspace(np.quantile(y, .05), np.quantile(y, .95), 20)
np.savetxt(out + "/data.txt", np.c_[y, g]); np.savetxt(out + "/grid.txt", grid)
ib = m.basis
A1 = np.asarray(ib.evaluate(grid, np.ones(20))); A0 = np.asarray(ib.evaluate(grid, np.zeros(20)))
K = A1 - A0; V = m.vcov(); est = K @ m.theta_; C = K @ V @ K.T; se = np.sqrt(np.diag(C))
w, Q = np.linalg.eigh(V); L = Q * np.sqrt(np.clip(w, 0, None))
t = time.perf_counter()
Z = np.abs((rng.normal(size=(200000, len(w))) @ L.T) @ K.T) / se
c = np.quantile(Z.max(1), 0.95); dt = time.perf_counter() - t
eff = np.linalg.matrix_rank(C / np.outer(se, se), tol=1e-10)
print("ll", m.score(y, g.astype(float)), "converged", m.result_.converged, "min step", np.diff(m.Theta_, axis=0).min())
print("sup-t critical value (2e5 draws, %.2f s): %.4f; pointwise 1.96, Bonferroni %.4f, rank %d of 20" % (dt, c, stats.norm.ppf(1 - .025 / 20), eff))
np.savetxt(out + "/mltpy.txt", np.c_[est, se])
np.savetxt(out + "/theta.txt", m.Theta_)      # rows: y coefficient, columns: g = 0, 1
