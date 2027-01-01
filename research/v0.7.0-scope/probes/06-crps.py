"""CRPS of a CTM by Gauss-Legendre quadrature over the support, against (a) the Gaussian closed
form (Gneiting & Raftery 2007, below eq. 21) and (b) the sample form (eq. 21)."""
from p06_common import *
def crps(m, y, x=None, G=200):
    a, b = SUP
    t, w = np.polynomial.legendre.leggauss(G)
    out = np.empty(len(y))
    for i, yi in enumerate(y):
        s = 0.0
        for lo, hi, below in ((a, yi, True), (yi, b, False)):
            z = 0.5 * (hi - lo) * t + 0.5 * (hi + lo)
            F = m.predict(z, None if x is None else np.array([x[i]]), what="distribution" if below else "survivor")
            s += 0.5 * (hi - lo) * np.dot(w, F**2)
        out[i] = s
    return out
rng = np.random.default_rng(0)
y = rng.normal(2, 1.1, 400)
m = CTM(BernsteinBasis(1, SUP)).fit(y)           # order 1 + normal base = N(mu, s^2) exactly
h = m.predict(np.array([0.0, 1.0]), what="trafo"); s = 1 / (h[1] - h[0]); mu = -h[0] * s
z = (y[:50] - mu) / s
ref = s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))
t = time.perf_counter(); c = crps(m, y[:50]); dt = time.perf_counter() - t
print("Gaussian closed form: max abs diff", np.abs(c - ref).max(), f"{dt/50*1e3:.2f} ms per observation")
F = m.predict(np.array(SUP), what="distribution"); print("mass outside the support", F[0], 1 - F[1])
x, yy = dgp(500, rng); mi = fit("interaction", yy, x)
c = crps(mi, yy[:20], x[:20]); d = []
for i in range(20):
    S = mi.simulate(100000, np.full(100000, x[i]), random_state=i); S.sort(); N = len(S)
    gini = 2 * np.sum((2 * np.arange(1, N + 1) - N - 1) * S) / N**2 / 2     # E|X-X'|/2
    d.append(np.mean(np.abs(S - yy[i])) - gini)
print("interaction CTM vs 1e5 simulated draws: max abs diff", np.abs(c - d).max())
Fa = mi.predict(np.full(5, SUP[0]), np.linspace(0, 1, 5), what="distribution"); Sb = mi.predict(np.full(5, SUP[1]), np.linspace(0, 1, 5), what="survivor")
print("interaction CTM: F(a|x)", Fa, "S(b|x)", Sb)
# tight support, the package habit of support = range(y)
lo, hi = yy.min(), yy.max()
mt = CTM(InteractionBasis(BernsteinBasis(5, (lo, hi)), BernsteinBasis(2, (0., 1.)))).fit(yy, x)
print("support = range(y): F(a|x)", mt.predict(np.full(3, lo), np.array([0, .5, 1.]), what="distribution"), "S(b|x)", mt.predict(np.full(3, hi), np.array([0, .5, 1.]), what="survivor"))
