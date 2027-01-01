"""Size and power of calibration checks on a CTM fit. Truth = one fixed interaction CTM.

Checks: KS on the PIT, D-calibration (10-bin chi2, exact data), and two
covariate-aware statistics: the Rothe-Wied/Andrews-type Cramer-von Mises distance
between the empirical and the model-implied joint CDF of (Y, X), and the largest
KS distance of the PIT within thirds of x.  'naive' uses the textbook reference
law; 'boot' uses a parametric bootstrap with refit (one draw per replicate,
pooled: Giacomini, Politis & White 2013).
"""
from p06_common import *
from mltpy import InfeasibleParameterError
R = int(sys.argv[1]); n = int(sys.argv[2])
rng = np.random.default_rng(0)
x0, y0 = dgp(5000, rng)
truth = fit("interaction", y0, x0)

def cvm(m, k, y, x):
    n = len(y)
    F = np.empty((n, n))                      # F[i, j] = F(y_j | x_i)
    if k == "marginal":
        F[:] = m.predict(y, what="distribution")
    else:
        XX = np.repeat(x, n); YY = np.tile(y, n)
        F = m.predict(YY, xarg(k, XX), what="distribution").reshape(n, n)
    D = (y[:, None] <= y[None, :]).astype(float) - F
    I = (x[:, None] <= x[None, :]).astype(float)
    S = np.einsum("ij,ij->j", D, I) / np.sqrt(n)
    return np.mean(S**2)

def stat(m, k, y, x):
    u = m.predict(y, xarg(k, x), what="distribution")
    b = np.minimum((3 * x).astype(int), 2)
    cond = max(np.sqrt((b == j).sum()) * stats.kstest(u[b == j], "uniform").statistic for j in range(3))
    ks = stats.kstest(u, "uniform")
    c = np.bincount(np.minimum((10 * u).astype(int), 9), minlength=10)
    ch = stats.chisquare(c)
    return dict(ks=np.sqrt(len(u)) * ks.statistic, chi=ch.statistic, cvm=cvm(m, k, y, x), kscond=cond), ks.pvalue, ch.pvalue

out = {k: dict(obs=[], boot=[], pks=[], pchi=[], pks_out=[], pchi_out=[], ll=[]) for k in ("interaction", "shift", "marginal")}
t0 = time.perf_counter(); bad = 0
for r in range(R):
    x = rng.uniform(size=n); y = truth.simulate(n, x, random_state=rng)
    xt = rng.uniform(size=n); yt = truth.simulate(n, xt, random_state=rng)
    for k, o in out.items():
        m = fit(k, y, x, order=8 if k == "marginal" else 5)
        bad += not m.result_.converged
        s, pk, pc = stat(m, k, y, x)
        o["obs"].append(s); o["pks"].append(pk); o["pchi"].append(pc)
        _, pk, pc = stat(m, k, yt, xt); o["pks_out"].append(pk); o["pchi_out"].append(pc)
        try: o["ll"].append(m.score(yt, xarg(k, xt)) / n)
        except InfeasibleParameterError: o["ll"].append(np.nan)      # zero density at a test point
        ys = m.simulate(n, xarg(k, x), random_state=rng)
        mb = fit(k, ys, x, order=8 if k == "marginal" else 5)
        o["boot"].append(stat(mb, k, ys, x)[0])
print(f"R={R} n={n} time={time.perf_counter()-t0:.0f}s unconverged={bad}")
print(f"{'fitted':12s} {'KS naive':>9s} {'Dcal naive':>10s} | {'KS out':>7s} {'Dcal out':>8s} | {'KS boot':>8s} {'Dcal boot':>9s} {'CvM boot':>9s} {'KS|x boot':>9s} | median test log score")
for k, o in out.items():
    f = lambda a: np.mean(np.array(a) < 0.05)
    def bt(name):
        q = np.quantile([b[name] for b in o["boot"]], 0.95)
        return np.mean([s[name] > q for s in o["obs"]])
    print(f"{k:12s} {f(o['pks']):9.3f} {f(o['pchi']):10.3f} | {f(o['pks_out']):7.3f} {f(o['pchi_out']):8.3f} | {bt('ks'):8.3f} {bt('chi'):9.3f} {bt('cvm'):9.3f} {bt('kscond'):9.3f} | {np.nanmedian(o['ll']):.4f} (undefined in {np.isnan(o['ll']).mean():.3f})")
    print(f"{'':12s} median naive in-sample p: KS {np.median(o['pks']):.3f}, Dcal {np.median(o['pchi']):.3f}")
