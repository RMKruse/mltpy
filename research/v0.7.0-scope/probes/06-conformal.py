"""Split distributional conformal prediction (Chernozhukov et al. 2021, Algorithm 2) as a
wrapper around public mltpy calls, against its exact finite-sample law."""
import p06_common; p06_common.SUP = (-14.0, 18.0)
from p06_common import *
R, n, nc, nt, al = int(sys.argv[1]), 300, 199, 5000, 0.1
rng = np.random.default_rng(1)
def dcp(m, k, yc, xc, xt):
    """8 lines: calibrated central interval from predict()."""
    v = np.sort(np.abs(m.predict(yc, xarg(k, xc), what="distribution") - 0.5))
    j = int(np.ceil((1 - al) * (len(v) + 1)))
    q = v[j - 1]
    lo = m.predict(np.full(len(xt), max(0.5 - q, 1e-10)), xarg(k, xt), what="quantile")
    hi = m.predict(np.full(len(xt), min(0.5 + q, 1 - 1e-10)), xarg(k, xt), what="quantile")
    return lo, hi, q
res = {k: [] for k in ("interaction", "shift", "marginal")}
for r in range(R):
    x, y = dgp(n, rng); xc, yc = dgp(nc, rng); xt, yt = dgp(nt, rng)
    b = np.minimum((3 * xt).astype(int), 2)
    for k in res:
        m = fit(k, y, x, order=8 if k == "marginal" else 5)
        lo, hi, q = dcp(m, k, yc, xc, xt)
        cov = (yt >= lo) & (yt <= hi)
        lo0 = m.predict(np.full(nt, al / 2), xarg(k, xt), what="quantile")
        hi0 = m.predict(np.full(nt, 1 - al / 2), xarg(k, xt), what="quantile")
        cov0 = (yt >= lo0) & (yt <= hi0)
        res[k].append([cov.mean(), *[cov[b == j].mean() for j in range(3)], np.mean(hi - lo),
                       cov0.mean(), *[cov0[b == j].mean() for j in range(3)], np.mean(hi0 - lo0)])
j = int(np.ceil((1 - al) * (nc + 1)))
law = stats.beta(j, nc + 1 - j)
print(f"R={R}, n_train={n}, n_cal={nc}; exact law of coverage Beta({j},{nc+1-j}): mean {law.mean():.4f} sd {law.std():.4f}")
for k, v in res.items():
    v = np.array(v); mu = v.mean(0)
    # test-sample noise (nt=5000) adds sd 0.004 to the coverage; compare the mean and sd
    print(f"{k:12s} DCP  cov {mu[0]:.4f} (sd {v[:,0].std():.4f}) | x-thirds {mu[1]:.3f} {mu[2]:.3f} {mu[3]:.3f} | width {mu[4]:.2f}")
    print(f"{'':12s} raw  cov {mu[5]:.4f} (sd {v[:,5].std():.4f}) | x-thirds {mu[6]:.3f} {mu[7]:.3f} {mu[8]:.3f} | width {mu[9]:.2f}")
