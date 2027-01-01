"""M1, part 2: attacks on the existence LP, with mltpy's verdict at HEAD next to it.

Each case: the LP verdict (scale: summed improvement), then for auglag, trust-constr and
slsqp: gate verdict, log-likelihood, largest |theta|, warnings (ConvergenceWarning etc.).
"""
import importlib.util
import pathlib
import warnings

import numpy as np

from mltpy import (BernsteinBasis, CensoredData, CensoringType, ConditionalTransformationModel,
                   InteractionBasis, OneHotBasis, OptimizerConfig, log_likelihood)

_s = importlib.util.spec_from_file_location("ex", pathlib.Path(__file__).with_name("10-m1-existence.py"))
ex = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ex)
EX, RI, LE, IN = 0, 1, 2, 3
CT = CensoringType


def cens(kind, lo, hi, **kw):
    kind, lo, hi = np.asarray(kind), np.asarray(lo, float), np.asarray(hi, float)
    return CensoredData(exact=np.where(kind == EX, lo, np.nan),
                        lower=np.where(kind == LE, -np.inf, lo),
                        upper=np.where(kind == RI, np.inf, np.where(kind == LE, lo, hi)), **kw)


def run(label, kind, lo, hi, M, sup, X=None, strata=None, dist="normal", weights=None, offset=None, scaling=None,
        lp=True, solvers=("auglag", "trust-constr", "slsqp"), **trunc):
    kind = np.asarray(kind)
    keep = np.ones(len(kind), bool) if weights is None else weights > 0
    sub = lambda a: None if a is None else np.asarray(a)[keep]
    Z = None if strata is None else np.eye(int(strata.max()) + 1)[strata.astype(int)]
    D = ex.Data(kind[keep], np.asarray(lo)[keep], np.asarray(hi)[keep], M, sup, sub(X), sub(Z))
    v, val = D.lp()
    print(f"\n{label}\n   LP: {v} (improvement {val:.2g})" + ("" if lp else "   [outside the LP's assumptions]"))
    ct = CT.NONE if (kind == EX).all() else CT.RIGHT if set(kind) <= {EX, RI} else CT.INTERVAL
    basis = BernsteinBasis(M, sup)
    for s in solvers:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                if strata is None:
                    m = ConditionalTransformationModel(basis, censoring=ct, base_distribution=dist, optimizer_config=OptimizerConfig(solver=s, random_state=0))
                    y = cens(kind, lo, hi, **trunc)
                    if ct is CT.NONE and not trunc:
                        y = np.asarray(lo, float)
                    XX = None if X is None else np.asarray(X, float).reshape(len(kind), -1)
                else:
                    m = ConditionalTransformationModel(InteractionBasis(basis, OneHotBasis(int(strata.max()) + 1)), base_distribution=dist, optimizer_config=OptimizerConfig(solver=s, random_state=0))
                    y, XX = np.asarray(lo, float), strata
                if scaling is not None:
                    m.scaling = None
                    m = type(m)(m.basis, censoring=ct, base_distribution=dist, scaling=scaling, optimizer_config=OptimizerConfig(solver=s, random_state=0))
                m.fit(y, X=XX, weights=weights, offset=offset)
                r = m.result_
                msg = sorted({type(i.message).__name__ for i in w}) or "none"
                print(f"   {s:12s} {r.verification['verdict']:12s} ll={r.log_likelihood:14.6f} max|theta|={np.abs(r.theta).max():9.3g} warnings: {msg}")
            except Exception as e:
                print(f"   {s:12s} {type(e).__name__}: {str(e)[:110]}")


def main():
    rng = np.random.default_rng(3)
    e = lambda y: (np.zeros(len(y), int), y, y)

    print("=== A. separation on the shift path")
    n = 80
    t = rng.exponential(1.0, n); c = rng.uniform(0.3, 2.5, n); x = (np.arange(n) % 2).astype(float)
    k = np.where((t <= c) & (x == 0), EX, RI); obs = np.minimum(t, c)
    run("Cox, no event in arm 1", k, obs, obs, 4, (0.0, 2.6), X=x, dist="min_extreme_value")
    k1 = k.copy(); k1[np.flatnonzero((x == 1) & (t <= c))[0]] = EX
    run("  the same with one event in arm 1", k1, obs, obs, 4, (0.0, 2.6), X=x, dist="min_extreme_value")
    xs = np.sort(rng.uniform(size=30))
    run("noise-free y = x (h = 0 everywhere is reachable)", *e(xs), 3, (-0.1, 1.1), X=xs)
    for eps in (1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        yy = xs + eps * rng.normal(size=30)
        run(f"  near-separation: y = x + {eps:g} * noise", *e(yy), 3, (-0.6, 1.6), X=xs, solvers=("auglag", "trust-constr"))

    print("\n=== B. ties and near-ties in a one-hot stratum")
    y0 = rng.normal(size=40)
    for d in (0.0, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1):
        y = np.r_[y0, 0.3, 0.3 + d]; s = np.r_[np.zeros(40), 1, 1]
        run(f"stratum 1 holds 0.3 and 0.3 + {d:g}", *e(y), 4, (-3.5, 3.5), strata=s, solvers=("auglag", "trust-constr"))
    y = np.r_[y0, 0.3, 0.3 + 1e-5]; run("  order 1, 0.3 and 0.3 + 1e-5", *e(y), 1, (-3.5, 3.5), strata=np.r_[np.zeros(40), 1, 1], solvers=("auglag",))

    print("\n=== C. weights and offsets")
    y = np.r_[y0, 0.3, 1.0]; s = np.r_[np.zeros(40), 1, 1]
    for w in (1.0, 1e-4, 1e-8, 0.0):
        run(f"second row of stratum 1 has weight {w:g}", *e(y), 4, (-3.5, 3.5), strata=s, weights=np.r_[np.ones(41), w], solvers=("auglag", "trust-constr"))
    run("Cox, no event in arm 1, offset 50 in arm 1", k, obs, obs, 4, (0.0, 2.6), X=x, dist="min_extreme_value", offset=50 * x, solvers=("auglag",))

    print("\n=== D. outside log-concavity: Cauchy (compare Copas 1975: ties of half the sample)")
    y = np.r_[np.zeros(6), 0.5, 1.0]
    run("Cauchy, order 1, six ties and two other values", *e(y), 1, (-1.0, 2.0), dist="cauchy", lp=False)
    b = BernsteinBasis(1, (-1.0, 2.0))
    print("   my check, h = s*y: ll(s) =", [round(float(log_likelihood(np.array([-q, 2 * q]), b, y, base_distribution="cauchy")), 2) for q in (1, 1e2, 1e4, 1e6)])
    run("  the same data, normal", *e(y), 1, (-1.0, 2.0), solvers=("auglag",))

    print("\n=== E. outside: left truncation at 0")
    rng = np.random.default_rng(8); y = rng.exponential(size=60)
    for lab, yy in (("exponential data", y), ("half-normal-like data", np.abs(rng.normal(size=60)))):
        run(f"normal, order 1, {lab}, all truncated at 0", *e(yy), 1, (0.0, yy.max() + .1), lp=False, trunc_lower=np.zeros(60))
        sd, mu = np.std(yy), np.mean(yy)
        print(f"   theory (truncated normal, order 1): an MLE exists iff s^2 < mean^2: s^2 = {sd**2:.3f}, mean^2 = {mu**2:.3f}")

    print("\n=== F. outside: scaling (one row in the scaled group; shift frees h)")
    y = np.r_[y0, 0.3]; g = np.r_[np.zeros(40), 1.0]
    run("shift + scale on the same dummy, one row with g = 1", *e(y), 4, (-3.5, 3.5), X=g, scaling=g[:, None], lp=False)
    run("scale only on the dummy, one row with g = 1", *e(y), 4, (-3.5, 3.5), scaling=g[:, None], lp=False)
    for d in (1e-6, 1e-2):
        y = np.r_[y0, 0.3, 0.3 + d]; g = np.r_[np.zeros(40), 1.0, 1.0]
        run(f"shift + scale, two rows with g = 1, distance {d:g}", *e(y), 4, (-3.5, 3.5), X=g, scaling=g[:, None], lp=False, solvers=("auglag", "trust-constr"))


if __name__ == "__main__":
    main()
