"""One design, one solver: every profile side today's way and with the retreat."""
import sys, json, time, warnings, numpy as np
import mltpy.model as M
from mltpy import ConditionalTransformationModel as C, OptimizerConfig
from mltpy.basis import BernsteinBasis
from mltpy.variables import CensoredData, CensoringType
from multiprocessing import Pool
RNG = {"max_extreme_value": lambda r, n: r.gumbel(size=n), "min_extreme_value": lambda r, n: -r.gumbel(size=n),
       "normal": lambda r, n: r.normal(size=n), "logistic": lambda r, n: r.logistic(size=n),
       "laplace": lambda r, n: r.laplace(size=n), "exponential": lambda r, n: r.exponential(size=n)}
def build(kind, base, n, order, s, solver):
    rng = np.random.default_rng([n, order, s]); x = rng.normal(size=(n, 1))
    y = 0.5 * x[:, 0] + RNG[base](rng, n); sup = (float(y.min() - 1), float(y.max() + 1)); kw = {}; nan = np.full(n, np.nan)
    if kind == "interval":
        w = rng.uniform(0.01, 0.5, size=n)
        d = CensoredData(exact=nan, lower=np.maximum(y - w, sup[0] + 1e-9), upper=np.minimum(y + w, sup[1] - 1e-9)); kw["censoring"] = CensoringType.INTERVAL
    elif kind == "wide":
        w = rng.uniform(0.5, 2.0, size=n)
        d = CensoredData(exact=nan, lower=np.maximum(y - w, sup[0] + 1e-9), upper=np.minimum(y + w, sup[1] - 1e-9)); kw["censoring"] = CensoringType.INTERVAL
    elif kind == "right":
        c = rng.uniform(size=n) < 0.5
        d = CensoredData(exact=np.where(c, np.nan, y), lower=y.copy(), upper=np.where(c, np.inf, y)); kw["censoring"] = CensoringType.RIGHT
    elif kind == "trunc":
        left = y - rng.exponential(size=n); sup = (float(left.min() - 1), sup[1])
        d = CensoredData(exact=y, lower=y, upper=y, trunc_lower=left)
    else:
        d = y
        if kind == "scaled": kw["scaling"] = x
    return C(BernsteinBasis(order=order, support=sup), base_distribution=base,
             optimizer_config=OptimizerConfig(random_state=0, solver=solver), **kw).fit(d, X=x)
def job(spec):
    rec = dict(zip(("kind", "base", "n", "order", "s", "solver"), spec)); sides = []
    warnings.simplefilter("ignore"); t0 = time.perf_counter()
    try: m = build(*spec)
    except Exception as e: rec["fiterr"] = repr(e)[:200]; return rec
    rec.update(tfit=time.perf_counter() - t0, ver=bool(m.result_.converged), theta=m.theta_.tolist(), ll=m.result_.log_likelihood)
    log = []; rl = C._profile_loglik_at; rr = C._profile_root
    def ll(self, j, v):
        t = time.perf_counter()
        try: r = rl(self, j, v); log.append((v, r, round(time.perf_counter() - t, 3))); return r
        except Exception as e: log.append((v, type(e).__name__ + ":" + str(e)[:160], round(time.perf_counter() - t, 3))); raise
    def root(self, f, **k):
        log.clear(); r = dict(j=k["j"], side=k["side"], step=k["step"], bound=k["bound"]); 
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: r["end"] = rr(self, f, **k)
            except Exception as e: r["raised"] = repr(e)[:200]; r["end"] = float("nan")
        r["msg"] = " ".join(str(q.message) for q in w)[:250]; r["log"] = list(log); sides.append(r); return r["end"]
    C._profile_loglik_at = ll; C._profile_root = root
    try: 
        for j in range(m.theta_.size):
            try: m._confint_profile(level=0.95, idx=np.array([j]), strict=False)
            except Exception as e: sides.append(dict(j=j, call=repr(e)[:200]))
    finally: C._profile_loglik_at = rl; C._profile_root = rr
    rec["sides"] = sides; return rec
EV = ("max_extreme_value", "min_extreme_value")
def specs(g, solver):
    if g == "ev": return [("interval", b, n, o, s, solver) for b in EV for n in (40, 120) for o in (4, 6) for s in range(10)]
    if g == "other": return [(k, b, 40, o, s, solver) for k, bs in (("interval", ("normal", "logistic", "laplace", "exponential")), ("wide", tuple(RNG)), ("right", tuple(RNG)), ("exact", tuple(RNG)), ("scaled", tuple(RNG)), ("trunc", ("normal", "logistic", "laplace") + EV)) for b in bs for o in (4, 6) for s in range(5)]
if __name__ == "__main__":
    g, solver, out, np_ = sys.argv[1:5]
    with open(out, "w") as fh, Pool(int(np_), maxtasksperchild=1) as p:
        for r in p.imap_unordered(job, specs(g, solver)): fh.write(json.dumps(r) + "\n"); fh.flush()
