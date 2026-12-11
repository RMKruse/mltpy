"""#281: profile sides today and with continuation, each finite endpoint judged
by a many-start search. The jump check of ADR 0019 stays on. Nothing here is in
the library.

    PYTHONPATH=<tree>/src python measure.py OUT.jsonl SOLVER GROUP

GROUP is L100, L40, other or scaled (see README.md).
"""
import json, pathlib, sys, time, warnings
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "profile-basin-jump"))
import numpy as np
from dataclasses import replace
from scipy.stats import chi2
import mltpy.model as M
from mltpy.basis import BernsteinBasis
from mltpy.model import ConditionalTransformationModel as C
from mltpy.optimizer import OptimizerConfig
from mltpy.variables import CensoredData
CRIT = chi2.ppf(0.95, 1); real = M._optimize; real_root = C._profile_root
OUT, SOLVER, GROUP = sys.argv[1:4]

def draw(rng, base, size):
    return {"laplace": rng.laplace, "normal": rng.normal, "logistic": rng.logistic}.get(
        base, lambda size: np.log(rng.exponential(size=size)) * (1 if base == "min_extreme_value" else -1))(size=size)

def synth(base, n, seed, trunc=True, scale=False):
    rng = np.random.default_rng(seed); N = 20 * n
    x = rng.normal(size=(N, 1)); e = draw(rng, base, N)
    y = 0.5 * x[:, 0] + e * (np.exp(0.4 * x[:, 0]) if scale else 1)
    left = rng.normal(-0.5, 0.8, size=N)
    k = np.flatnonzero(y > left)[:n] if trunc else np.arange(n)
    y, left, x = y[k], left[k], x[k]
    sup = (float(min(y.min(), left.min())) - 1, float(y.max()) + 1)
    m = C(BernsteinBasis(order=4, support=sup), base_distribution=base, scaling=x if scale else None,
          optimizer_config=OptimizerConfig(solver=SOLVER, random_state=0))
    m.fit(CensoredData(exact=y, lower=y, upper=y, trunc_lower=left) if trunc else y, X=x)
    return m

def models():
    if GROUP == "L100":
        import common
        for nm, s in common.specs().items():
            if nm.startswith("trunc"): yield nm, (lambda s=s: common.fit(s, SOLVER))
    elif GROUP == "L40":
        for s in range(6): yield f"laplace_n40_s{s}", (lambda s=s: synth("laplace", 40, s))
    elif GROUP == "other":
        for b in ("normal", "logistic", "min_extreme_value", "max_extreme_value"):
            for s in range(3): yield f"trunc_{b}_n40_s{s}", (lambda b=b, s=s: synth(b, 40, s))
    else:
        for b in ("normal", "logistic", "laplace"):
            for s in range(2): yield f"scaled_{b}_n60_s{s}", (lambda b=b, s=s: synth(b, 60, s, False, True))

def ok(r): return r is not None and r.converged and np.isfinite(r.log_likelihood)

def run(m, j, cont):
    cur = {"side": None}; log = {}; sols = {}; lh = m.result_.log_likelihood
    def opt(*a, **k):
        S = log[cur["side"]]; S["n"] += 1
        ((jj, v),) = k["config"].fixed_params.items()
        try: r, err = real(*a, **k), None
        except RuntimeError as e: r, err = None, e
        pool = sols.setdefault(cur["side"], {})
        if cont and pool:
            s = pool[min(pool, key=lambda u: abs(u - v))].copy(); s[j] = v
            S["n"] += 1
            try: r2 = real(*a, **{**k, "theta_start": s})
            except RuntimeError: r2 = None
            if ok(r2) and (not ok(r) or r2.log_likelihood > r.log_likelihood): r = r2
        if r is None: raise err
        if ok(r): pool[v] = r.theta
        return r
    def root(self, f, **k):
        cur["side"] = k["side"]; S = log[k["side"]] = {"n": 0, "end": None, "kind": "raised"}
        t = time.perf_counter()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: v = real_root(self, f, **k)
            except RuntimeError as e: S["kind"] = "better" if "better solution" in str(e) else "raised:" + str(e)[:80]; S["t"] = time.perf_counter() - t; return float("nan")
        msg = " ".join(str(x.message) for x in w)
        S.update(end=v, t=time.perf_counter() - t, kind="finite" if np.isfinite(v) else "jump" if "jumps at" in msg else "nan:" + msg[:120])
        return v
    M._optimize = opt; C._profile_root = root
    try: m._confint_profile(level=0.95, idx=np.array([j]), strict=False)
    except RuntimeError as e: log.setdefault("call", str(e)[:150])
    finally: M._optimize = real; C._profile_root = real_root
    return log, sols

def ref(m, j, v, starts):
    """Best verified log-likelihood at theta_j = v over many starts (auglag)."""
    cfg = replace(m._profile_base_config(), solver="auglag", fixed_params={j: v}, search_budget=10, random_state=7)
    a = dict(X=m._X_train_, censoring=M.CensoringType.NONE if m.censoring is None else m.censoring,
             base_distribution=m.base_distribution, weights=m._weights_train_, offset=m._offset_train_, scaling=m.scaling)
    best = -np.inf
    for c, s in [(cfg, None)] + [(replace(cfg, search_budget=1), s) for s in starts]:
        if s is not None: s = s.copy(); s[j] = v
        try: r = real(m.basis, m._y_train_, config=c, theta_start=s, **a)
        except RuntimeError: continue
        if ok(r): best = max(best, r.log_likelihood)
    return 2 * (m.result_.log_likelihood - best) - CRIT

warnings.simplefilter("ignore")
with open(OUT, "w") as fh:
    for nm, mk in models():
        try: m = mk()
        except Exception as e: print("FITERR", nm, repr(e)[:150]); continue
        for j in range(m.theta_.size):
            (now, sn), (con, sc) = run(m, j, False), run(m, j, True)
            for side in ("lower", "upper"):
                if side not in now or side not in con: print("CALL", nm, j, now.get("call"), con.get("call")); continue
                a, b = now[side], con[side]
                st = list(sc.get(side, {}).values()); st = st[:: max(1, len(st) // 5)] + list(sn.get(side, {}).values())[-1:]
                memo = {}
                for q in (a, b):
                    if q["kind"] == "finite":
                        if q["end"] not in memo: memo[q["end"]] = ref(m, j, q["end"], st)
                        q["f_ref"] = memo[q["end"]]
                rec = dict(case=nm, solver=SOLVER, group=GROUP, j=j, side=side, th=float(m.theta_[j]), ver=bool(m.result_.converged), now=a, cont=b)
                fh.write(json.dumps(rec) + "\n"); fh.flush()
