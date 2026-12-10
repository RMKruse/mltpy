"""Prototype: every refit also starts from the nearest refit already solved.

Compares endpoints and the residual f at the root with and without it, on the
truncated designs (library code of this tree; nothing here is in the library).

    PYTHONPATH=<tree>/src python continuation.py OUT.jsonl SOLVER
"""
from __future__ import annotations
import json, sys, time, warnings
import numpy as np
from scipy.stats import chi2
import common
import mltpy.model as M

CRIT = chi2.ppf(0.95, 1)
real = M._optimize

def ok(r): return r is not None and r.converged and np.isfinite(r.log_likelihood)

def run(m, j, cont):
    sols = {}; calls = []; n = [0]; lh = m.result_.log_likelihood
    def opt(*a, **k):
        n[0] += 1
        ((jj, v),) = k["config"].fixed_params.items()
        try: r, err = real(*a, **k), None
        except RuntimeError as e: r, err = None, e
        same = [u for u in sols if (u - m.theta_[j]) * (v - m.theta_[j]) > 0]
        if cont and same:
            s = sols[min(same, key=lambda u: abs(u - v))].copy(); s[j] = v
            k["theta_start"] = s; n[0] += 1
            try: r2 = real(*a, **k)
            except RuntimeError: r2 = None
            if ok(r2) and (not ok(r) or r2.log_likelihood > r.log_likelihood): r = r2
        if r is None: raise err
        if ok(r): sols[v] = r.theta
        calls.append((v, 2 * (lh - r.log_likelihood) - CRIT)); return r
    M._optimize = opt; t = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); ci = m.confint(parm=[j], type="profile")[0]
        out = dict(ci=ci.tolist(), f=[min((abs(v - c), f) for v, f in calls)[1] for c in ci])
    except Exception as e: out = dict(raised=f"{type(e).__name__}: {str(e)[:100]}")
    finally: M._optimize = real
    return dict(out, refits=n[0], time=time.perf_counter() - t)

with open(sys.argv[1], "w") as fh:
    for name, spec in common.specs().items():
        if not name.startswith("trunc"): continue
        m = common.fit(spec, sys.argv[2])
        m._PROFILE_JUMP_TOL = np.inf  # measure the jumps the library reports
        for j in range(m.theta_.size):
            rec = dict(case=name, solver=sys.argv[2], j=j, now=run(m, j, False), cont=run(m, j, True))
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            s = lambda d: d.get("raised", "")[:60] or f"{np.round(d['ci'],4)} f={np.round(d['f'],4)} n={d['refits']}"
            print(name[:12] + name[-2:], sys.argv[2][:5], j, "|", s(rec["now"]), "|", s(rec["cont"]), flush=True)
