"""#285: raw runs to one row per interval side, with a search for better maxima
at each finite endpoint of the truncated fits.

    PYTHONPATH=<tree>/src python condense.py RAWDIR

RAWDIR holds GROUP.TREE.SOLVER.jsonl from measure.py (TREE: base, proto).
"""
import gzip, json, math, sys, warnings
import numpy as np
from dataclasses import replace
from multiprocessing import Pool
from scipy.stats import chi2
import mltpy.model as M
import measure as q

CRIT = chi2.ppf(0.95, 1)
RAW = sys.argv[1]
KEY = ("kind", "base", "n", "order", "s")


def load(group, tree, solver):
    rows = map(json.loads, open(f"{RAW}/{group}.{tree}.{solver}.jsonl"))
    return {tuple(r[k] for k in KEY): r for r in rows}


def state(r):
    if "raised" in r: return "raised"
    return "finite" if math.isfinite(r["end"]) else "inf" if math.isinf(r["end"]) else "nan"


def label(msg):
    for text, name in (("failed in the optimiser", "no usable candidate"), ("is infeasible", "infeasible"), ("is unverified", "unverified")):
        if text in msg: return name
    return msg[:60]


def refs(a):
    """Likelihood ratio minus its critical value at each endpoint, from the best of
    12 auglag starts and the warm start."""
    spec, rows = a
    warnings.simplefilter("ignore")
    m = q.build(*spec)
    kw = dict(X=m._X_train_, censoring=M.CensoringType.NONE if m.censoring is None else m.censoring,
              base_distribution=m.base_distribution, weights=m._weights_train_, offset=m._offset_train_, scaling=m.scaling)
    for r in rows:
        j, v, best = r["j"], r["end_retreat"], -np.inf
        s = m.theta_.copy(); s[j] = v
        for seed, start, K in ((7, None, 12), (0, s, 1)):
            cfg = replace(m._profile_base_config(), solver="auglag", fixed_params={j: v}, search_budget=K, random_state=seed)
            try: fit = M._optimize(m.basis, m._y_train_, config=cfg, theta_start=start, **kw)
            except Exception: continue
            if fit.converged and np.isfinite(fit.log_likelihood): best = max(best, fit.log_likelihood)
        r["f_ref"] = 2 * (m.result_.log_likelihood - best) - CRIT
    return rows


def main(group, solver):
    base, proto = load(group, "base", solver), load(group, "proto", solver)
    out, jobs = [], []
    for k, ra in base.items():
        if "fiterr" in ra: out.append(dict(case=k, fiterr=ra["fiterr"])); continue
        after = {(x["j"], x["side"]): x for x in proto[k]["sides"]}; trunc = []
        for a in ra["sides"]:
            b = after[a["j"], a["side"]]; th = ra["theta"][a["j"]]
            f = lambda l: label(l[1]) if isinstance(l[1], str) else 2 * (ra["ll"] - l[1]) - CRIT
            la, lb = [(l[0], f(l)) for l in a["log"]], [(l[0], f(l)) for l in b["log"]]
            # Lost because a bracket point failed: the failed point is the last
            # one, not θ̂, and every earlier one solved with f <= 0.
            hit = state(a) == "nan" and bool(la) and isinstance(la[-1][1], str) and la[-1][0] != th and all(not isinstance(y, str) and y <= 0 for _, y in la[:-1])
            r = dict(case=k, j=a["j"], side=a["side"], theta=th, step=a["step"], today=state(a), retreat=state(b), end_today=a["end"], end_retreat=b["end"],
                     bracket_failure=hit, sec_today=round(sum(l[2] for l in a["log"]), 3), sec_retreat=round(sum(l[2] for l in b["log"]), 3))
            if hit: r["log"] = lb
            out.append(r)
            if k[0] == "trunc" and state(b) == "finite": trunc.append(r)
        if trunc: jobs.append(((*k, solver), trunc))
    done = {}
    with Pool(14) as p:
        for rows in p.imap_unordered(refs, jobs):
            for r in rows: done[tuple(r["case"]), r["j"], r["side"]] = r["f_ref"]
    for r in out:
        key = (tuple(r["case"]), r.get("j"), r.get("side"))
        if key in done: r["f_ref"] = done[key]
    with gzip.open(f"results/{group}.{solver}.jsonl.gz", "wt") as fh:
        for r in out: fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    for g in ("ev", "other"):
        for s in ("auglag", "slsqp", "trust-constr"): main(g, s)
