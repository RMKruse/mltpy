"""THROWAWAY prototype for #276: the library gate issues the kink certificate.
Patches optimizer._verify_point in-process; src is untouched."""
import importlib.util, sys
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
import mltpy.optimizer as opt
import mltpy._convergence as cv

STATE = {"prob": None, "on": True, "log": []}
_PP = opt.PolishProblem
def PP(*a, **k):
    p = _PP(*a, **k)
    if k.get("kink") is not None:
        STATE["prob"] = p
    return p
opt.PolishProblem = PP
_vp = opt._verify_point

def kink_gate(theta, cm, anchor):
    """(None | 'pass' | reason, per)"""
    p = STATE["prob"]
    if p is None or p.kink.n_params != theta.size: return None, {}
    h, Jh = p.kink(theta)
    if not np.any(np.abs(h) <= 1e-6): return None, {}
    k = p.kink.weights[:, None] * Jh
    _, G = p.fun(theta)
    _, g, J, _, eq, C = cv._canonical_rows(theta, cm, anchor)
    n_eq = C.shape[0]; per = {}; licq = True; bad = []
    for tau in cv._THRESHOLDS:
        K = np.abs(h) <= tau
        B = G + np.sign(h[~K]) @ k[~K]
        act = g <= tau
        Mc = np.hstack([C.T, J[act].T]); M = np.hstack([Mc, -k[K].T])
        na, nk = int(act.sum()), int(K.sum())
        z = np.zeros(M.shape[1])
        if M.shape[1]:
            s = lsq_linear(M, B, bounds=(np.r_[np.full(n_eq, -np.inf), np.zeros(na), -np.ones(nk)],
                np.r_[np.full(n_eq+na, np.inf), np.ones(nk)]), method="bvls", tol=1e-14)
            if not s.success: bad.append((tau, "bvls")); continue
            z = s.x
        st = float(np.max(np.abs(B - M @ z))); mu = z[n_eq:n_eq+na]
        comp = float(np.abs(mu*g[act]).sum())
        r = cv._ranks(Mc) if Mc.shape[1] else [0,0,0]
        ok_cq = all(v == Mc.shape[1] for v in r)
        if not ok_cq:
            Z = np.linalg.svd(C)[2][n_eq:].T if n_eq else np.eye(theta.size)
            t, _ = cv._mfcq_margin(J[act], Z, identity=not n_eq)
            licq = False; ok_cq = t >= 1e-3
        per[tau] = (nk, st, comp)
        if not (st <= 1e-6 and comp <= 1e-6): bad.append((tau, f"st={st:.1e}"))
        if not ok_cq: bad.append((tau, "cq"))
    return ("pass" if not bad else str(bad)), per

def verify_point(theta, objective, cm, anchor, W, **kw):
    ev = _vp(theta, objective, cm, anchor, W, **kw)
    if not STATE["on"] or ev.get("primal_violation", np.inf) > 1e-8: return ev
    res, per = kink_gate(np.asarray(theta, float), cm, anchor)
    if res is None: return ev
    STATE["log"].append((ev["verdict"], res))
    if res == "pass" and ev["verdict"] != "verified":
        ev = {**ev, "verdict": "verified", "reason": "KINK certificate", "proto": per}
    return ev
opt._verify_point = verify_point

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    if "--off" in sys.argv: STATE["on"] = False; sys.argv.remove("--off")
    sp = importlib.util.spec_from_file_location("hold", root/"research/kink-polish/holdout.py")
    h = importlib.util.module_from_spec(sp); sp.loader.exec_module(h)
    inner = h.K.optimize
    EX = {}
    def o2(*a, **k):
        STATE["prob"] = None; STATE["log"] = []
        r = inner(*a, **k)
        EX.update(n_restarts=r.n_restarts, distinct=r.search.distinct_verified_objectives if r.search else None)
        return r
    h.K.optimize = o2
    f0 = h.fit
    def fit(*a, **k):
        EX.clear(); rec = f0(*a, **k); rec.update(EX); rec["gate"] = list(STATE["log"]); return rec
    h.fit = fit
    h.main()
