"""Why a trust-constr refit pinned at theta_hat leaves its basin (#280).

Varies SciPy's two warm-start-hostile defaults separately on the truncated
designs: the slack start max(-1.5c, 1) and the initial trust radius 1.
"""
import inspect, warnings
import numpy as np
import common
import mltpy.model as M
import mltpy.optimizer as O
from scipy.optimize._trustregion_constr import tr_interior_point as tip
import scipy.optimize._trustregion_constr.minimize_trustregion_constr as mtc

src = inspect.getsource(tip.tr_interior_point)
LINE = "s0 = np.maximum(-1.5*constr_ineq0, np.ones(n_ineq))"
assert LINE in src
orig_ip = mtc.tr_interior_point
def patched(floor):
    ns = dict(vars(tip))
    exec(src.replace(LINE, f"s0 = np.maximum(-constr_ineq0, {floor})"), ns)
    return ns["tr_interior_point"]
orig_min = O.minimize
orig_opt = M._optimize
small_s = patched(1e-6)
VARIANTS = {"default": (orig_ip, None), "slack": (small_s, None),
            "radius": (orig_ip, 1e-3), "both": (small_s, 1e-3)}
path = []
def run(radius):
    def mini(fun, x0, **k):
        if k.get("method") == "trust-constr":
            o = dict(k["options"]); 
            if radius: o["initial_tr_radius"] = radius
            k["options"] = o
            x0 = np.asarray(x0)
            path.append(0.0)
            def cb(x, s): path[-1] = max(path[-1], float(np.max(np.abs(x - x0)))); return False
            k["callback"] = cb
        return orig_min(fun, x0, **k)
    return mini
for name, spec in common.specs().items():
    if not name.startswith("trunc"): continue
    m = common.fit(spec, "trust-constr"); th = m.theta_; lh = m.result_.log_likelihood
    print("\n##", name, "ll", round(lh, 6), "verified", m.result_.converged)
    for label, (ip, rad) in VARIANTS.items():
        mtc.tr_interior_point = ip; O.minimize = run(rad)
        cells = []
        for j in range(th.size):
            path.clear()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore"); ll = m._profile_loglik_at(j, float(th[j]))
                cells.append(f"{ll-lh:+.1e}(max|dx|={path[0]:.1g})")
            except Exception as e: cells.append(type(e).__name__[:12] + f"({path[0]:.1g})")
        print(f"{label:8s}", " ".join(cells), flush=True)
    mtc.tr_interior_point = orig_ip; O.minimize = orig_min
