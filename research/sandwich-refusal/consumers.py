import sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
import test_vcov as tv

def report(name, m):
    print("==", name, "converged", m.result_.converged, "p", len(m.theta_))
    V = m._vcov("active")
    print("vcov diag", np.round(np.diag(V), 4))
    print("vcov eig", np.round(np.linalg.eigvalsh(V), 4))
    print("H eig", np.round(np.linalg.eigvalsh(m.hessian_), 4))
    try:
        print("sandwich_se", np.round(m.sandwich_se(), 4))
    except Exception as e:
        print("sandwich_se raises", type(e).__name__, str(e)[:80])
    k = len(m.theta_)
    for j in range(k):
        R = np.zeros((1, k)); R[0, j] = 1
        out = []
        for t in ("information", "sandwich"):
            try:
                w = m.wald_test(R, vcov=t)
                out.append(f"{t}: W={w.statistic:.4g} p={w.p_value:.3g}")
            except Exception as e:
                out.append(f"{t}: {type(e).__name__}")
        print("wald coord", j, "|", "; ".join(out))
    try:
        y = np.linspace(*m.basis.support, 5) if hasattr(m.basis, "support") else None
        cb = m.confband(y) if y is not None else None
        print("confband", cb if cb is None else {k_: np.round(np.asarray(v), 4) for k_, v in (cb.items() if isinstance(cb, dict) else [("out", cb)])})
    except Exception as e:
        print("confband raises", type(e).__name__, str(e)[:100])

report("trunc shallow", tv._trunc_shallow_fit())
report("exp vertex scaled auglag", tv._exp_vertex_fit("auglag", True))
