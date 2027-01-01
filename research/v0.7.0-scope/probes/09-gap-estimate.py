"""Does ``verified`` bound the likelihood gap? It does not; a Newton decrement would show it.

    python 09-gap-estimate.py <data dir> <evaluate.json> ...

For every gate-verified point of either package more than 1e-4 nats above the best verified NLL
of its design: the actual gap, and W/2 * g' Z (Z'HZ)^-1 Z'g, the gap a Newton step on
the active set predicts (Z: null space of the rows with slack <= 1e-6). A local
maximum of its own has decrement ~0; a flat direction shows up in it. "polished" is
the gap left after the library's active-set polish (ADR 0008) from that point.
"warned": CompetingSolutionsWarning fired (mltpy fits; the reopen rule of
.out-of-scope/scale-aware-or-second-order-gate.md asks for it).
"""

import collections
import importlib.util
import json
import pathlib
import sys
import warnings

import numpy as np

from mltpy._polish import active_set_polish

spec = importlib.util.spec_from_file_location("ev", pathlib.Path(__file__).with_name("09-evaluate.py"))
ev = importlib.util.module_from_spec(spec)
argv, sys.argv = sys.argv, sys.argv[:1]
spec.loader.exec_module(ev)
sys.argv = argv

recs = [r for p in sys.argv[2:] for r in json.load(open(p))["records"]]
by = collections.defaultdict(list)
for r in recs:
    by[r["file"]].append(r)
print("verified points > 1e-4 nats above the best verified point")
allv = 0
for f, rs in sorted(by.items()):
    v = [r for r in rs if r.get("verdict") == "verified"]
    allv += len(v)
    best = min((r["nll"] for r in v), default=np.nan)
    todo = [r for r in v if r["nll"] - best > 1e-4]
    if not todo:
        continue
    s = json.loads((pathlib.Path(sys.argv[1]) / f).read_text())
    m, args = ev.make(s, "slsqp")
    ev.STASH.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(*args)
    pb = ev.STASH[0]
    for r in todo:
        th = np.array(r["theta"])
        g = pb.original(th)[1] / pb.weight_sum
        H = pb.hessian(th)
        A = pb.rows.matrices.A_ineq
        act = A[(A @ th - pb.rows.matrices.b_ineq) <= 1e-6]
        Z = np.eye(th.size) if not act.size else np.linalg.svd(act)[2][np.linalg.matrix_rank(act):].T
        w, V = np.linalg.eigh(Z.T @ H @ Z)
        c = V.T @ (Z.T @ g)
        dec = 0.5 * pb.weight_sum * float(np.sum(c**2 / np.maximum(np.abs(w), 1e-12 * np.abs(w).max())))
        pol = active_set_polish(pb.kink_polish or pb.polish, th)
        left = pb.true_nll(pol.theta) - best if pol.converged else np.nan
        warned = "CompetingSolutionsWarning" in r["warnings"] if r["who"].startswith("mltpy") else "-"
        print(f"  {f[:-5]:30s} {r['who']:32s} gap {r['nll'] - best:.1e} ({(r['nll'] - best) / r['W']:.0e}/W)  stationarity {r['stat_1e-06']:.1e}  "
              f"decrement {dec:.1e}  min eig {w.min():.1e}  polished {left:.1e}  warned {warned}")
print("verified points in all:", allv)
