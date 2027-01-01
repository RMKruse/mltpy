"""Fit censored / truncated / shifted interactions with mltpy's own machinery.

The prototype design is handed to the real ``optimizer._InteractionProblem``,
solver paths, polish and library gate; nothing in ``src/`` is changed. A shift
block β is given q_d zero columns in the constraint rows, like γ.

Run: as 02-prototype-parity.py. Columns: nats by which mltpy's ℓ exceeds R's
(positive: mltpy better), gate verdict, constraint qualification, seconds.
"""

import sys
import time
import warnings
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np

from mltpy import optimizer as opt
from mltpy._rows import FitRows
from mltpy.constraints import ConstraintMatrices
from mltpy.likelihood import _get_dist

P = import_module("02-interaction-prototype")
Q = import_module("02-prototype-parity")


def problem_for(d, dist, n, nonneg_lower=False):
    prob = opt._InteractionProblem.build(d, dist, n=n, nonneg_lower=nonneg_lower)
    qd = 0 if d.X_shift is None else d.X_shift.shape[1]
    if not qd:
        return prob
    cm = prob.rows.matrices
    pq, pad = prob.p * prob.q, np.zeros((len(cm.b_ineq), qd))
    A = np.hstack([cm.A_ineq[:, :pq], pad, cm.A_ineq[:, pq:]])
    m = A.shape[1]
    cm = ConstraintMatrices(A_ineq=A, b_ineq=cm.b_ineq,
                            C_eq=np.zeros((0, m)), d_eq=np.zeros(0))
    start = np.concatenate([prob.start[:pq], np.zeros(qd), prob.start[pq:]])
    start.setflags(write=False)
    return replace(prob, rows=FitRows(n_params=prob.n_params, total_params=m, matrices=cm),
                   total_params=m, start=start,
                   polish=opt._polish_problem(prob.obj_design, dist, cm))


def fit(d, link, n, solver, **kw):
    dist = _get_dist(link)
    prob = problem_for(d, dist, n, nonneg_lower=link == "exponential")
    cfg, _ = opt._resolve_search(
        opt.OptimizerConfig(solver=solver, random_state=0, **kw), prob.truncated)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = time.perf_counter()
        r = opt._optimize_interaction(prob, cfg)
    return r, time.perf_counter() - t


if __name__ == "__main__":
    out = Path(sys.argv[1])
    only = sys.argv[2:]
    print(f"{'case':30s} {'solver':13s} {'ell - R':>10s} {'verdict':13s} {'CQ':5s} {'s':>5s}")
    for path in sorted(out.glob("*.json")):
        j, y, ib, x, Xd, Xs, cens = Q.load(path)
        if only and j["case"] not in only:
            continue
        if j["case"] == "right_scale_exponential":
            continue  # refused by design here (ADR 0003, Decision 5)
        d = P.RowDesign.build(ib, y, x, X_shift=Xd, scaling=Xs, censoring=cens)
        for solver in ("auglag", "slsqp", "trust-constr"):
            try:
                r, s = fit(d, Q.LINK[j["dist"]], y.n, solver)
            except Exception as exc:  # noqa: BLE001 - a probe reports any failure
                print(f"{j['case']:30s} {solver:13s} {type(exc).__name__}: {str(exc)[:80]}")
                continue
            rl = j["mle"]["ll"]
            gap = f"{r.log_likelihood - rl:10.2e}" if isinstance(rl, (int, float)) else f"{r.log_likelihood:10.4f}"
            v = r.verification
            print(f"{j['case']:30s} {solver:13s} {gap} {v['verdict']:13s} "
                  f"{str(v.get('constraint_qualification')):5s} {s:5.2f}")
