"""Exponential base with scaling (and shift) on an interaction, right-censored.

Without offset and shift, f_i > 0 turns the support rule
(a(a)⊗b(x_i))ᵀvec(Θ)·f_i >= 0 into linear rows on Θ alone, so the prototype only
pads today's unscaled rows with q_s zero columns. With a shift the rows are
g_i = (Θ[0,:]·b(x_i))·f_i + x_i·β >= 0: nonlinear in γ; built here as mltpy's
NonlinearConstraint-like block. R has no support rule (logLik = -Inf), so the
reference is R's alabama::auglag with explicit constraints
(02-r-exponential-explicit.R writes exp_explicit.ref (JSON)).

Run: as 02-prototype-parity.py, on the outdir of 02-r-interaction-likelihoods.R.
"""

import json
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np

from mltpy import optimizer as opt
from mltpy._rows import FitRows
from mltpy.constraints import ConstraintMatrices, build_constraint_matrices_interaction
from mltpy.likelihood import _get_dist

P = import_module("02-interaction-prototype")
Q = import_module("02-prototype-parity")
F = import_module("02-prototype-fit")
opt_warn = import_module("warnings")
opt_warn.simplefilter("ignore")

out = Path(sys.argv[1])
j, y, ib, x, Xd, Xs, cens = Q.load(out / "right_scale_exponential.json")
dist = _get_dist("exponential")
d = P.RowDesign.build(ib, y, x, scaling=Xs, censoring=cens)
prob = opt._InteractionProblem.build(d, dist, n=y.n, nonneg_lower=False)
cm0 = build_constraint_matrices_interaction(ib, nonneg_lower=True, X=x)
A = np.hstack([cm0.A_ineq, np.zeros((len(cm0.b_ineq), 1))])
keep = np.sort(np.unique(A, axis=0, return_index=True)[1])  # one support row per stratum
A = A[keep]  # order kept: auglag expects the monotonicity rows first
cm = ConstraintMatrices(A_ineq=A, b_ineq=cm0.b_ineq[keep],
                        C_eq=np.zeros((0, A.shape[1])), d_eq=np.zeros(0))
start = prob.start.copy()
start[: prob.p * prob.q] -= min(0.0, start.min())
start.setflags(write=False)
prob = replace(prob, rows=FitRows(n_params=prob.n_params, total_params=A.shape[1], matrices=cm),
               support_rows=True, nonneg_lower=True, support_floor=0.0, start=start, polish=opt._polish_problem(prob.obj_design, dist, cm))
ref = json.loads((out / "exp_explicit.ref").read_text())
print("R auglag, explicit constraints:", {k: round(v["ll"], 8) for k, v in ref.items()})
print("prototype at R's θ:", d.log_likelihood(P.r_to_layout(np.array(ref["scale"]["theta"]), 6, 3), dist))
for solver in ("auglag", "slsqp", "trust-constr"):
    cfg, _ = opt._resolve_search(opt.OptimizerConfig(solver=solver, random_state=0), False)
    try:
        r = opt._optimize_interaction(prob, cfg)
    except RuntimeError as e:
        print(f"scale        {solver:13s} {type(e).__name__}: {str(e)[-60:]}")
        continue
    print(f"scale        {solver:13s} ell {r.log_likelihood:.8f}  {r.verification['verdict']}"
          f"  CQ {r.verification.get('constraint_qualification')}  min h(a|x)/f {r.theta[:3].min():.1e}")
d2 = P.RowDesign.build(ib, y, x, X_shift=np.asarray(Q.np.loadtxt(out / 'exp_x.txt'))[:, None],
                       scaling=Xs, censoring=cens)
print("shift + scale, prototype at R's θ:",
      d2.log_likelihood(P.r_to_layout(np.array(ref["shiftscale"]["theta"]), 6, 3), dist))
