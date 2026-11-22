"""The ADR 0007 witness with auglag: every attempt, raw and polished.

Usage (from the repo root, ``src`` of the tree under test on ``PYTHONPATH``):

    python research/auglag-per-attempt-polish/witness_k1.py [K]

``K`` is the search budget, 1 by default (5 is the truncated default).

Before #228 all four attempts' raw points failed final feasibility, so the
fit raised; this script shows what each attempt's raw point and polish are
under the tree on ``PYTHONPATH``. It prints one JSON line per attempt and one
for the fit.
"""

import json
import sys
import warnings

import numpy as np

import mltpy.optimizer as opt
from mltpy import MLT, OptimizerConfig
from mltpy.likelihood import InfeasibleParameterError
from mltpy.variables import CensoredData

rng = np.random.default_rng(1)
n = 100
X = rng.normal(size=(n, 2)) * 0.5
latent = 1 / (1 + np.exp(-(X[:, 0] + rng.logistic(size=n)) / 2))
yv = 0.05 + 0.9 * latent
y = CensoredData(
    exact=yv.copy(),
    lower=yv.copy(),
    upper=yv.copy(),
    trunc_lower=np.full(n, 0.01),
    trunc_upper=np.full(n, 0.99),
)
offset = np.full(n, 0.3)
attempts: list[dict] = []
real_polish = opt._polish_auglag
real_asp = opt.active_set_polish
last: dict = {}


def asp(problem, theta0):
    out = real_asp(problem, theta0)
    last.update(
        converged=bool(out.converged),
        reason=out.reason,
        n_iter=out.n_iter,
        working=int(out.working.size),
        price=float(out.price),
    )
    return out


def polish(result, problem, reevaluate, true_nll, verification_fn, weight_sum):
    last.clear()
    out = real_polish(
        result, problem, reevaluate, true_nll, verification_fn, weight_sum
    )

    def score(theta):
        try:
            ver = verification_fn(theta)
            return dict(
                F=true_nll(theta) / weight_sum,
                verdict=ver["verdict"],
                primal=float(ver["primal_violation"]),
                reason=str(ver["reason"])[:160],
            )
        except InfeasibleParameterError as exc:
            return dict(error=str(exc)[:160])

    attempts.append(
        dict(
            raw=score(result.theta),
            polish=dict(last),
            accepted=out is not result,
            candidate=score(out.theta),
            step=float(np.max(np.abs(out.theta - result.theta))),
        )
    )
    return out


opt._polish_auglag = polish
opt.active_set_polish = asp
model = MLT(
    order=4,
    support=(0.0, 1.0),
    optimizer_config=OptimizerConfig(
        solver="auglag", search_budget=int(sys.argv[1]) if len(sys.argv) > 1 else 1
    ),
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        model.fit(y, offset=offset)
        r = model.result_
        fit = dict(
            F=-r.log_likelihood / n,
            verdict=r.verification["verdict"],
            reason=str(r.verification["reason"])[:200],
            n_restarts=r.n_restarts,
            theta=[float(v) for v in r.theta],
            message=r.solver_message[:400],
        )
    except RuntimeError as exc:
        fit = dict(raised=str(exc)[:300])
for i, a in enumerate(attempts):
    print(json.dumps(dict(attempt=i + 1, **a)))
print(json.dumps(dict(fit=fit, polishes=len(attempts))))
