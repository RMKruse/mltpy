"""62 truncated spread cases: package default before (K = 1) vs after (#209 default).

Usage (single-threaded BLAS):

    PYTHONPATH=<src> python research/truncated-search-default/corpus.py \
        <before|after> <solver> <out.json>

"before" ran on an unmodified snapshot of ``3a600e5`` with
``OptimizerConfig(solver, random_state=0)`` (K = 1); "after" runs the #209
defaults. Each returned point is checked by the corpus's independent oracle.

"before" passes ``search_budget=1`` explicitly (#234). Since ``0dcab8d`` the
default ``search_budget="auto"`` resolves to 5 on a truncated fit even with an
explicit seed, so without it "before" silently ran K = 5.
"""

import json
import signal
import sys
import time
import warnings
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent.parent / "solver-mandatory-corpus"
sys.path.insert(0, str(H))
import run as A  # noqa: E402
from mltpy.optimizer import OptimizerConfig, optimize  # noqa: E402

mode, solver, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
spreads = json.loads((H / "summary.json").read_text())["accepted_objective_spreads"]
rows = {c["name"]: c for c in A.manifest()["cases"]}
names = [r["case"] for r in spreads if "trunc" in json.dumps(rows.get(r["case"], {}))]
assert len(names) == 62, len(names)
KEYS = ("X", "censoring", "base_distribution", "weights", "offset", "scaling")


class Timeout(Exception):
    pass


def alarm(*_):
    raise Timeout


signal.signal(signal.SIGALRM, alarm)
records = []
for name in names:
    case = A.build(rows[name])
    kw = {k: case[k] for k in KEYS if case.get(k) is not None}
    W = float(case["y"].n if case.get("weights") is None else case["weights"].sum())
    cfg = (
        OptimizerConfig(solver=solver, random_state=0, search_budget=1)
        if mode == "before"
        else OptimizerConfig(solver=solver)
    )
    rec = dict(case=name, solver=solver, mode=mode)
    t0 = time.perf_counter()
    signal.alarm(600)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = optimize(case["basis"], case["y"], config=cfg, **kw)
        signal.alarm(0)
        rec.update(
            F=-r.log_likelihood / W,
            converged=bool(r.converged),
            budget=r.search.budget,
            distinct=r.search.distinct_verified_objectives,
            seed=r.random_seed,
            theta=np.asarray(r.theta).tolist(),
        )
        prob = A.problem(case, A.anchor_for(case))
        chk = A.checked(prob, r.theta)
        rec.update(
            independent_verdict=chk["verdict"],
            F_ind=float(prob.f_ind(np.asarray(r.theta)) / prob.W),
        )
    except Timeout:
        rec["error"] = "timeout"
    except Exception as exc:  # recorded, not hidden
        signal.alarm(0)
        rec["error"] = repr(exc)[:200]
    rec["elapsed_s"] = time.perf_counter() - t0
    records.append(rec)
    out.write_text(json.dumps(dict(mode=mode, records=records), indent=1))
print(mode, solver, len(records), "errors", sum("error" in r for r in records))
