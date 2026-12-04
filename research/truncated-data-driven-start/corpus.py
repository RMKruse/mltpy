"""The 62 truncated spread cases at the package default, one tree (#239).

Usage (single-threaded BLAS, from the repo root):

    PYTHONPATH=<tree>/src python research/truncated-data-driven-start/corpus.py \
        <label> <solver> <out.json>

Runs ``OptimizerConfig(solver=solver)`` (K = 5, seed 0 on a truncated fit) on
the 62 truncated cases of the solver corpus, as ``truncated-search-default/
corpus.py after`` did, and records the search set as well. On ``v0.6.0`` the
package start is the linear start; with #239 it is the data-driven start on
every case whose positive-weight responses are exact. Each returned point is
checked by the corpus's independent oracle.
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

label, solver, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
spreads = json.loads((H / "summary.json").read_text())["accepted_objective_spreads"]
rows = {c["name"]: c for c in A.manifest()["cases"]}
names = [r["case"] for r in spreads if "trunc" in json.dumps(rows.get(r["case"], {}))]
if len(names) != 62:
    raise SystemExit(f"expected 62 truncated cases, found {len(names)}")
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
    rec = dict(case=name, solver=solver, label=label)
    t0 = time.perf_counter()
    signal.alarm(600)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = optimize(
                case["basis"], case["y"], config=OptimizerConfig(solver=solver), **kw
            )
        signal.alarm(0)
        rec.update(
            F=-r.log_likelihood / W,
            converged=bool(r.converged),
            verdict=r.verification["verdict"],
            budget=r.search.budget,
            radii=list(r.search.radii),
            statuses=list(r.search.statuses),
            objectives=[o / W for o in r.search.objectives],
            distinct=r.search.distinct_verified_objectives,
            n_restarts=r.n_restarts,
            seed=r.random_seed,
            theta=np.asarray(r.theta).tolist(),
            start=np.asarray(r.search.starts[0]).tolist(),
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
    out.write_text(json.dumps(dict(label=label, records=records), indent=1))
print(label, solver, len(records), "errors", sum("error" in r for r in records))
