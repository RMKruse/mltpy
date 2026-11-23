"""62 truncated spread cases, every solver started from R's data-driven start (#224).

Usage (from the repo root, single-threaded BLAS):

    PYTHONPATH=src python research/truncated-search-default/rstart_corpus.py \
        <solver[,solver...]> <out.json>

Each case runs via ``_optimize(theta_start=r_start(case))`` at K = 1
(``random_state=0``, as the "before" runs) and at the package default (K = 5).
The verification anchor stays the package start. Each point is checked by the
corpus's independent oracle.

The K = 1 mode passes ``search_budget=1`` explicitly (#234). The #224 run
omitted it, and ``search_budget="auto"`` resolves to 5 on a truncated fit, so
its ``k1`` records equal its ``k5`` records (``results/rstart.json``).
"""

import json
import signal
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = HERE.parent / "solver-mandatory-corpus"
sys.path.insert(0, str(H))
sys.path.insert(0, str(HERE))
import run as A  # noqa: E402
from mlt_start import r_start  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy.optimizer import OptimizerConfig  # noqa: E402

solvers, out = sys.argv[1].split(","), Path(sys.argv[2])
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
    prob = A.problem(case, A.anchor_for(case))
    start = r_start(case)
    for solver in solvers:
        for mode, cfg in (
            ("k1", OptimizerConfig(solver=solver, random_state=0, search_budget=1)),
            ("k5", OptimizerConfig(solver=solver)),
        ):
            rec = dict(
                case=name,
                solver=solver,
                mode=mode,
                start_F=float(prob.f_ind(start) / prob.W),
            )
            t0 = time.perf_counter()
            signal.alarm(600)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = opt._optimize(
                        case["basis"], case["y"], config=cfg, theta_start=start.copy(), **kw
                    )
                signal.alarm(0)
                chk = A.checked(prob, r.theta)
                rec.update(
                    F=-r.log_likelihood / prob.W,
                    converged=bool(r.converged),
                    independent_verdict=chk["verdict"],
                    F_ind=float(prob.f_ind(np.asarray(r.theta)) / prob.W),
                    distinct=r.search.distinct_verified_objectives,
                )
            except Timeout:
                rec["error"] = "timeout"
            except Exception as exc:  # recorded, not hidden
                signal.alarm(0)
                rec["error"] = repr(exc)[:200]
            rec["elapsed_s"] = time.perf_counter() - t0
            records.append(rec)
    out.write_text(json.dumps(dict(records=records), indent=1))
print("done", len(records), "errors", sum("error" in r for r in records))
