"""Untruncated corpus cases from the linear start and the data-driven start (#234).

Usage (from the repo root, single-threaded BLAS):

    PYTHONPATH=src python research/truncated-search-default/untruncated_corpus.py \
        <solver> <out.json>

Covers the untruncated mandatory-corpus cases that the exact-response port of
``.mlt_start`` reproduces: shift or covariate-free, unscaled, no interaction
basis, every response exact (9 of the 224 untruncated cases). Each case is
fitted at K = 1 (``random_state=0``) from the package (linear) start and from
the data-driven start; each point is checked by the corpus's independent oracle.
"""

import json
import signal
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solver-mandatory-corpus"))
sys.path.insert(0, str(HERE))
import run as A  # noqa: E402
from mlt_start import r_start  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy.optimizer import OptimizerConfig  # noqa: E402

solver, out = sys.argv[1], Path(sys.argv[2])
KEYS = ("X", "censoring", "base_distribution", "weights", "offset", "scaling")


class Timeout(Exception):
    pass


def alarm(*_):
    raise Timeout


signal.signal(signal.SIGALRM, alarm)
records = []
for row in A.manifest()["cases"]:
    if "trunc" in json.dumps(row):
        continue
    case = A.build(row)
    if case.get("kind") == "interaction" or case.get("scaling") is not None:
        continue
    try:
        start = r_start(case)
    except ValueError:  # censored responses: not covered by the port
        continue
    kw = {k: case[k] for k in KEYS if case.get(k) is not None}
    prob = A.problem(case, A.anchor_for(case))
    cfg = OptimizerConfig(solver=solver, random_state=0)
    for label in ("package", "r_start"):
        rec = dict(case=row["name"], solver=solver, start=label, dist=case["base_distribution"])
        t0 = time.perf_counter()
        signal.alarm(300)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if label == "package":
                    r = opt.optimize(case["basis"], case["y"], config=cfg, **kw)
                else:
                    r = opt._optimize(
                        case["basis"], case["y"], config=cfg, theta_start=start.copy(), **kw
                    )
            signal.alarm(0)
            chk = A.checked(prob, r.theta)
            rec.update(
                F_ind=float(prob.f_ind(np.asarray(r.theta)) / prob.W),
                converged=bool(r.converged),
                verdict=chk["verdict"],
                n_iter=int(r.n_iter),
                n_restarts=int(r.n_restarts),
                theta=np.asarray(r.theta).tolist(),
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
