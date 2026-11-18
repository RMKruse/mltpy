"""How often does a K = 5 search reach the witness's lower basin? (#209)

Usage (from the repo root, single-threaded BLAS):

    PYTHONPATH=src python research/truncated-search-default/witness_sweep.py \
        <package|radii2|radii_wide> <solver> <n_seeds>

Refits ``features_27_s1`` with ``search_budget=5, random_state=s`` for
``s = 0 … n_seeds − 1``. "hit" means the best verified F = NLL/n is within 1e-6
of −0.335036629398. ``literal_warn`` counts runner-up gaps above 1e-4;
``distinct2`` counts searches with ≥ 2 distinct verified objectives (the
adopted warning trigger). ``radii2`` and ``radii_wide`` replace the radii.
"""

import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solver-mandatory-corpus"))
import run as A  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy.optimizer import OptimizerConfig, optimize  # noqa: E402

TARGET = -0.335036629398
KEYS = ("X", "censoring", "base_distribution", "weights", "offset", "scaling")
mode, solver, n_seeds = sys.argv[1], sys.argv[2], int(sys.argv[3])
if mode == "radii2":
    opt._SEARCH_RADII = (0.2, 0.2, 2.0, 2.0)
elif mode == "radii_wide":
    opt._SEARCH_RADII = (0.1, 0.1, 1.0, 3.0)

row = next(r for r in A.manifest()["cases"] if r["name"] == "features_27_s1")
case = A.build(row)
kw = {k: case[k] for k in KEYS if case.get(k) is not None}
n = 100
out = []
for s in range(n_seeds):
    rec: dict = dict(seed=s)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = OptimizerConfig(solver=solver, search_budget=5, random_state=s)
            r = optimize(case["basis"], case["y"], config=cfg, **kw)
        d = r.search
        F = -r.log_likelihood / n
        pairs = list(zip(d.objectives, d.statuses))
        rec.update(
            F=F,
            converged=bool(r.converged),
            hit=bool(abs(F - TARGET) < 1e-6),
            distinct=d.distinct_verified_objectives,
            gap=None if d.runner_up_gap is None else d.runner_up_gap / n,
            statuses=list(d.statuses),
            hit_starts=[
                i
                for i, (o, st) in enumerate(pairs)
                if st == "verified" and abs(o / n - TARGET) < 1e-6
            ],
        )
    except Exception as exc:  # recorded, not hidden
        rec["error"] = repr(exc)[:120]
    out.append(rec)

summary = dict(
    mode=mode,
    solver=solver,
    seeds=len(out),
    hits=sum(r.get("hit", False) for r in out),
    literal_warn=sum((r.get("gap") or 0) > 1e-4 for r in out),
    distinct2=sum(r.get("distinct", 0) >= 2 for r in out),
    errors=sum("error" in r for r in out),
)
print(json.dumps(summary))
dest = HERE / "results" / f"witness_{mode}_{solver}.json"
dest.write_text(json.dumps(dict(summary=summary, runs=out), indent=1))
