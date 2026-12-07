"""#267: kink status of the lowest candidate on the affected fits.

Refits every (design, solver) of ``results/candidates.jsonl`` whose returned
F lies more than 1e-6 per unit weight above the lowest usable candidate, and
records, for that lowest candidate and for the returned point, how many
positive-weight exact rows lie within the test checker's kink band
(``KINK_BAND`` = 1e-8) and the smallest ``|h|`` over exact rows. The point is
captured by wrapping ``verify``, whose evidence ``_candidate_rank`` receives.
``None`` means the candidate was ranked on evidence that ``verify`` did not
produce in this call (the point is unknown).

Usage (single-threaded BLAS, from the repository root)::

    python research/laplace-kink-ranking/kink_status.py \
        results/candidates.jsonl > results/kink_status.jsonl
"""

from __future__ import annotations

import json
import sys
from typing import Any  # heterogeneous JSON records

import candidates as C  # sibling script: designs, harness and rank patch
import numpy as np

M = C.H.M
opt = C.opt
EVIDENCE: dict[int, Any] = {}
CASE: dict[str, Any] = {}
_orig_verify = opt.verify


def _verify(theta: Any, *a: Any, **k: Any) -> Any:
    ev = _orig_verify(theta, *a, **k)
    EVIDENCE[id(ev)] = np.array(theta, dtype=np.float64)
    return ev


def _rank(nll: float, evidence: Any) -> tuple[int, float]:
    r = C._orig_rank(nll, evidence)
    th = EVIDENCE.get(id(evidence))
    n_kink = min_h = None
    if th is not None and r[0] < 2:
        h = np.abs(M.S._exact_h(CASE["d"], th))
        h = h[np.isfinite(h)]
        n_kink, min_h = int(np.sum(~(h > M.S.KINK_BAND))), float(h.min())
    why = str(evidence.get("reason"))[:40]
    C.CALLS.append((float(nll), int(r[0]), why, n_kink, min_h))
    return r


opt.verify = _verify
opt._candidate_rank = _rank


def main() -> None:
    rows = [json.loads(line) for line in open(sys.argv[1])]
    want = set()
    for r in rows:
        if "calls" not in r or r["raised"]:
            continue
        usable = [nll for nll, c, _ in r["calls"] if c < 2]
        if usable and r["F"] - min(usable) > 1e-6:
            want.add((r["case"], r["route"]))
    designs = {d["name"]: d for d in C.H.all_designs()}
    for name, route in sorted(want):
        case = designs[name]
        C.CALLS.clear()
        EVIDENCE.clear()
        CASE["d"] = M._oracle_design(case)
        rec = M.fit(case, route)
        W = C.weight_sum(case)
        usable = [c for c in C.CALLS if c[1] < 2]
        lo = min(usable)
        ret = min((c for c in usable if abs(c[0] / W - rec["F"]) < 1e-12), default=None)
        out = {
            "case": name,
            "route": route,
            "gap": rec["F"] - lo[0] / W,
            "lo_class": lo[1],
            "lo_reason": lo[2],
            "lo_on_kink": lo[3],
            "lo_min_h": lo[4],
            "ret_on_kink": ret[3] if ret else None,
            "ret_min_h": ret[4] if ret else None,
        }
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
