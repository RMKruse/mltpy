"""Uniform weight multiplier sweep: the MLE and the F-scale verdict are
invariant to w -> k·w, so any change in status or verdict is solver scale
dependence.

    PYTHONPATH=src .venv/bin/python research/solver-correctness-audit/scale_sweep.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import run_audit as ra

HERE = Path(__file__).resolve().parent


def main() -> None:
    warnings.simplefilter("ignore")
    reg = ra._regression_cases()
    fam = ra._family_cases()
    bases = [next(c for c in fam if c["name"] == "family_normal_exact"),
             next(c for c in reg if c["name"] == "160_offset_-0.5")]  # fmt: skip
    out = []
    for base in bases:
        n = base["y"].n if hasattr(base["y"], "n") else len(base["y"])
        for e in range(-8, 9, 2):
            case = dict(base, name=f"{base['name']}_w1e{e:+d}", group="scale",
                        weights=np.full(n, 10.0**e))  # fmt: skip
            for s in ra.SOLVERS:
                r = ra.fit(case, s, 0)
                f = r.get("final", {})
                row = {"base": base["name"], "log10_k": e, "solver": s,
                       "outcome": r["outcome"], "converged": r.get("converged"),
                       "verdict": f.get("verdict"), "F_ind": f.get("F_ind"),
                       "stationarity": f.get("stationarity"),
                       "primal_viol": f.get("primal_viol"),
                       "message": r.get("message", "")[:120]}  # fmt: skip
                out.append(row)
                print(f"{base['name']:22s} k=1e{e:+d} {s:12s} conv={row['converged']!s:5s} "
                      f"{row['verdict']!s:12s} F={ra._clean(row['F_ind'])} "
                      f"st={ra._clean(row['stationarity'])} pv={ra._clean(row['primal_viol'])}",
                      flush=True)  # fmt: skip
    (HERE / "scale_sweep.json").write_text(json.dumps(ra._clean(out), indent=1))


if __name__ == "__main__":
    main()
