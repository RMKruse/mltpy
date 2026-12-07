"""#258: the #255 witness under 8 data seeds, one tree.

Usage (single-threaded BLAS):

    PYTHONPATH=<tree>/src python research/trust-constr-polish-widening/witness.py \
        <label> <out.jsonl>

The witness is #255's 4×2, n = 1000, unscaled, unweighted max-extreme-value
interaction fit, where trust-constr hit ``maxiter`` on all four attempts and
was rejected. Seed 20261031 is #255's own data (``fit-phase-baseline``'s
``_ia_data``); seeds 20261032–20261038 redraw it with the same generator.
Each seed is fitted with trust-constr and with auglag (the F reference) at
``random_state=0``, and judged by the library gate and the test checker's
``accept`` through #255's ``measure.checker``. Which design trust-constr
fails on is sensitive to last-bit changes in its data (#238), so only the
counts carry weight.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "measure255", HERE.parent / "interaction-trust-constr-hessian/measure.py"
)
assert spec is not None and spec.loader is not None
M = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = M
spec.loader.exec_module(M)

SEEDS = tuple(range(20261031, 20261039))
N, OY, OX, DIST = 1000, 4, 2, "max_extreme_value"


def data(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)  # the generator of ``_ia_data``
    X = rng.uniform(-1, 1, (N, 1))
    y = np.clip(rng.normal(0.4 * X[:, 0], 1), -3.9, 3.9)
    return {"y": y, "X": X, "Xs": None, "w": None, "oy": OY, "ox": OX, "n": N}


def main() -> None:
    label, out = sys.argv[1], Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write(json.dumps({"env": {**M.env_info(), "label": label}}) + "\n")
        for seed in SEEDS:
            d = data(seed)
            for route in ("library", "auglag"):
                rec = {"seed": seed, **M.fit_one(d, DIST, route)}
                rec.pop("theta", None)
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
                print(
                    seed,
                    route,
                    rec.get("raised") or rec.get("verdict"),
                    rec.get("checker", {}).get("accepted"),
                    f"F={rec.get('F')}",
                    f"t={rec['time_s']:.2f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
