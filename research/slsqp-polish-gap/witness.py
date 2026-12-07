"""#264: #255's witness design under 8 data seeds on SLSQP, one tree.

Usage (single-threaded BLAS, from the repository root):

    PYTHONPATH=<tree>/src python research/slsqp-polish-gap/witness.py \\
        <label> research/slsqp-polish-gap/results/witness_<label>.jsonl

The 4×2, n = 1000, max-extreme-value interaction fit on which trust-constr hit
``maxiter`` on every attempt (#255, #258), with the data of
``research/trust-constr-polish-widening/witness.py``. Route ``library`` is
SLSQP (``grid.py``'s patched model); route ``auglag`` is the default solver,
as the F reference.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("grid264", HERE / "grid.py")
assert spec is not None and spec.loader is not None
G = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = G
spec.loader.exec_module(G)
M = G.M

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
    slsqp_model = G.make_model
    with out.open("w") as fh:
        fh.write(json.dumps({"env": {**M.env_info(), "label": label}}) + "\n")
        for seed in SEEDS:
            d = data(seed)
            for route in ("library", "auglag"):
                # grid.py routes every model to SLSQP; the reference is auglag.
                M.make_model = slsqp_model if route == "library" else G.reference_model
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
