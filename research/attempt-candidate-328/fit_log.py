"""pytest plugin: log every fit's result bytes and every library-gate verdict.

Copy of ``research/interaction-design-327/fit_log.py`` for #328 (auglag
attempts finished in ``finish_attempt``, one candidate type). Each record also
holds auglag's diagnostics (KKT residual, rho, outer iterations, multipliers,
reported constraint rows), since #328 moves where they are assembled.

Run with ``PYTHONPATH=<tree>/src:research/attempt-candidate-328
FIT_LOG=<dir>/fits pytest tests/ -p fit_log``: worker ``gwN`` appends to
``<dir>/fits.gwN.jsonl`` (``.main`` without xdist). Start each run in a fresh
directory. ``diff.py`` reads a run as the glob ``<dir>/fits.*.jsonl``.

* ``kind = "fit"``: one line per *outermost* ``optimizer._optimize`` call
  (``optimize``, ``fit``, each profile refit). Recorded as raw bytes (hex):
  θ, the original log-likelihood, every search record (radius, start,
  status, objective) of ``search`` and ``fallback_search``; plus the
  verdict, solver, seed, counts, message, ``interaction`` and auglag's
  diagnostics.
* ``kind = "gate"``: one line per ``mltpy.optimizer.verify`` call (optimizer
  imports it by name), with the judged θ bytes and the verdict.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

_LOG = (
    os.environ["FIT_LOG"] + "." + os.environ.get("PYTEST_XDIST_WORKER", "main")
) + ".jsonl"
_DEPTH = [0]


def _hex(value: Any) -> str | None:
    if value is None:
        return None
    a = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
    return a.tobytes().hex()


def _search(diag: Any) -> Any:
    if diag is None:
        return None
    return {
        "radii": _hex(diag.radii),
        "starts": [_hex(s) for s in diag.starts],
        "statuses": list(diag.statuses),
        "objectives": _hex(diag.objectives),
    }


def _write(rec: dict[str, Any]) -> None:
    with open(_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _test() -> str:
    return os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]


def record(res: Any) -> dict[str, Any]:
    ver = getattr(res, "verification", None) or {}
    seed = getattr(res, "random_seed", None)
    return {
        "theta": _hex(res.theta),
        "loglik": _hex(res.log_likelihood),
        "verdict": ver.get("verdict") if isinstance(ver, dict) else None,
        "solver": getattr(res, "solver", None),
        "seed": None if seed is None else str(seed),
        "n_iter": res.n_iter,
        "n_restarts": res.n_restarts,
        "converged": bool(res.converged),
        "raw_status": None if res.raw_status is None else str(res.raw_status),
        "raw_success": None if res.raw_success is None else bool(res.raw_success),
        "message": str(res.solver_message),
        "n_outer_iter": res.n_outer_iter,
        "kkt_residual": _hex(res.kkt_residual),
        "rho_final": _hex(res.rho_final),
        "mu_ineq": _hex(res.mu_ineq),
        "lambda_eq": _hex(res.lambda_eq),
        "A_ineq": _hex(res.constraint_A_ineq),
        "C_eq": _hex(res.constraint_C_eq),
        "search": _search(getattr(res, "search", None)),
        "fallback_search": _search(getattr(res, "fallback_search", None)),
    }


def pytest_configure(config: Any) -> None:
    import mltpy.model as model
    import mltpy.optimizer as opt
    from mltpy.basis import InteractionBasis

    orig_verify = opt.verify

    def verify(theta: Any, *args: Any, **kwargs: Any) -> Any:
        rec = orig_verify(theta, *args, **kwargs)
        _write(
            {
                "kind": "gate",
                "test": _test(),
                "theta": _hex(theta),
                "verdict": rec.get("verdict"),
            }
        )
        return rec

    opt.verify = verify

    orig = opt._optimize

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        basis = args[0] if args else kwargs.get("basis")
        _DEPTH[0] += 1
        try:
            res = orig(*args, **kwargs)
        finally:
            _DEPTH[0] -= 1
        if _DEPTH[0] == 0:
            _write(
                {
                    "kind": "fit",
                    "test": _test(),
                    "interaction": isinstance(basis, InteractionBasis),
                    **record(res),
                }
            )
        return res

    opt._optimize = wrapped
    model._optimize = wrapped
