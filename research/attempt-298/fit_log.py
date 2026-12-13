"""pytest plugin: log every fit's result bytes and every library-gate verdict.

Copy of ``research/problem-run-297/fit_log.py`` for #298 that also records
the raw SciPy / auglag status and success of each fit.

Run with ``PYTHONPATH=<tree>/src:research/attempt-298 FIT_LOG=<f>.jsonl
pytest tests/ -p fit_log`` (start each run on a fresh file: it appends).

* ``kind = "fit"``: one line per *outermost* ``optimizer._optimize`` call
  (``optimize``, ``fit``, each profile refit), so the ADR 0016 fallback, which
  re-entered ``_optimize`` before #297, is logged inside its fit on both
  trees. Recorded as raw bytes (hex): θ, the original log-likelihood, every
  search record (radius, start, status, objective) of ``search`` and
  ``fallback_search``; plus the verdict, solver, seed, counts and message.
* ``kind = "gate"``: one line per ``mltpy.optimizer.verify`` call (optimizer
  imports it by name), with the judged θ bytes and the verdict.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

_LOG = os.environ["FIT_LOG"]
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
        "search": _search(getattr(res, "search", None)),
        "fallback_search": _search(getattr(res, "fallback_search", None)),
    }


def pytest_configure(config: Any) -> None:
    import mltpy.model as model
    import mltpy.optimizer as opt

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
        _DEPTH[0] += 1
        try:
            res = orig(*args, **kwargs)
        finally:
            _DEPTH[0] -= 1
        if _DEPTH[0] == 0:
            _write({"kind": "fit", "test": _test(), **record(res)})
        return res

    opt._optimize = wrapped
    model._optimize = wrapped
