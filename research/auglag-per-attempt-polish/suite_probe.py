"""pytest plugin: log every fit, its attempts and its auglag polishes (#228).

Load with ``-p suite_probe`` (this directory and the ``src`` under test on
``PYTHONPATH``). It changes no result; it only observes. One JSONL line per
``_optimize`` call goes to ``$MLTPY_PROBE_LOG``:

- ``nodeid``, ``index`` (the call's position within its test), ``solver``,
  ``polish``, ``interaction``, ``budget``;
- ``attempts`` (runs of the restart loop), ``selected`` (the zero-based
  attempt whose candidate was returned), ``n_restarts`` (failure retries);
- ``polishes``, ``polish_converged``, ``polish_accepted`` and
  ``polish_seconds``: calls of ``_polish_auglag``, how many of its Newton
  iterations converged, and how many returned a different candidate;
- ``verdict``, ``converged``, ``raw_success``, ``log_likelihood``, ``theta``,
  ``search`` (per-start statuses and objectives), ``seconds``;
- ``raised``: ``"Type: message"`` when the fit raised.

Every binding of ``_optimize`` is wrapped (``mltpy.optimizer`` and
``mltpy.model``; ``optimize`` resolves it through the module at call time).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np
import pytest

import mltpy.model as model_module
import mltpy.optimizer as opt

_LOG = os.environ.get("MLTPY_PROBE_LOG")
_state: dict[str, Any] = {"nodeid": None, "index": 0}
_stack: list[dict[str, Any]] = []
_ORIG_OPTIMIZE = opt._optimize
_ORIG_RESTART = opt._restart_loop
_ORIG_POLISH = opt._polish_auglag
_ORIG_ASP = opt.active_set_polish


def _emit(rec: dict[str, Any]) -> None:
    if _LOG:
        with open(_LOG, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


def _optimize(basis: Any, y: Any, *args: Any, **kwargs: Any) -> Any:
    # _optimize(basis, y, X, censoring, config, ...)
    config = kwargs.get("config", args[2] if len(args) > 2 else None)
    rec: dict[str, Any] = {
        "nodeid": _state["nodeid"],
        "index": _state["index"],
        "solver": getattr(config, "solver", "auglag"),
        "polish": getattr(config, "polish", True),
        "interaction": type(basis).__name__ == "InteractionBasis",
        "attempts": 0,
        "selected": None,
        "polishes": 0,
        "polish_converged": 0,
        "polish_accepted": 0,
        "polish_seconds": 0.0,
    }
    _state["index"] += 1
    _stack.append(rec)
    started = time.perf_counter()
    try:
        result = _ORIG_OPTIMIZE(basis, y, *args, **kwargs)
    except BaseException as exc:
        rec["raised"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        raise
    else:
        if result is not None and hasattr(result, "theta"):
            ver = getattr(result, "verification", None) or {}
            search = getattr(result, "search", None)
            rec.update(
                n_restarts=int(result.n_restarts),
                verdict=ver.get("verdict"),
                converged=bool(result.converged),
                raw_success=bool(result.raw_success),
                log_likelihood=float(result.log_likelihood),
                theta=[float(v) for v in np.ravel(result.theta)],
                message=str(result.solver_message)[:300],
                budget=None if search is None else search.budget,
                search=None
                if search is None
                else {
                    "statuses": list(search.statuses),
                    "objectives": [float(v) for v in search.objectives],
                },
            )
        return result
    finally:
        rec["seconds"] = time.perf_counter() - started
        _stack.pop()
        _emit(rec)


def _restart_loop(
    theta_init: Any, config: Any, perturb_fn: Any, run_fn: Any, *args: Any, **kw: Any
) -> Any:
    produced: list[Any] = []

    def run(t: Any) -> Any:
        try:
            out = run_fn(t)
        except BaseException:
            produced.append(None)
            raise
        produced.append(out)
        return out

    best = _ORIG_RESTART(theta_init, config, perturb_fn, run, *args, **kw)
    if _stack:
        rec = _stack[-1]
        rec["attempts"] += len(produced)
        rec["selected"] = next(
            (i for i, r in enumerate(produced) if r is best[0]), None
        )
    return best


def _active_set_polish(*args: Any, **kwargs: Any) -> Any:
    out = _ORIG_ASP(*args, **kwargs)
    if _stack and out.converged:
        _stack[-1]["polish_converged"] += 1
    return out


def _polish_auglag(result: Any, *args: Any, **kwargs: Any) -> Any:
    started = time.perf_counter()
    out = _ORIG_POLISH(result, *args, **kwargs)
    if _stack:
        rec = _stack[-1]
        rec["polishes"] += 1
        rec["polish_accepted"] += int(out is not result)
        rec["polish_seconds"] += time.perf_counter() - started
    return out


def pytest_configure(config: pytest.Config) -> None:
    opt._optimize = _optimize
    model_module._optimize = _optimize
    opt._restart_loop = _restart_loop
    opt._polish_auglag = _polish_auglag
    opt.active_set_polish = _active_set_polish


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: Any) -> Any:
    _state["nodeid"] = item.nodeid
    _state["index"] = 0
    yield
    _state["nodeid"] = None
