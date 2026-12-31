"""pytest plugin: the gate before and after #332 on the same inputs, at every call.

Run with ``GATE_BASE`` naming the base ``_convergence.py``::

    git show 3f9521d:src/mltpy/_convergence.py > /tmp/base_convergence.py
    GATE_BASE=/tmp/base_convergence.py GATE_LOG=<fresh dir>/gate \
    PYTHONPATH=src:research/threshold-sweep-332 pytest tests/ -p gate_diff
    python research/threshold-sweep-332/report.py <fresh dir>

Every ``verify`` and ``verify_kink`` call of the suite, the library's own and the
tests' direct ones, also runs the base function on the same arguments. The two
records are compared as bytes: every key, array, float and message. The library
goes on with the new record. A before/after log of two suite runs has noise from
unseeded fits and shared fixtures; this comparison has none.

The base module's ``linprog`` and ``lsq_linear`` follow the library's, so a test
that replaces one of them replaces it for both. Worker ``gwN`` appends to
``$GATE_LOG.gwN.jsonl``.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
from collections.abc import Callable
from typing import Any

import numpy as np

_LOG = f"{os.environ['GATE_LOG']}.{os.environ.get('PYTEST_XDIST_WORKER', 'main')}.jsonl"


def _differences(a: Any, b: Any, path: str = "") -> list[str]:
    """Paths at which two records differ, bit for bit."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: only base" for k in a.keys() - b.keys()]
        out += [f"{path}/{k}: only new" for k in b.keys() - a.keys()]
        for k in a.keys() & b.keys():
            out += _differences(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, (float, np.ndarray, np.generic)):
        x, y = np.asarray(a), np.asarray(b)
        same = (x.dtype, x.shape, x.tobytes()) == (y.dtype, y.shape, y.tobytes())
        return [] if same else [path]
    return [] if type(a) is type(b) and a == b else [path]


def _call(f: Callable[..., Any], args: Any, kwargs: Any) -> tuple[Any, Any]:
    try:
        return f(*args, **kwargs), None
    except Exception as exc:  # noqa: BLE001 - compared, then raised again
        return {"raised": f"{type(exc).__name__}: {exc}"}, exc


def pytest_configure(config: Any) -> None:
    import mltpy._convergence as gate
    import mltpy.optimizer as opt

    spec = importlib.util.spec_from_file_location(
        "base_convergence", os.environ["GATE_BASE"]
    )
    assert spec is not None and spec.loader is not None
    base: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.linprog = lambda *a, **k: gate.linprog(*a, **k)
    base.lsq_linear = lambda *a, **k: gate.lsq_linear(*a, **k)

    def compared(name: str) -> Callable[..., Any]:
        new_f, base_f = getattr(gate, name), getattr(base, name)

        @functools.wraps(new_f)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            old, _ = _call(base_f, args, kwargs)
            new, exc = _call(new_f, args, kwargs)
            rec = {
                "test": os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0],
                "gate": name,
                "base": old.get("verdict", old.get("raised")),
                "new": new.get("verdict", new.get("raised")),
                "reason": new.get("reason"),
                "qualification": new.get("constraint_qualification"),
                "thresholds_with_t_star": sum(
                    "t_star" in row for row in new.get("per_threshold", {}).values()
                ),
                "differences": sorted(_differences(old, new)),
            }
            with open(_LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if exc is not None:
                raise exc
            return new

        return wrapper

    for name in ("verify", "verify_kink"):
        wrapped = compared(name)
        setattr(gate, name, wrapped)
        setattr(opt, name, wrapped)
