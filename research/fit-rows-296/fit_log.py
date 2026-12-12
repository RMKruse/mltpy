"""pytest plugin: log every fit's theta bytes and every library-gate verdict.

Run with ``PYTHONPATH=research/fit-rows-296 FIT_LOG=<file>.jsonl pytest tests/
-p fit_log``.

* ``kind = "fit"``: one line per ``optimizer._optimize_held`` return (each
  ``fit``, profile refit and solver fallback), with the full theta bytes (hex),
  its verification verdict, the solver that produced it and whether a
  ``lower`` / ``upper`` bound falls on a coefficient ``fixed_params`` pins.
* ``kind = "gate"``: one line per ``mltpy.optimizer.verify`` call (optimizer
  imports it by name), with the judged theta bytes and the verdict.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

_LOG = os.environ["FIT_LOG"]


def _hex(theta: Any) -> str:
    a = np.ascontiguousarray(np.asarray(theta, dtype=np.float64))
    return a.tobytes().hex()


def _write(rec: dict[str, Any]) -> None:
    with open(_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _test() -> str:
    return os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]


def pytest_configure(config: Any) -> None:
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

    orig_held = opt._optimize_held

    def bound_and_pin(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        """A ``lower`` / ``upper`` bound on a coefficient ``fixed_params`` pins."""
        basis = args[0] if args else kwargs["basis"]
        config = args[4] if len(args) > 4 else kwargs.get("config")
        if config is None or not config.fixed_params or not hasattr(basis, "order"):
            return False
        pinned = {int(i) for i in config.fixed_params}
        return (config.lower is not None and 0 in pinned) or (
            config.upper is not None and basis.order in pinned
        )

    def held(*args: Any, **kwargs: Any) -> Any:
        flag = bound_and_pin(args, kwargs)
        res = orig_held(*args, **kwargs)
        ver = getattr(res, "verification", None) or {}
        _write(
            {
                "kind": "fit",
                "test": _test(),
                "theta": _hex(res.theta),
                "verdict": ver.get("verdict") if isinstance(ver, dict) else None,
                "solver": getattr(res, "solver", None),
                "bound_and_pin": flag,
            }
        )
        return res

    opt._optimize_held = held
