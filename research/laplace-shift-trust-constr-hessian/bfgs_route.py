"""#259 criterion 5: a pytest plugin that puts Laplace shift trust-constr on BFGS.

Inside ``_optimize_scipy`` (the shift path) with ``base_distribution ==
"laplace"``, every trust-constr ``minimize`` call gets ``hess=None`` and
SciPy's default barrier, the ``bfgs`` route of ``measure.py``. Nothing else
changes. Run (from the tree under test)::

    PYTHONPATH=<tree>/src:research/laplace-shift-trust-constr-hessian \
        pytest tests/test_vcov.py -k "Laplace or laplace" -p bfgs_route
"""

from __future__ import annotations

from typing import Any

import mltpy.optimizer as opt

_STATE = {"laplace_shift": False, "calls": 0}
_orig_minimize = opt.minimize
_orig_optimize_scipy = opt._optimize_scipy


def _optimize_scipy(**kw: Any) -> Any:
    _STATE["laplace_shift"] = kw.get("base_distribution") == "laplace"
    try:
        return _orig_optimize_scipy(**kw)
    finally:
        _STATE["laplace_shift"] = False


def _minimize(fun: Any, x0: Any, *args: Any, **kw: Any) -> Any:
    if _STATE["laplace_shift"] and kw.get("method") == "trust-constr":
        kw["hess"] = None
        opts = dict(kw.get("options") or {})
        opts.pop("initial_barrier_parameter", None)
        kw["options"] = opts
        _STATE["calls"] += 1
    return _orig_minimize(fun, x0, *args, **kw)


def pytest_configure(config: Any) -> None:
    opt.minimize = _minimize
    opt._optimize_scipy = _optimize_scipy


def pytest_terminal_summary(terminalreporter: Any) -> None:
    terminalreporter.write_line(
        f"bfgs_route: {_STATE['calls']} Laplace shift trust-constr calls on BFGS"
    )
