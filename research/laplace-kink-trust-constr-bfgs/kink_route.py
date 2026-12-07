"""#265 R-parity gate: a pytest plugin that puts Laplace kink fits on BFGS.

Inside ``_optimize_scipy`` (the shift path) with ``base_distribution ==
"laplace"`` and at least one positive-weight finite exact response (a
*Laplace kink fit*, ``GLOSSARY.md``), every trust-constr ``minimize`` call
gets ``hess=None`` and SciPy's default barrier. Censored-only Laplace fits
keep the exact Hessian. Nothing else changes. Run (from the tree under test)::

    PYTHONPATH=<tree>/src:research/laplace-kink-trust-constr-bfgs \
        pytest tests/test_vcov.py -k SingularHessianFollowsR -p kink_route
"""

from __future__ import annotations

from typing import Any

import numpy as np

import mltpy.optimizer as opt
from mltpy.variables import CensoredData

_STATE = {"kink": False, "kink_calls": 0, "censored_only_calls": 0, "laplace": False}
_orig_minimize = opt.minimize
_orig_optimize_scipy = opt._optimize_scipy


def _is_kink_fit(y: Any, weights: Any) -> bool:
    exact = y.exact if isinstance(y, CensoredData) else np.asarray(y, float)
    keep = np.isfinite(exact)
    if weights is not None:
        keep &= np.asarray(weights) > 0
    return bool(np.any(keep))


def _optimize_scipy(**kw: Any) -> Any:
    laplace = kw.get("base_distribution") == "laplace"
    _STATE["laplace"] = laplace
    _STATE["kink"] = laplace and _is_kink_fit(kw["y"], kw.get("weights"))
    try:
        return _orig_optimize_scipy(**kw)
    finally:
        _STATE["laplace"] = _STATE["kink"] = False


def _minimize(fun: Any, x0: Any, *args: Any, **kw: Any) -> Any:
    if kw.get("method") == "trust-constr" and _STATE["laplace"]:
        if _STATE["kink"]:
            kw["hess"] = None
            opts = dict(kw.get("options") or {})
            opts.pop("initial_barrier_parameter", None)
            kw["options"] = opts
            _STATE["kink_calls"] += 1
        else:
            _STATE["censored_only_calls"] += 1
    return _orig_minimize(fun, x0, *args, **kw)


def pytest_configure(config: Any) -> None:
    opt.minimize = _minimize
    opt._optimize_scipy = _optimize_scipy


def pytest_terminal_summary(terminalreporter: Any) -> None:
    terminalreporter.write_line(
        f"kink_route: {_STATE['kink_calls']} Laplace kink trust-constr calls on BFGS, "
        f"{_STATE['censored_only_calls']} censored-only calls on the Hessian"
    )
