"""Shared designs and instrumentation for the scaled support-row trust-constr probe.

Designs extend the sparse support-row probe's scaled generator
(``research/trust-constr-sparse-probe/probe_scaled.py``): seed 0 reproduces its
exact draw.  ``instrument_sqp`` swaps an in-process copy of SciPy's
``equality_constrained_sqp`` that only *records* merit-function quantities; the
arithmetic is unchanged (``self_check`` in ``run.py`` compares the returned θ
bit for bit with and without it).  The installed SciPy is never modified.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import scipy.optimize._trustregion_constr.equality_constrained_sqp as _eq
import scipy.optimize._trustregion_constr.tr_interior_point as _tip
from scipy.optimize import BFGS

import mltpy.optimizer as opt
from mltpy.basis import BernsteinBasis
from mltpy.variables import CensoringType

# Any: heterogeneous JSON-like evidence records.
type Record = dict[str, Any]

ORDER = 6
OFFSETS = ("zero", "pos", "neg", "varying")


def design(rows: str, offset: str, n: int, seed: int) -> Record:
    """One audit case in the ``run_audit`` case format.

    ``rows="scaled"``: shift X ~ N(0, I_2) plus scaling x_s ~ N(0, 1), so the
    exponential support rows θ_b[0]·exp(0.5·x_s,i·γ) + x_i·β ≥ −offset_i are
    nonlinear in γ.  ``rows="linear"``: the same draw without the scaling
    term (linear support rows), as the control.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    xs = rng.normal(size=(n, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.3 * xs[:, 0]))
    off = {
        "zero": None,
        "pos": np.full(n, 0.5),
        "neg": np.full(n, -0.5),
        "varying": np.random.default_rng(1000 + seed).normal(0.0, 0.3, n),
    }[offset]
    return {
        "name": f"{rows}_{offset}_n{n}_s{seed}",
        "group": "scaled-support" if rows == "scaled" else "linear-control",
        "rows": rows,
        "offset_kind": offset,
        "n": n,
        "seed": seed,
        "basis": BernsteinBasis(ORDER, (0.0, float(y.max()) * 1.01)),
        "y": y,
        "X": X,
        "scaling": xs if rows == "scaled" else None,
        "offset": off,
        "censoring": CensoringType.NONE,
        "base_distribution": "exponential",
    }


LOG: list[list[Any]] = []
_ORIGINAL_SQP = _tip.equality_constrained_sqp


def _instrumented_sqp() -> Any:
    src = inspect.getsource(_eq)
    hook = "        reduction_ratio = actual_reduction / predicted_reduction\n"
    soc = (
        "            reduction_ratio_soc = actual_reduction_soc / predicted_reduction\n"
    )
    if src.count(hook) != 1 or src.count(soc) != 1:
        raise RuntimeError("SciPy SQP source changed; instrumentation hooks not found")
    src = src.replace(
        hook,
        hook + "        _rec = [reduction_ratio, penalty, "
        "norm(b_next - linearized_constr), None, quadratic_model, vpred, "
        "x.copy(), trust_radius]\n"
        "        _LOG.append(_rec)\n",
    ).replace(soc, soc + "            _rec[3] = reduction_ratio_soc\n")
    ns: dict[str, Any] = {"__name__": _eq.__name__, "_LOG": LOG}
    exec(compile(src, _eq.__file__, "exec"), ns)  # noqa: S102 - local probe copy
    return ns["equality_constrained_sqp"]


@contextmanager
def instrument_sqp() -> Iterator[list[list[Any]]]:
    """Record (ratio, penalty, linearisation error, SOC ratio, model, vpred, z, Δ)."""
    _tip.equality_constrained_sqp = _instrumented_sqp()
    LOG.clear()
    try:
        yield LOG
    finally:
        _tip.equality_constrained_sqp = _ORIGINAL_SQP


@contextmanager
def trust_constr_route(jac: str, hess: str) -> Iterator[list[Record]]:
    """Route trust-constr calls; record one entry per ``minimize`` call.

    ``jac="sparse"`` is the CSR route agreed in the resource contract
    (``sparse_jacobian=True``, pinned ``AugmentedSystem``); ``"dense"`` is
    production.  ``hess="bfgs"`` replaces the exact objective Hessian with
    SciPy's BFGS (the production route for exponential interval data) and
    keeps production's ``initial_barrier_parameter``.
    """
    calls: list[Record] = []
    orig_min = opt.minimize

    def spy(fun: Any, x0: Any, **kw: Any) -> Any:
        if kw.get("method") != "trust-constr":
            return orig_min(fun, x0, **kw)
        kw = dict(kw)
        o = dict(kw.get("options") or {})
        if jac == "sparse":
            o["sparse_jacobian"] = True
            o["factorization_method"] = "AugmentedSystem"
        if hess == "bfgs":
            kw["hess"] = BFGS()
        kw["options"] = o
        start = len(LOG)
        r = orig_min(fun, x0, **kw)
        calls.append({"result": r, "log": LOG[start:]})
        return r

    opt.minimize = spy
    try:
        yield calls
    finally:
        opt.minimize = orig_min


def mechanism_summary(log: list[list[Any]], n_theta: int, n_params: int) -> Record:
    """Merit-function diagnostics of one trust-constr call."""
    if not log:
        return {"sqp_iterations": 0}
    rejected = [r for r in log if r[0] < 1e-8]
    jump = next((r for r in log if r[1] > 1e6), None)
    out: Record = {
        "sqp_iterations": len(log),
        "raw_rejected": len(rejected),
        "soc_tried": sum(r[3] is not None for r in log),
        "soc_rescued": sum(r[3] is not None and r[3] >= 1e-8 for r in log),
        "max_penalty": float(max(r[1] for r in log)),
        "median_linearisation_error_rejected": (
            float(np.median([r[2] for r in rejected])) if rejected else None
        ),
        "final_trust_radius": float(log[-1][7]),
    }
    if jump is not None:
        theta = np.asarray(jump[6][:n_theta])
        out["penalty_jump"] = {
            "sqp_index": next(i for i, r in enumerate(log) if r is jump),
            "penalty": float(jump[1]),
            "quadratic_model": float(jump[4]),
            "vpred": float(jump[5]),
            "min_theta_b_gap": float(np.diff(theta[:n_params]).min()),
            "theta": theta.tolist(),
        }
    return out
