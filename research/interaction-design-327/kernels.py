"""Evaluate the interaction likelihood on a grid, on either side of #327.

Run once per tree, choosing it by ``PYTHONPATH``::

    PYTHONPATH=<tree>/src python kernels.py OUT.json

Before #327 the free kernels (``_interaction_nll``,
``_interaction_nll_and_grad``, ``_hessian_interaction``,
``_score_matrix_interaction``, ``_ll_interaction_none``) are called; after
it, the design's methods. Every output is recorded as raw bytes (hex), and
every error as its type and message, so ``compare_kernels.py`` can check bit
identity. The grid crosses 8 distributions (the 7 bases and the Laplace
smooth part), 3 weightings (none, positive, some zero), offset on/off,
scaling on/off and 3 θ (monotone, monotone and lifted, one column
decreasing), on two seeds.
"""

from __future__ import annotations

import itertools
import json
import sys
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

import mltpy.likelihood as L
from mltpy.basis import BernsteinBasis, InteractionBasis

NEW = hasattr(L._InteractionDesign, "nll_and_grad")
DISTS = [
    "normal",
    "logistic",
    "min_extreme_value",
    "max_extreme_value",
    "exponential",
    "laplace",
    "cauchy",
    "laplace_smooth",
]
N = 30


def _ops(name: str) -> Any:
    return L._LAPLACE_SMOOTH_OPS if name == "laplace_smooth" else L._get_dist(name)


def _hex(value: Any) -> str:
    return np.ascontiguousarray(np.asarray(value, dtype=np.float64)).tobytes().hex()


def _run(fn: Callable[[], Any]) -> dict[str, Any]:
    try:
        with np.errstate(all="ignore"):
            out = fn()
    except Exception as exc:  # record every error: type and message
        return {"error": type(exc).__name__, "message": str(exc)}
    if isinstance(out, tuple):
        return {"value": _hex(out[0]), "grad": _hex(out[1])}
    return {"value": _hex(out)}


def evaluate(case: dict[str, Any]) -> dict[str, Any]:
    basis, y, X = case["basis"], case["y"], case["X"]
    w, off, S, theta = case["weights"], case["offset"], case["scaling"], case["theta"]
    dist = _ops(case["dist"])
    if NEW:
        design = L._InteractionDesign.build(basis, y, X, w, off, S)
        return {
            "ll": _run(lambda: design.log_likelihood(theta, dist)),
            "nll": _run(lambda: design.nll(theta, dist)),
            "nll_and_grad": _run(lambda: design.nll_and_grad(theta, dist)),
            "hessian": _run(lambda: design.hessian(theta, dist)),
            "score_rows": _run(lambda: design.score_rows(theta, dist)),
        }
    kron = L._InteractionDesign.build(basis, y, X, w)
    kw = {"weights": w, "offset": off, "scaling": S}

    def ll() -> float:
        result = L._ll_interaction_none(kron, theta, dist, **kw)
        L._check_finite_ll(result)
        return float(result)

    def scores() -> Any:
        result = L._score_matrix_interaction(kron, theta, dist, **kw)
        if not np.all(np.isfinite(result)):
            raise L.InfeasibleParameterError(
                "score_matrix() produced non-finite entries for InteractionBasis."
            )
        return result

    return {
        "ll": _run(ll),
        "nll": _run(lambda: L._interaction_nll(kron, theta, dist, **kw)),
        "nll_and_grad": _run(
            lambda: L._interaction_nll_and_grad(kron, theta, dist, **kw)
        ),
        "hessian": _run(lambda: L._hessian_interaction(kron, theta, dist, **kw)),
        "score_rows": _run(scores),
    }


def cases() -> list[dict[str, Any]]:
    out = []
    basis = InteractionBasis(
        BernsteinBasis(3, (0.0, 1.0)), BernsteinBasis(1, (-4.0, 4.0))
    )
    grid = itertools.product(
        [11, 12],
        DISTS,
        ["none", "positive", "zero"],
        [False, True],
        [False, True],
        ["monotone", "lifted", "decreasing"],
    )
    for seed, dist, weighting, offset, scaling, shape in grid:
        rng = np.random.default_rng(seed)
        y = np.sort(rng.uniform(0.05, 0.95, N))
        X = rng.normal(size=(N, 1))
        xs = rng.normal(size=(N, 1))
        weights = None
        if weighting != "none":
            weights = rng.integers(1, 4, N).astype(np.float64)
            if weighting == "zero":
                weights[::4] = 0.0
        Theta = np.c_[np.linspace(-1.2, 1.4, 4), np.linspace(-0.9, 1.9, 4)]
        if shape == "lifted":
            Theta = Theta + 2.5
        elif shape == "decreasing":
            Theta[:, 1] = Theta[::-1, 1]
        theta = Theta.ravel()
        if scaling:
            theta = np.r_[theta, -0.25]
        key = f"{seed}-{dist}-{weighting}-{offset}-{scaling}-{shape}"
        out.append(
            {
                "key": key,
                "basis": basis,
                "y": y,
                "X": X,
                "weights": weights,
                "offset": rng.normal(scale=0.1, size=N) if offset else None,
                "scaling": xs if scaling else None,
                "theta": theta,
                "dist": dist,
            }
        )
    return out


def main() -> None:
    warnings.simplefilter("ignore")
    result = {c["key"]: evaluate(c) for c in cases()}
    with open(sys.argv[1], "w") as f:
        json.dump({"new": NEW, "results": result}, f)


if __name__ == "__main__":
    main()
