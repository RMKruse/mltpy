"""Compare public prediction time/allocations with #218's parent method.

Run from the repository root with PYTHONPATH=src and BLAS thread limits set to 1:
python research/prediction-baseline/compare_interaction_contraction.py --out FILE
"""

from __future__ import annotations

import argparse
import ast
import json
import statistics
import subprocess
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from types import MethodType
from typing import cast

import harness as h
import numpy as np
from numpy.typing import NDArray

import mltpy.model as mm
from mltpy import BernsteinBasis, ConditionalTransformationModel, InteractionBasis


def original_predict(base: str) -> Callable[..., NDArray[np.float64]]:
    path = "src/mltpy/model.py"
    source = subprocess.check_output(["git", "show", f"{base}:{path}"], text=True)
    cls = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == "ConditionalTransformationModel"
    )
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "predict"
    )
    namespace = dict(vars(mm))
    exec(compile(ast.Module(body=[method], type_ignores=[]), path, "exec"), namespace)
    return cast(Callable[..., NDArray[np.float64]], namespace[method.name])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="dbc4798bfe7adcd3fbe40b9626f7e4b1a58491dd")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(218)
    x = rng.uniform(size=1000)
    y = rng.normal(2 * x - 1, 0.8)
    model = ConditionalTransformationModel(
        InteractionBasis(BernsteinBasis(6, (-6.0, 6.0)), BernsteinBasis(3, (0.0, 1.0))),
        optimizer_config=h.cfg(),
    ).fit(y, x)
    assert model.result_ is not None and model.result_.converged
    before = MethodType(original_predict(args.base), model)
    after = model.predict
    report = {
        "base": args.base,
        "environment": h.env(),
        "repetitions": 7,
        "fit": {"converged": True, "theta": model.theta_.tolist()},
        "cells": [],
    }
    for n in (1, 100, 100_000):
        y_new = rng.uniform(-3.0, 3.0, n)
        X_new = rng.uniform(size=(n, 1))
        for what in mm._VALID_WHAT:
            if what != "quantile":
                np.testing.assert_allclose(
                    after(y_new, X_new, what=what),
                    before(y_new, X_new, what=what),
                    rtol=1e-10,
                    atol=1e-12,
                )
        for what in ("distribution", "density"):
            # Warm both implementations; alternate order to reduce temporal bias.
            methods = [("before", before), ("after", after)]
            for _, method in methods:
                method(y_new, X_new, what=what)
            calls = 100 if n <= 100 else 1
            times: dict[str, list[float]] = {"before": [], "after": []}
            for rep in range(7):
                for name, method in methods[:: 1 if rep % 2 == 0 else -1]:
                    start = time.perf_counter()
                    for _ in range(calls):
                        method(y_new, X_new, what=what)
                    times[name].append(1000 * (time.perf_counter() - start) / calls)
            cell = {"n": n, "what": what, "calls_per_repetition": calls}
            for name, method in methods:
                cell[name] = {
                    "ms": times[name],
                    "median_ms": statistics.median(times[name]),
                }
                for cache in ("warm", "cold"):
                    h.clear_caches()
                    if cache == "warm":
                        method(y_new, X_new, what=what)
                    tracemalloc.start()
                    try:
                        output = method(y_new, X_new, what=what)
                        retained, peak = tracemalloc.get_traced_memory()
                    finally:
                        tracemalloc.stop()
                    assert output.shape == (n,)
                    cell[name][cache] = {
                        "peak_mib": peak / 2**20,
                        "retained_mib": retained / 2**20,
                    }
            report["cells"].append(cell)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
