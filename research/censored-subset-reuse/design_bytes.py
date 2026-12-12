"""Bytes a fit's prepared designs hold, per benchmark workload (#220).

Counts every distinct array the caller-weight design and its solver-weight
``reweighted`` copy hold (shared arrays once), excluding the caller's own
``y``, ``X``, ``weights``, ``offset`` and ``scaling`` and the whole weight
vectors the truncation rows refer to (the fit holds both anyway).
"""

from __future__ import annotations

import dataclasses
import json
import sys
from typing import Any

import bench
import numpy as np

from mltpy import likelihood
from mltpy.optimizer import _solver_weights


def _arrays(obj: Any, seen: dict[int, int]) -> None:
    if isinstance(obj, np.ndarray):
        seen[id(obj)] = obj.nbytes
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            if f.name in ("y", "X", "weights", "offset", "scaling") and isinstance(
                obj, likelihood._CensoredDesign
            ):
                continue
            if f.name == "weights" and isinstance(obj, likelihood._TruncRows):
                continue  # the whole weight vector, which the fit holds anyway
            _arrays(getattr(obj, f.name), seen)


def main() -> None:
    captured: list[likelihood._CensoredDesign] = []
    original = likelihood._CensoredDesign.build.__func__  # type: ignore[attr-defined]

    def build(cls: Any, *args: Any) -> Any:
        design = original(cls, *args)
        captured.append(design)
        return design

    likelihood._CensoredDesign.build = classmethod(build)  # type: ignore[assignment]
    out = {}
    for name, make in bench.WORKLOADS.items():
        captured.clear()
        make()()
        design = captured[0]
        n = design.y.n if hasattr(design.y, "n") else len(design.y)
        obj_w, _ = _solver_weights(design.weights, n)
        seen: dict[int, int] = {}
        _arrays(design, seen)
        _arrays(design.reweighted(obj_w), seen)
        out[name] = {"n": n, "design_bytes": sum(seen.values())}
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
