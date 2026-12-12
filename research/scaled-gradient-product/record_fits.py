"""Pytest plugin: record every scaled fit the suite runs (#221).

Usage: RECORD_OUT=fits.jsonl PYTHONPATH=<src>:research/scaled-gradient-product \
    python -m pytest -p record_fits tests/ -q

Wraps ``mltpy.optimizer._optimize_held``, which every fit, refit and profile
refit goes through, and writes one JSON line per call with ``scaling``: the
test node id, the call's index within that test, the basis kind, θ, the NLL
and the gate verdict. ``compare_fits.py`` pairs two recordings by
(node id, index).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

import mltpy.optimizer as opt
from mltpy.basis import InteractionBasis

_state: dict[str, Any] = {"node": "", "count": 0}


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    _state["node"], _state["count"] = item.nodeid, 0
    return (yield)


def pytest_configure(config: pytest.Config) -> None:
    inner = opt._optimize_held
    out = os.environ["RECORD_OUT"]

    def recorded(basis: Any, y: Any, *args: Any, **kwargs: Any) -> Any:
        scaling = kwargs.get("scaling", args[6] if len(args) > 6 else None)
        result = inner(basis, y, *args, **kwargs)
        if scaling is not None:
            verification = result.verification
            line = {
                "node": _state["node"],
                "index": _state["count"],
                "kind": "interaction"
                if isinstance(basis, InteractionBasis)
                else "shift",
                "theta": np.asarray(result.theta).tolist(),
                "nll": -float(result.log_likelihood),
                "converged": bool(result.converged),
                "verdict": None if verification is None else verification["verdict"],
            }
            _state["count"] += 1
            with open(out, "a") as fh:
                fh.write(json.dumps(line) + "\n")
        return result

    opt._optimize_held = recorded
