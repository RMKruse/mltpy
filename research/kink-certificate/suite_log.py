"""K3 suite diff (#271): log every library verdict and every checker verdict.

A pytest plugin, run once on the base tree and once on the change:

    PYTHONPATH=<base src>:research/kink-certificate SUITE_LOG=before.jsonl \
        .venv/bin/pytest tests/ -p suite_log
    PYTHONPATH=src:research/kink-certificate SUITE_LOG=after.jsonl \
        .venv/bin/pytest tests/ -p suite_log
    .venv/bin/python research/kink-certificate/suite_diff.py before.jsonl after.jsonl

Library side: wraps ``mltpy.optimizer._verify_point``, which applies the Laplace
labels after the gate (``verify``) has run, so the ADR 0017 Decision 6 label is
seen. The ``near_kink`` keyword is logged where the tree passes it. Checker
side: wraps ``_solver_checker.check`` (the strict verdict, also for bare
``check`` users) and ``_solver_checker.accept`` (every verdict ``accept``
returns, three on the base tree and four on the change).
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_LOG = os.environ["SUITE_LOG"]


def _h(theta: Any) -> str:
    a = np.ascontiguousarray(np.asarray(theta, dtype=np.float64))
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


def _write(rec: dict[str, Any]) -> None:
    with open(_LOG, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def _test() -> str:
    return os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]


def pytest_configure(config: Any) -> None:
    import mltpy.optimizer as opt

    orig_point = opt._verify_point

    def verify_point(theta: Any, *args: Any, **kwargs: Any) -> Any:
        rec = orig_point(theta, *args, **kwargs)
        _write(
            {
                "kind": "lib",
                "test": _test(),
                "theta": _h(theta),
                "verdict": rec.get("verdict"),
                "reason": str(rec.get("reason")),
                "primal": rec.get("primal_violation"),
                "nonsmooth": bool(kwargs.get("nonsmooth", False)),
                "near_kink": kwargs.get("near_kink"),
            }
        )
        return rec

    opt._verify_point = verify_point

    sys.path.insert(0, str(Path(str(config.rootpath)) / "tests"))
    import _solver_checker as S

    orig_check = S.check

    def check(prob: Any, theta: Any) -> Any:
        rec = orig_check(prob, theta)
        _write(
            {
                "kind": "strict",
                "test": _test(),
                "theta": _h(theta),
                "verdict": rec.get("verdict"),
            }
        )
        return rec

    S.check = check
    orig_accept = S.accept

    def accept(prob: Any, theta: Any) -> Any:
        rec = orig_accept(prob, theta)
        _write(
            {
                "kind": "accept",
                "test": _test(),
                "theta": _h(theta),
                "accepted": bool(rec["accepted"]),
                **{
                    k: v["verdict"]
                    for k, v in rec.items()
                    if isinstance(v, dict) and "verdict" in v
                },
            }
        )
        return rec

    S.accept = accept
