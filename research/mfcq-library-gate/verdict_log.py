"""Log every library-gate verdict and every test-checker verdict as JSONL.

Library side: wraps ``mltpy.optimizer.verify`` (optimizer imports it by name).
Checker side: wraps ``_solver_checker.check`` and adds the MFCQ verdict.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

_LOG = os.environ["VERDICT_LOG"]


def _h(theta):
    a = np.ascontiguousarray(np.asarray(theta, dtype=np.float64))
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


def _write(rec):
    with open(_LOG, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def pytest_configure(config):
    import mltpy.optimizer as opt

    orig = opt.verify

    def wrapped(theta, value, gradient, cm, anchor, *args, **kwargs):
        rec = orig(theta, value, gradient, cm, anchor, *args, **kwargs)
        out = {
            "kind": "lib",
            "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
            "theta": _h(theta),
            "verdict": rec.get("verdict"),
            "reason": rec.get("reason"),
            "cq": rec.get("constraint_qualification"),
            "t_star": _jsonable(rec.get("t_star")),
        }
        # Bit-identity digest of every pre-existing field.
        dig = hashlib.sha1()
        for k in sorted(rec):
            if k in ("constraint_qualification", "t_star", "lp_status", "mfcq"):
                continue
            dig.update(k.encode())
            dig.update(repr(_jsonable(rec[k])).encode())
        out["digest"] = dig.hexdigest()[:16]
        _write(out)
        return rec

    opt.verify = wrapped

    tests_dir = Path(str(config.rootpath)) / "tests"
    sys.path.insert(0, str(tests_dir))
    import _solver_checker as S

    orig_check = S.check

    def check(prob, theta):
        rec = orig_check(prob, theta)
        try:
            m = S._mfcq_verdict(prob, np.asarray(theta, dtype=np.float64), rec)
        except Exception as exc:  # noqa: BLE001
            m = {"verdict": f"error {exc!r}"}
        _write(
            {
                "kind": "chk",
                "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
                "theta": _h(theta),
                "verdict": rec.get("verdict"),
                "mfcq": m.get("verdict"),
            }
        )
        return rec

    S.check = check
