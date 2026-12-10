"""pytest plugin: log every profile interval the suite computes (#280).

    PYTHONPATH=<tree>/src:research/profile-basin-jump PROFILE_LOG=out.jsonl \
        pytest tests -p profile_log
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

_current = {"id": ""}


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item: Any, nextitem: Any) -> None:
    _current["id"] = item.nodeid


def pytest_configure(config: Any) -> None:
    import mltpy.model as m

    cls = m.ConditionalTransformationModel
    real = cls._confint_profile
    fh = open(os.environ["PROFILE_LOG"], "w")  # noqa: SIM115

    def logged(self: Any, level: float, idx: Any, strict: bool = True) -> Any:
        cfg = self.optimizer_config
        rec = {
            "test": _current["id"],
            "solver": "auglag" if cfg is None else cfg.solver,
            "base": self.base_distribution,
            "idx": [int(i) for i in idx],
        }
        try:
            out = real(self, level=level, idx=idx, strict=strict)
            rec["ci"] = [[float(v).hex() for v in row] for row in out]
            return out
        except Exception as exc:
            rec["raised"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

    cls._confint_profile = logged
