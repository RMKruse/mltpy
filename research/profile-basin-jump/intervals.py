"""Profile intervals on the 16 shift designs of #279, one call per coefficient.

    PYTHONPATH=<tree>/src python intervals.py OUT.jsonl SOLVER
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from typing import Any

import common
import numpy as np


def main() -> None:
    with open(sys.argv[1], "w") as fh:
        for name, spec in common.specs().items():
            model = common.fit(spec, sys.argv[2])
            for j in range(model.theta_.size):
                rec: dict[str, Any] = {"case": name, "solver": sys.argv[2], "j": j}
                t0 = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        # parm=None semantics: one failed side stays nan.
                        ci = model._confint_profile(
                            level=0.95, idx=np.array([j]), strict=False
                        )[0]
                        rec["ci"] = [float(v).hex() for v in ci]
                    except Exception as exc:  # recorded, not hidden
                        rec["raised"] = f"{type(exc).__name__}: {exc}"
                rec["warned"] = [str(w.message) for w in caught]
                rec["time_s"] = time.perf_counter() - t0
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
