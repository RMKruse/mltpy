"""#297: bit-for-bit corpus parity, one tree, one shard.

Usage (from a worktree root; the tree is chosen by ``PYTHONPATH``)::

    PYTHONPATH=<tree>/src:research/problem-run-297 python \
        research/problem-run-297/corpus_parity.py <out.jsonl> <shard> <shards>

Fits every case of ``research/solver-mandatory-corpus`` (#180) whose index is
``shard`` mod ``shards`` on each of auglag, SLSQP and trust-constr with
``random_state=0`` (package start, default search; the auglag fits keep the
ADR 0016 fallback). One JSONL line per fit: the ``fit_log.record`` of the
result (θ, log-likelihood and search records as bytes; verdict, solver, seed,
counts, message) or the raised error, plus every library-gate call
(``mltpy.optimizer.verify``) as θ bytes and verdict, in call order.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/solver-mandatory-corpus"))
sys.path.insert(0, str(ROOT / "tests"))
import run as A  # noqa: E402

os.environ.setdefault("FIT_LOG", os.devnull)  # fit_log's suite log, unused here
from fit_log import _hex, record  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy.optimizer import OptimizerConfig, optimize  # noqa: E402

KEYS = ("X", "censoring", "base_distribution", "weights", "offset", "scaling")
GATES: list[tuple[str | None, Any]] = []
_orig_verify = opt.verify


def _verify(theta: Any, *args: Any, **kwargs: Any) -> Any:
    rec = _orig_verify(theta, *args, **kwargs)
    GATES.append((_hex(theta), rec.get("verdict")))
    return rec


opt.verify = _verify


def main() -> None:
    out, shard, shards = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rows = A.manifest()["cases"]
    with out.open("w") as fh:
        for i, row in enumerate(rows):
            if i % shards != shard:
                continue
            case = A.build(row)
            kw = {k: case[k] for k in KEYS if case.get(k) is not None}
            for solver in ("auglag", "slsqp", "trust-constr"):
                GATES.clear()
                rec: dict[str, Any] = {"case": row["name"], "solver_cfg": solver}
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        r = optimize(
                            case["basis"],
                            case["y"],
                            config=OptimizerConfig(solver=solver, random_state=0),
                            **kw,
                        )
                    rec.update(record(r))
                except Exception as exc:  # recorded, not hidden
                    rec["raised"] = f"{type(exc).__name__}: {exc}"
                rec["gates"] = list(GATES)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()


if __name__ == "__main__":
    main()
