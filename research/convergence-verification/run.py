"""Replay frozen false successes and measure the final gate; never refit the corpus.

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 python research/convergence-verification/run.py
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/solver-mandatory-corpus"))
import run as A  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy import ConditionalTransformationModel  # noqa: E402

OUT = Path(__file__).with_name("results.json")


def replay(case, records, source):
    rows = []
    for index, record in enumerate(records):
        if (
            not record.get("converged")
            or record.get("final", {}).get("verdict") != "rejected"
        ):
            continue
        theta = np.array(record["theta"])

        def returned(**kwargs):
            return opt.OptimizationResult(
                theta.copy(),
                -record["reported_F"],
                True,
                0,
                0,
                record["message"],
                raw_success=True,
            )

        kwargs = {k: case[k] for k in A.R.SHIFT_KEYS if case.get(k) is not None}
        config = A.R.config_for(case, record["solver"], 0)
        config.polish = False
        config.max_restarts = 0
        try:
            with patch.multiple(
                opt,
                _optimize_auglag=returned,
                _optimize_scipy=returned,
                _interaction_auglag=returned,
                _interaction_scipy=returned,
            ):
                result = opt.optimize(case["basis"], case["y"], config=config, **kwargs)
            rows.append(
                dict(
                    source=source,
                    case=case["name"],
                    index=index,
                    solver=record["solver"],
                    verdict=result.verification["verdict"],
                    reason=result.verification["reason"],
                    converged=result.converged,
                )
            )
            np.testing.assert_array_equal(result.theta, theta)
        except (ValueError, NotImplementedError) as exc:
            rows.append(
                dict(
                    source=source,
                    case=case["name"],
                    index=index,
                    solver=record["solver"],
                    verdict="input rejected",
                    reason=str(exc),
                    converged=False,
                )
            )
    return rows


def main():
    warnings.simplefilter("ignore")
    reg = A.R._regression_cases()
    cases = (
        reg
        + A.R._family_cases()
        + A.R._exp_weighted_cases(reg)
        + A.R._interaction_cases()
        + [A.R._coxph_case()]
    )
    audit = json.loads((A.R.HERE / "results.json").read_text())["records"]
    evidence = []
    for case in cases:
        records = [r for r in audit if r["case"] == case["name"]]
        evidence.extend(replay(case, records, "solver audit"))
    assert len(evidence) == sum(
        bool(r.get("converged") and r.get("final", {}).get("verdict") == "rejected")
        for r in audit
    ), "Not all historical solver-audit false successes were replayed"
    manifest = json.loads((A.HERE / "manifest.json").read_text())["cases"]
    for row in manifest:
        records = json.loads(
            (A.HERE / "results" / (row["name"] + ".json")).read_text()
        )["records"]
        if any(
            r.get("converged") and r.get("final", {}).get("verdict") == "rejected"
            for r in records
        ):
            evidence.extend(replay(A.build(row), records, "mandatory corpus"))
    counts = Counter((r["source"], r["verdict"]) for r in evidence)
    output = dict(
        environment=dict(
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
            base_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            implementation_sha256={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (ROOT / "src/mltpy").glob("*.py")
            },
            threads={
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
        ),
        counts={str(k): v for k, v in counts.items()},
        records=evidence,
    )
    OUT.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["counts"]), flush=True)
    assert not any(r["converged"] for r in evidence), (
        "A historical false success still verifies; inspect results.json"
    )

    # The 37-parameter, n=10,000 tensor case behind the historical 356 ms fit.
    spec = next(r for r in manifest if r["name"] == "interactions_03_s0")
    case = A.build(spec)
    durations = []
    actual = opt._verify_point

    def measured(*args, **kwargs):
        start = time.perf_counter()
        result = actual(*args, **kwargs)
        durations.append(time.perf_counter() - start)
        return result

    fits = []
    gate_totals = []
    for repeat in range(6):
        model = ConditionalTransformationModel(
            case["basis"],
            base_distribution=case["base_distribution"],
            scaling=case.get("scaling"),
            optimizer_config=opt.OptimizerConfig(solver="slsqp", random_state=0),
        )
        kwargs = {
            k: case[k] for k in ("X", "weights", "offset") if case.get(k) is not None
        }
        durations.clear()
        start = time.perf_counter()
        with patch.object(opt, "_verify_point", measured):
            model.fit(case["y"], **kwargs)
        fits.append(time.perf_counter() - start)
        gate_totals.append(sum(durations))
    output["timing"] = dict(
        case=spec["name"],
        n=int(case["y"].n),
        parameters=len(model.theta_),
        solver="slsqp",
        seed=0,
        first_fit_s=fits[0],
        fit_s=fits[1:],
        gate_s=gate_totals[1:],
        fit_median_s=float(np.median(fits[1:])),
        gate_median_s=float(np.median(gate_totals[1:])),
        verdict=model.result_.verification["verdict"],
    )
    OUT.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["timing"]), flush=True)


if __name__ == "__main__":
    main()
