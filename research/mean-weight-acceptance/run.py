"""Record #201's test-backed weight sweep; run from the repository root."""

import hashlib
import json
import platform
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy
from numpy.testing import assert_allclose

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
import _solver_checker as S  # noqa: E402
from test_optimizer_weight_scale import PATHS, SOLVERS, problem  # noqa: E402

from mltpy.optimizer import OptimizerConfig, optimize  # noqa: E402


def main() -> None:
    records = []
    weights = np.linspace(0.5, 1.5, 40)
    weights[0] = 0.0
    for solver in SOLVERS:
        for path in PATHS:
            baseline = None
            for scale in (1.0, 1e-8, 1e-4, 1e4, 1e8):
                basis, y, kwargs, pins, prob, _ = problem(path, scale * weights)
                result = optimize(
                    basis,
                    y,
                    config=replace(
                        OptimizerConfig(solver=solver, random_state=0),
                        fixed_params=pins,
                    ),
                    **kwargs,
                )
                checked = S.check(prob, result.theta)
                if baseline is None:
                    baseline = result, checked
                unit, unit_checked = baseline
                delta = float(np.max(np.abs(result.theta - unit.theta)))
                assert_allclose(result.theta, unit.theta, rtol=0, atol=2e-5)
                assert_allclose(
                    result.log_likelihood / scale,
                    unit.log_likelihood,
                    rtol=1e-9,
                    atol=1e-8,
                )
                assert result.converged == unit.converged
                assert checked["verdict"] == unit_checked["verdict"]
                records.append(
                    dict(
                        solver=solver,
                        path=path,
                        scale=scale,
                        theta=result.theta.tolist(),
                        max_parameter_delta=delta,
                        original_log_likelihood=result.log_likelihood,
                        raw_converged=result.converged,
                        n_iter=result.n_iter,
                        solver_message=result.solver_message,
                        gate={
                            k: checked[k]
                            for k in (
                                "verdict",
                                "same_param_dF",
                                "grad_err_max",
                                "primal_viol",
                                "stationarity",
                                "complementarity",
                                "reasons",
                            )
                            if k in checked
                        },
                    )
                )
    assert len(records) == 240
    sources = [
        "src/mltpy/optimizer.py",
        "src/mltpy/_auglag.py",
        "tests/test_optimizer_weight_scale.py",
        "tests/_solver_checker.py",
        "tests/_likelihood_oracle.py",
        "research/mean-weight-acceptance/run.py",
    ]
    evidence = dict(
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        source_sha256={
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources
        },
        counts=dict(Counter(r["gate"]["verdict"] for r in records)),
        records=records,
    )
    Path(__file__).with_name("results.json").write_text(
        json.dumps(evidence, indent=2, default=lambda value: value.tolist())
    )
    print(json.dumps(evidence["counts"]))


if __name__ == "__main__":
    main()
