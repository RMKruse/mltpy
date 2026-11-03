"""Measure FD scalar calls that the original diagnostic alias did not observe."""

import signal
import warnings
from unittest.mock import patch

import campaign as C

records = []
for name in ("interactions_00_s0", "interactions_08_s0"):
    case = C.build(name)
    for solver in C.SOLVERS:
        count = [0]
        original = C.likelihood._ll_interaction_none

        def scalar(*args, **kwargs):
            count[0] += 1
            return original(*args, **kwargs)

        previous = signal.signal(signal.SIGALRM, C.deadline)
        signal.setitimer(signal.ITIMER_REAL, 90)
        try:
            with (
                patch.object(C.likelihood, "_ll_interaction_none", scalar),
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("ignore")
                result, observed = C.instrument(case, solver, "public")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        p = len(result.theta)
        hessians = sum(
            v
            for k, v in observed["calls"].items()
            if k.startswith(("interaction_hessian@", "final_hessian@"))
        )
        direct = sum(
            v for k, v in observed["calls"].items() if k.startswith("value_only@")
        )
        fd_calls = count[0] - direct
        assert fd_calls == 2 * p * (p + 1) * hessians, (
            name,
            solver,
            count[0],
            hessians,
        )
        records.append(
            dict(
                case=name,
                solver=solver,
                parameters=p,
                scalar_likelihood_calls=count[0],
                direct_scalar_calls=direct,
                fd_scalar_calls=fd_calls,
                complete_fd_hessians=hessians,
                instrumentation=observed,
            )
        )
C.write(
    C.HERE / "counter_check.json",
    dict(
        records=records,
        meaning="extra diagnostic runs; excluded from timing/reliability tables",
        status="passed",
    ),
)
print(
    "FD call counters passed",
    [(r["case"], r["solver"], r["scalar_likelihood_calls"]) for r in records],
)
