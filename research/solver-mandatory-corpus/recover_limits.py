"""Isolate resource-limited trials and complete nonconvex truncation starts.

This preserves every solver/start cell even when one solver kills its worker.
The initial aborted campaign is kept in the case's initial_campaign field.
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import psutil
import run as A

RECOVERY = A.HERE / "recovery"
RECOVERY.mkdir(exist_ok=True)


def plan(case):
    prob = A.problem(case, A.anchor_for(case))
    starts = A.starts_for(prob)
    trials = [
        (s, budget, "package default", None) for s in A.R.SOLVERS for budget in (0, 3)
    ]
    trials += [(s, 0, label, t) for label, t in starts for s in A.R.SOLVERS]
    return prob, trials


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--trial", type=int)
    args = parser.parse_args()
    rows = A.manifest()["cases"]
    if args.worker is not None:
        row = rows[args.worker]
        case = A.build(row)
        prob, trials = plan(case)
        solver, budget, label, t = trials[args.trial]
        A.R.interaction_problem = A.problem
        A.ck.shift_problem = A.problem
        A.ck.check = A.checked
        result = A.fit(case, solver, budget, t, label)
        path = RECOVERY / f"{row['name']}__{args.trial:02d}.json"
        path.write_text(json.dumps(A.R._clean(result), indent=1))
        return
    for i, row in enumerate(rows):
        target = A.HERE / "results" / (row["name"] + ".json")
        payload = json.loads(target.read_text())
        missing_truncation_starts = (
            row["features"].get("observation", "").startswith("trunc")
            and len(payload["records"]) == 9
        )
        if (
            payload.get("monitor", {}).get("outcome") != "memory limit"
            and not any(r.get("elapsed_s", 0) > 90.5 for r in payload["records"])
            and not missing_truncation_starts
        ):
            continue
        case = A.build(row)
        prob, trials = plan(case)
        old = dict(
            payload["monitor"],
            records=payload["records"],
            metadata=payload["metadata"].copy(),
        )
        records, measurements = [], []
        for j, (solver, budget, label, t) in enumerate(trials):
            path = RECOVERY / f"{row['name']}__{j:02d}.json"
            if label != "package default" and t is None:
                records.append(
                    dict(
                        case=row["name"],
                        solver=solver,
                        restarts=budget,
                        start=label,
                        outcome="not run: no feasible draw in 100",
                    )
                )
                continue
            if path.exists():
                result = json.loads(path.read_text())
                if "monitor" in result:
                    records.append(result)
                    measurements.append(result["monitor"])
                    continue
            command = [sys.executable, __file__, "--worker", str(i), "--trial", str(j)]
            started = time.monotonic()
            logfile = RECOVERY / f"{row['name']}__{j:02d}.log"
            with logfile.open("w") as stream:
                child = subprocess.Popen(
                    command, stdout=stream, stderr=stream, start_new_session=True
                )
                peak, limit = 0, None
                while child.poll() is None:
                    try:
                        p = psutil.Process(child.pid)
                        rss = sum(
                            c.memory_info().rss
                            for c in [p, *p.children(recursive=True)]
                            if c.is_running()
                        )
                        peak = max(peak, rss)
                        if rss > 4 * 1024**3:
                            limit = "memory limit"
                            os.killpg(child.pid, signal.SIGKILL)
                        elif time.monotonic() - started > 91:
                            limit = "timeout"
                            os.killpg(child.pid, signal.SIGKILL)
                    except psutil.NoSuchProcess:
                        pass
                    time.sleep(0.1)
                child.wait()
            phase_path = A.HERE / "results" / (row["name"] + ".progress.json")
            phase = json.loads(phase_path.read_text()) if phase_path.exists() else {}
            result = (
                json.loads(path.read_text())
                if path.exists()
                else dict(
                    case=row["name"],
                    solver=solver,
                    restarts=budget,
                    start=label,
                    outcome=limit or "worker exception",
                    phase=phase.get("phase"),
                )
            )
            result["monitor"] = dict(
                peak_process_tree_rss=peak,
                sample_s=0.1,
                wall_s=time.monotonic() - started,
                returncode=child.returncode,
                outcome=limit or "completed",
                phase=phase.get("phase"),
            )
            measurements.append(result["monitor"])
            path.write_text(json.dumps(result, indent=1))
            records.append(result)
            print(
                row["name"],
                j,
                solver,
                label,
                result["outcome"],
                phase.get("phase"),
                flush=True,
            )
        meta = payload["metadata"]
        # Complete metadata when the old worker died before it could save any.
        at_latent = dict(case, y=case.get("latent", case["y"]))
        _, B, _, _ = A.independent_rows(at_latent)
        J = B
        if case.get("kind") != "interaction" and case.get("X") is not None:
            J = np.c_[J, case["X"]]
        sv = np.linalg.svd(J, compute_uv=False)
        meta.update(
            parameters=prob.n_theta,
            n=len(B),
            evidence_source_sha256=A.SOURCE_SHA,
            data_sha256=hashlib.sha256(
                (A.HERE / "data" / (row["name"] + ".npz")).read_bytes()
            ).hexdigest(),
            design_singular_values=sv.tolist(),
            design_condition=float(sv[0] / sv[-1]),
            anchor_primal=float(np.max(-prob.ineq(prob.anchor)[0], initial=0.0)),
            starts=[
                dict(label=label, feasible=t is not None)
                for label, t in A.starts_for(prob)
            ],
            config={s: vars(A.R.config_for(case, s, 3)) for s in A.R.SOLVERS},
        )
        payload.update(
            metadata=meta,
            records=records,
            initial_campaign=old,
            monitor=dict(
                outcome="completed",
                isolated_trials=True,
                resource_limited_trials=sum(
                    m["outcome"] != "completed" for m in measurements
                ),
                peak_process_tree_rss=max(
                    m["peak_process_tree_rss"] for m in measurements
                ),
                wall_s=old["wall_s"] + sum(m["wall_s"] for m in measurements),
            ),
        )
        target.write_text(json.dumps(A.R._clean(payload), indent=1))


if __name__ == "__main__":
    main()
