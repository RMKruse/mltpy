"""Finish the fixed five-start policy inside the SAME one-hour campaign cap.

The campaign's first coverage/repetition phases run first. This extension adds
the remaining nonlinear, interaction, ill-conditioned and regression starts.
It never resets the campaign clock or treats unrun cells as completed.
"""

import json
import subprocess
import sys
import time

import campaign as C
import numpy as np


def extra_jobs(manifest):
    existing = {
        (j["case"], j["solver"], j["population"], j["start_index"])
        for j in manifest["jobs"]
        if j["kind"] == "multistart"
    }
    jobs = []
    rng = np.random.default_rng(172)
    for row in manifest["cases"]:
        case = C.build(row["name"])
        if row["group"] == "contract":
            continue
        applicable = (
            case.get("scaling") is not None
            or case.get("kind") == "interaction"
            or case["group"] == "regression"
            or row["features"].get("conditioning") == "collinear"
            or row["features"].get("observation", "").startswith("trunc")
        )
        if not applicable:
            continue
        for index in range(1, 5):
            for solver in rng.permutation(C.SOLVERS):
                key = (case["name"], str(solver), "prepared", index)
                if key not in existing:
                    jobs.append(
                        dict(
                            id=f"{len(manifest['jobs']) + len(jobs):05d}",
                            case=case["name"],
                            solver=str(solver),
                            population="prepared",
                            kind="multistart",
                            repetition=0,
                            start_index=index,
                        )
                    )
    return jobs


def main():
    manifest = json.loads((C.HERE / "manifest.json").read_text())
    started = (C.HERE / "runs/00000.log").stat().st_mtime
    completion = C.HERE / "campaign.json"
    while not completion.exists() or completion.stat().st_mtime < started:
        if time.time() - started >= 3420:
            raise RuntimeError("initial phases used the campaign budget")
        time.sleep(0.5)
    thread_result = C.HERE / "runtime_threads.json"
    if not thread_result.exists() or thread_result.stat().st_mtime < started:
        subprocess.run([sys.executable, str(C.HERE / "runtime_threads.py")], check=True)
    jobs = extra_jobs(manifest)
    C.write(
        C.HERE / "extension_manifest.json",
        dict(
            jobs=jobs,
            cap="same original 3600 seconds; reserve 180 seconds for final checks",
        ),
    )
    for job in jobs:
        if (C.HERE / "runs" / (job["id"] + ".monitor.json")).exists():
            continue
        remaining = 3420 - (time.time() - started)
        if remaining <= 0:
            break
        progress = C.HERE / "runs" / (job["id"] + ".progress.json")
        monitor = C.monitored(
            [sys.executable, str(C.HERE / "campaign.py"), "--worker", json.dumps(job)],
            C.HERE / "runs" / (job["id"] + ".log"),
            remaining,
            progress,
        )
        if monitor["outcome"] != "completed":
            C.write(
                C.HERE / "runs" / (job["id"] + ".json"),
                [dict(job, outcome=monitor["outcome"], monitor=monitor)],
            )
        C.write(C.HERE / "runs" / (job["id"] + ".monitor.json"), monitor)
        print(
            job["id"],
            job["case"],
            job["solver"],
            monitor["outcome"],
            round(monitor["elapsed_s"], 2),
            flush=True,
        )
    C.write(
        C.HERE / "extension.json",
        dict(
            jobs=len(jobs),
            elapsed_from_original_start_s=time.time() - started,
            completed=sum(
                (C.HERE / "runs" / (j["id"] + ".json")).exists() for j in jobs
            ),
        ),
    )

    for script in ("replay_r.py", "finalize.py", "self_check.py", "summarize.py"):
        remaining = 3600 - (time.time() - started)
        if remaining <= 0:
            raise RuntimeError("campaign cap reached before final verification")
        progress = (
            C.HERE / "summarize.progress.json"
            if script == "summarize.py"
            else (C.HERE / "replay.progress.json" if script == "replay_r.py" else None)
        )
        outcome = C.monitored(
            [sys.executable, str(C.HERE / script)],
            C.HERE / (script + ".log"),
            remaining,
            progress,
        )
        C.write(C.HERE / (script + ".monitor.json"), outcome)
        if outcome["outcome"] != "completed":
            raise RuntimeError((script, outcome))
    C.write(
        C.HERE / "campaign_complete.json",
        dict(elapsed_from_original_start_s=time.time() - started, cap_s=3600),
    )


if __name__ == "__main__":
    main()
