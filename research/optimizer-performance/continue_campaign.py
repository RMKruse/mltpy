"""A separately bounded continuation; the initial campaign clock is preserved."""

import argparse
import hashlib
import json
import sys
import time

import campaign as C
import numpy as np


def plan():
    manifest = json.loads((C.HERE / "manifest.json").read_text())
    extension = json.loads((C.HERE / "extension_manifest.json").read_text())
    pending, refreshed = [], []
    for job in extension["jobs"]:
        monitor = C.HERE / "runs" / (job["id"] + ".monitor.json")
        if (
            not monitor.exists()
            or json.loads(monitor.read_text())["outcome"] == "campaign limit"
        ):
            pending.append(job)
    for job in manifest["jobs"]:
        if job["solver"] == "R" or (
            job["case"] in C.R_REPEATED and job["kind"] in ("cold", "warm")
        ):
            refreshed.append(job)
    # First coverage precedes repeat rounds; shuffle solver/population order
    # reproducibly within each case and round.
    rng = np.random.default_rng(172)
    cold = [j for j in refreshed if j["kind"] == "cold"]
    order = []
    for rep in (0, 1, 2):
        for row in manifest["cases"]:
            cells = [
                j for j in cold if j["case"] == row["name"] and j["repetition"] == rep
            ]
            order.extend(rng.permutation(cells).tolist())
    warm = [j for j in refreshed if j["kind"] == "warm"]
    for row in manifest["cases"]:
        cells = [j for j in warm if j["case"] == row["name"] and j["solver"] != "R"]
        if cells:
            order.append(dict(cells[0], cells=cells))
        order.extend(j for j in warm if j["case"] == row["name"] and j["solver"] == "R")
    order.extend(j for j in refreshed if j["kind"] == "memory")
    return dict(pending=pending, refreshed=refreshed, units=pending + order)


def archive(jobs):
    target = C.HERE / "continuation_history.json"
    if target.exists():
        return
    records = {}
    for job in jobs:
        records[job["id"]] = {}
        for suffix in (".json", ".monitor.json", ".r.json"):
            path = C.HERE / "runs" / (job["id"] + suffix)
            records[job["id"]][suffix] = (
                json.loads(path.read_text()) if path.exists() else None
            )
    C.write(
        target,
        dict(
            meaning="initial observations superseded by the continuation",
            jobs=records,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    state_path = C.HERE / "continuation_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        schedule = json.loads((C.HERE / "continuation_manifest.json").read_text())
    else:
        schedule = plan()
        if args.plan:
            print({k: len(v) for k, v in schedule.items()})
            return
        started = time.time()
        state = dict(
            started_epoch=started,
            deadline_epoch=started + 3600,
            cap_s=3600,
            completed=[],
        )
        old = json.loads((C.HERE / "environment.json").read_text())
        new = C.environment()
        for key in ("library_source_sha256", "python", "numpy", "scipy", "platform"):
            assert new["provenance"][key] == old["provenance"][key], (
                key,
                "requires an explicit library/environment rebaseline",
            )
        for path, expected in old["source_hashes"].items():
            assert (
                hashlib.sha256((C.ROOT / path).read_bytes()).hexdigest() == expected
            ), path
        C.write(C.HERE / "continuation_environment.json", new)
        C.write(C.HERE / "continuation_manifest.json", schedule)
        archive(schedule["pending"] + schedule["refreshed"])
        C.write(state_path, state)
    if args.plan:
        print({k: len(v) for k, v in schedule.items()})
        return
    for job in schedule["units"]:
        if job["id"] in state["completed"]:
            continue
        remaining = state["deadline_epoch"] - time.time() - 300
        if remaining <= 0:
            break
        job = dict(job, campaign="continuation-20261103")
        if "cells" in job:
            job["cells"] = [dict(c, campaign=job["campaign"]) for c in job["cells"]]
        for cell in job.get("cells", [job]):
            for suffix in (".json", ".r.json"):
                (C.HERE / "runs" / (cell["id"] + suffix)).unlink(missing_ok=True)
        target = C.HERE / "runs" / (job["id"] + ".json")
        progress = C.HERE / "runs" / (job["id"] + ".progress.json")
        progress.unlink(missing_ok=True)
        command = (
            [sys.executable, str(C.HERE / "replay_r.py"), json.dumps(job)]
            if job["solver"] == "R"
            else [
                sys.executable,
                str(C.HERE / "campaign.py"),
                "--worker",
                json.dumps(job),
            ]
        )
        result = C.monitored(
            command,
            C.HERE / "runs" / (job["id"] + ".continuation.log"),
            remaining,
            progress,
        )
        result.update(
            campaign=job["campaign"], log_file=job["id"] + ".continuation.log"
        )
        if result["outcome"] != "completed":
            C.write(target, [dict(job, outcome=result["outcome"], monitor=result)])
        C.write(C.HERE / "runs" / (job["id"] + ".monitor.json"), result)
        state["completed"].append(job["id"])
        C.write(state_path, state)
        print(
            job["id"],
            job["case"],
            job["solver"],
            job["kind"],
            result["outcome"],
            round(result["elapsed_s"], 2),
            flush=True,
        )
    for script in ("finalize.py", "self_check.py", "summarize.py"):
        remaining = state["deadline_epoch"] - time.time()
        if remaining <= 0:
            raise RuntimeError("continuation cap reached before validation")
        progress = (
            C.HERE / "summarize.progress.json" if script == "summarize.py" else None
        )
        if progress:
            progress.unlink(missing_ok=True)
        result = C.monitored(
            [sys.executable, str(C.HERE / script)],
            C.HERE / (script + ".log"),
            remaining,
            progress,
        )
        C.write(C.HERE / (script + ".monitor.json"), result)
        if result["outcome"] != "completed":
            raise RuntimeError((script, result))
    C.write(
        C.HERE / "continuation_complete.json",
        dict(
            elapsed_s=time.time() - state["started_epoch"],
            completed_units=len(state["completed"]),
            planned_units=len(schedule["units"]),
            r_seed=172,
        ),
    )


if __name__ == "__main__":
    main()
