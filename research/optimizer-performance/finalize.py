"""Validate source/data provenance and account for unavailable feasible draws."""

import dataclasses
import hashlib
import json
import subprocess
import time
from unittest.mock import patch

import campaign as C
import numpy as np


def main():
    m = json.loads((C.HERE / "manifest.json").read_text())
    extension = C.HERE / "extension_manifest.json"
    if extension.exists():
        m["jobs"] += json.loads(extension.read_text())["jobs"]
    reconstructed = []
    for job in m["jobs"]:
        target = C.HERE / "runs" / (job["id"] + ".json")
        if target.exists():
            continue
        mon = C.HERE / "runs" / (job["id"] + ".monitor.json")
        if not mon.exists() or json.loads(mon.read_text())["outcome"] != "completed":
            continue
        case = C.build(job["case"])
        prob = C.A.problem(case, C.A.anchor_for(case))
        label, start = C.A.starts_for(prob)[job.get("start_index", 0)]
        assert start is None, (
            job,
            "worker exited without recording an available start",
        )
        # The fit worker returns before writing its file for an unavailable
        # draw. Recover this explicit protocol-allowed non-run, never a fit.
        C.write(
            target,
            [
                dict(
                    job,
                    outcome="not run: no feasible draw in 100",
                    warmup=False,
                    reconstructed_no_draw=True,
                    start_label=label,
                )
            ],
        )
        reconstructed.append(job["id"])
    hashes = []
    default_starts = []
    for row in m["cases"]:
        case = C.build(row["name"])
        data = C.HERE / "data" / (row["name"] + ".npz")
        meta = json.loads((C.HERE / "data" / (row["name"] + ".meta.json")).read_text())
        digest = hashlib.sha256(data.read_bytes()).hexdigest()
        assert digest == meta["data_sha256"], row["name"]
        arrays = np.load(data)
        for key in ("X", "scaling", "offset", "weights"):
            if case.get(key) is not None:
                assert np.array_equal(case[key], arrays[key], equal_nan=True), (
                    row["name"],
                    key,
                )
        cd = case["y"]
        if not isinstance(cd, C.CensoredData):
            cd = C.CensoredData.from_exact(cd)
        for key in ("exact", "lower", "upper", "trunc_lower", "trunc_upper"):
            if getattr(cd, key) is not None:
                assert np.array_equal(getattr(cd, key), arrays[key], equal_nan=True), (
                    row["name"],
                    key,
                )
        hashes.append(dict(case=row["name"], sha256=digest))
        for solver in C.SOLVERS:
            captured = {}

            def capture(theta_init, *args, **kw):
                captured["theta"] = theta_init.copy()
                raise C.Captured

            try:
                with patch.object(C.A.R.opt, "_restart_loop", capture):
                    C.A.R.opt.optimize(
                        case["basis"],
                        case["y"],
                        config=C.A.R.config_for(case, solver, 3),
                        **C.kwargs(case),
                    )
            except C.Captured:
                pass
            except Exception as exc:
                captured["error"] = repr(exc)
            default_starts.append(dict(case=row["name"], solver=solver, **captured))
        native = C.HERE / "data" / (row["name"] + ".json")
        if native.exists():
            target = C.HERE / "runs" / (row["name"] + ".r_start.json")
            child = subprocess.run(
                [
                    "Rscript",
                    str(C.HERE / "capture_r_start.R"),
                    str(native),
                    str(target),
                    json.dumps(dict(kind="cold", population="r_public", repetition=0)),
                ],
                capture_output=True,
                text=True,
            )
            value = (
                json.loads(target.read_text())
                if target.exists()
                else dict(error=child.stderr)
            )
            default_starts.append(dict(case=row["name"], solver="R public", **value))
    C.write(C.HERE / "default_starts.json", default_starts)
    env = json.loads((C.HERE / "environment.json").read_text())
    for path, digest in env["source_hashes"].items():
        assert hashlib.sha256((C.ROOT / path).read_bytes()).hexdigest() == digest, path
    assert (
        C.A.R.provenance()["library_source_sha256"]
        == "47fbb2b7f80fba6409455a9583b566b5947f7fd6176175c9b2a0c1cb1e27cebf"
    )
    sample = C.build("sizes_00_s0")
    C.write(
        C.HERE / "settings.json",
        dict(
            python={
                s: {
                    str(b): dataclasses.asdict(C.A.R.config_for(sample, s, b))
                    for b in (0, 3)
                }
                for s in C.SOLVERS
            },
            resolved_auglag_defaults=dataclasses.asdict(C.A.R.opt.AugLagOptions()),
            r_explicit=dict(
                seed=172,
                outer=dict(eps=1e-9, itmax=200, kkt2_check=False),
                inner=dict(method="BFGS", maxit=2000, reltol=1e-12),
            ),
            r_public=(
                "installed mlt defaults; scaleparm default; "
                "Hessian conditional on has_scale; fallback statuses retained"
            ),
            policies=dict(
                prepared="saved common start; zero restarts; no wrapper polish",
                optimizer_zero="package default start, zero restarts, default polish",
                optimizer="package default start and three restarts, default polish",
                public=(
                    "fresh basis/model, default optimizer policy, "
                    "eager inference; in-memory source arrays"
                ),
                multistart=(
                    "common then four feasible perturbations; seed 172, "
                    "radii .1/.1/1/1, 100 draw attempts; "
                    "no internal restart or wrapper polish"
                ),
            ),
        ),
    )
    C.write(
        C.HERE / "provenance_check.json",
        dict(
            status="passed",
            data=hashes,
            reconstructed_no_draw_jobs=reconstructed,
            all_selected_jobs_recorded=all(
                (C.HERE / "runs" / (j["id"] + ".json")).exists() for j in m["jobs"]
            ),
            elapsed_from_original_start_s=time.time()
            - (C.HERE / "runs/00000.log").stat().st_mtime,
        ),
    )
    print(
        "source/data checks passed; reconstructed no-draw cells",
        len(reconstructed),
        flush=True,
    )


if __name__ == "__main__":
    main()
