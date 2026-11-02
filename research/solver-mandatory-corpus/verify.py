"""Verify completeness and hashes before resolving the audit ticket."""

import hashlib
import json
import subprocess

import numpy as np
import run as A

manifest = json.loads((A.HERE / "manifest.json").read_text())
assert len(manifest["cases"]) == 302
counts = dict(cases=0, returned=0, timeouts=0, memory_limits=0, unavailable_starts=0)
quality = json.loads((A.HERE / "local_quality.json").read_text())
local_cells = {(r["case"], r["record_index"]) for r in quality["records"]}
source_hashes = {A.SOURCE_SHA}
for ref in ("f3a331d", "10e1f6a"):
    blob = subprocess.check_output(
        ["git", "show", ref + ":research/solver-mandatory-corpus/run.py"]
    )
    source_hashes.add(hashlib.sha256(blob).hexdigest())
source_hashes.update(
    hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (A.HERE / "sources").glob("*.txt")
)
for row in manifest["cases"]:
    payload = json.loads((A.HERE / "results" / (row["name"] + ".json")).read_text())
    assert payload["monitor"]["outcome"] == "completed", row["name"]
    meta, records = payload["metadata"], payload["records"]
    assert meta["evidence_source_sha256"] in source_hashes
    path = A.HERE / "data" / (row["name"] + ".npz")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["data_sha256"]
    assert meta["parameters"] > 0 and meta["n"] >= 100
    cells = {(r["solver"], r["restarts"], r["start"]) for r in records}
    assert len(cells) == len(records), row["name"]
    for solver in A.R.SOLVERS:
        for budget in (0, 3):
            assert (solver, budget, "package default") in cells, row["name"]
        assert (solver, 0, "common") in cells, row["name"]
    case = A.build(row)
    defaults = [r for r in records if r["start"] == "package default"]
    needs_five = (
        case.get("kind") == "interaction"
        or case.get("scaling") is not None
        or row["features"].get("conditioning") == "collinear"
        or row["features"].get("observation", "").startswith("trunc")
        or any(
            r.get("final", {}).get("verdict") != "accepted" or not r.get("converged")
            for r in defaults
        )
    )
    if needs_five:
        for start in meta["starts"]:
            for solver in A.R.SOLVERS:
                assert (solver, 0, start["label"]) in cells
    prob = A.problem(case, A.anchor_for(case))
    with np.load(path) as saved:
        assert len(saved["anchor"]) == meta["parameters"]
        assert np.min(prob.ineq(saved["anchor"])[0], initial=0.0) >= 0
        assert np.isfinite(prob.f_ind(saved["anchor"]))
        for label, available in [(s["label"], s["feasible"]) for s in meta["starts"]]:
            if available:
                t = saved["start_" + label]
                assert np.min(prob.ineq(t)[0], initial=0.0) >= 0
                assert np.isfinite(prob.f_ind(t))
    for index, r in enumerate(records):
        outcome = r["outcome"]
        if outcome == "returned":
            assert r["elapsed_s"] <= 90.5, (row["name"], r["elapsed_s"])
            if r["final"]["verdict"] == "accepted":
                assert r["final"]["primal_viol"] <= 1e-8
                assert r["final"]["same_param_dF"] <= 1e-9
                if (
                    case.get("kind") == "interaction"
                    and row["group"] != "contract"
                    and case["base_distribution"] != "laplace"
                ):
                    assert (row["name"], index) in local_cells
            counts["returned"] += 1
        elif outcome == "memory limit":
            assert r["monitor"]["peak_process_tree_rss"] > 4 * 1024**3
            assert r["phase"] == "optimizer"
            counts["memory_limits"] += 1
        elif "timeout" in outcome:
            counts["timeouts"] += 1
        elif outcome.startswith("not run"):
            assert "no feasible draw in 100" in outcome
            counts["unavailable_starts"] += 1
        else:
            assert outcome.startswith("exception:"), outcome
    counts["cases"] += 1

joint = json.loads((A.HERE / "joint_pairs.json").read_text())
names = {r["name"] for r in manifest["cases"]}
for table in joint.values():
    assert all(c["witness"] in names for c in table["coverage"])
    assert all(c["reason"] for c in table["excluded"])
    universe = {tuple(tuple(x) for x in c["pair"]) for c in table["coverage"]}
    excluded = {tuple(tuple(x) for x in c["pair"]) for c in table["excluded"]}
    assert not universe & excluded
    all_pairs = set()
    import itertools

    for a, b in itertools.combinations(table["levels"], 2):
        all_pairs |= {
            tuple(sorted(((a, x), (b, y))))
            for x in table["levels"][a]
            for y in table["levels"][b]
        }
    assert all_pairs == universe | excluded

assert A.R.provenance()["library_source_sha256"] == (
    "47fbb2b7f80fba6409455a9583b566b5947f7fd6176175c9b2a0c1cb1e27cebf"
)
(A.HERE / "verification.json").write_text(json.dumps(counts, indent=1))
print(counts)
