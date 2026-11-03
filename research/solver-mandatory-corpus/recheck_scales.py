"""Reapply fixed common-anchor nonlinear row scales to saved candidates."""

import json

import numpy as np
import run as A

records = []
changed = 0
for row in A.manifest()["cases"]:
    case = A.build(row)
    if case["base_distribution"] != "exponential" or case.get("scaling") is None:
        continue
    payload = json.loads((A.HERE / "results" / (row["name"] + ".json")).read_text())
    with np.load(A.HERE / "data" / (row["name"] + ".npz")) as data:
        prob = A.problem(case, data["anchor"])
    for i, r in enumerate(payload["records"]):
        if "theta" not in r:
            continue
        final = A.checked(prob, np.array(r["theta"]))
        attempts = []
        for a in r.get("attempts", []):
            attempts.append(
                A.checked(prob, np.array(a["theta"]), curvature=False)
                if "theta" in a
                else None
            )
        changed += final["verdict"] != r["final"]["verdict"]
        records.append(
            dict(
                case=row["name"],
                record_index=i,
                final=final,
                attempt_checks=attempts,
                better_attempt_discarded=(
                    any(a is not None and a["verdict"] == "accepted" for a in attempts)
                    and final["verdict"] != "accepted"
                ),
            )
        )
out = dict(
    records=records,
    checked=len(records),
    changed_verdicts=changed,
    rule="nonlinear row scales fixed at the saved common anchor for every start",
)
(A.HERE / "shared_scale_checks.json").write_text(json.dumps(A.R._clean(out), indent=1))
print({k: v for k, v in out.items() if k != "records"})
