"""Small harness checks, including true/false validity and prepared dispatch."""

import warnings

import campaign as C
import numpy as np

m = C.manifest()
assert len(m["cases"]) == 98
assert len({j["id"] for j in m["jobs"]}) == len(m["jobs"])
for prefix in ("sizes_", "interactions_"):
    assert len([r for r in m["cases"] if r["name"].startswith(prefix)]) == 27
assert (
    len(
        [
            r
            for r in m["cases"]
            if r["group"] == "original"
            and r["name"].startswith(
                ("160_", "161_", "162_", "163_", "165_", "coverage_")
            )
        ]
    )
    == 17
)
case = C.build("sizes_00_s0")
prob = C.A.problem(case, C.A.anchor_for(case))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    assert C.validate(case, prob, prob.anchor)["verdict"] == "rejected"
    result = C.invoke(
        case, "auglag", "prepared", C.prepare(case, "auglag", prob.anchor)
    )
    check = C.validate(case, prob, C.theta_of(result))
    assert check["verdict"] == "accepted", check
    assert check["mean_absolute_row_error"] < 1e-12
    assert check["curvature_calibration_ratio"] < 0.1
    ordinary = C.invoke(case, "auglag", "optimizer")
    assert (
        abs(prob.f_ind(C.theta_of(result)) - prob.f_ind(ordinary.theta)) / prob.W < 1e-6
    )
    result, counters = C.instrument(case, "auglag", "public")
    assert counters["calls"]["final_hessian@outside"] == 1
    assert counters["attempts"]
    assert any(k.startswith("value_gradient@") for k in counters["calls"])
assert C.thin_null_space(np.tile(np.eye(4)[:2], (1000, 1))).shape == (4, 2)
C.write(
    C.HERE / "self_check.json",
    dict(
        status="passed",
        checks=[
            "98-case selection and seeds",
            "17 regression designs",
            "independent rejection/acceptance",
            "singleton row gate",
            "calibrated independent curvature",
            "prepared vs package dispatch",
            "phase/counter attribution",
            "thin active-row null space",
        ],
    ),
)
print("harness checks passed")
