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

import quality as Q  # noqa: E402

calibration = []
for name in (
    "family_normal_exact",
    "family_normal_right",
    "family_normal_interval",
    "165_scaled",
    "162_normal_corrected",
    "features_27_s1",
    "interactions_00_s0",
    "interactions_01_s0",
):
    case = C.build(name)
    prob = C.A.problem(case, C.A.anchor_for(case))
    H = Q.closed_hessian(case, prob.anchor)
    reference = C.A.O.hess_richardson_of_grad(
        lambda t: C.A.O.grad_complex_step(prob.complex_mean, t), prob.anchor, h=1e-4
    )
    ratio = float(
        np.max(
            np.abs(H - reference)
            / (1e-6 + 1e-5 * np.maximum(np.abs(H), np.abs(reference)))
        )
    )
    assert ratio < 0.1, (name, ratio)
    calibration.append(dict(case=name, ratio=ratio))


def interrupted_hessian(t):
    raise C.Deadline


try:
    C.A.R.opt._ncg_polish(
        np.ones(2), lambda t: (float(t @ t), 2 * t), interrupted_hessian, 2
    )
except C.Deadline:
    pass
else:
    raise AssertionError("polish swallowed the fit deadline")
checks = C.json.loads((C.HERE / "self_check.json").read_text())
checks.update(
    closed_curvature_calibration=calibration, polish_deadline="propagates BaseException"
)
C.write(C.HERE / "self_check.json", checks)
print("closed curvature and deadline checks passed")

import summarize as S  # noqa: E402


def distribution_probe(rec):
    return (
        np.array([0.5 + rec["delta"]]),
        np.array([0.5 - rec["delta"]]),
        np.array([rec["density"]]),
        dict(grid=np.array([0.0]), indices=np.array([0])),
    )


best = dict(validation=dict(F_ind=0.0), delta=0.0, density=0.0)
left = dict(best, delta=0.9e-6)
right = dict(best, delta=-0.9e-6)
assert S.compare_points(left, best, distribution_probe)["pass_gate"]
assert S.compare_points(right, best, distribution_probe)["pass_gate"]
assert not S.compare_points(left, right, distribution_probe)["pass_gate"]
assert not S.compare_points(
    dict(best, density=-np.inf), dict(best, density=np.inf), distribution_probe
)["pass_gate"]
print("pairwise comparison gates passed")
