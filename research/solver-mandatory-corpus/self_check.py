"""Known-answer and cross-route checks for the evidence harness."""

import json
from fractions import Fraction

import numpy as np
import run as A

maximum = {"basis": 0.0, "likelihood": 0.0, "gradient": 0.0}
manifest = A.manifest()
for row in manifest["cases"]:
    case = A.build(row)
    t = A.anchor_for(case)
    p = A.problem(case, t)
    rows, B, D, _ = A.independent_rows(case)
    assert np.isfinite(p.f_ind(t))
    assert p.ineq(t)[0].min() >= 0
    if case.get("kind") != "interaction":
        cd = case["y"]
        b = case["basis"]
        d = A.O.Design(
            case["base_distribution"],
            b.order,
            b.support,
            cd.exact,
            cd.lower,
            cd.upper,
            case.get("X"),
            case.get("scaling"),
            case.get("offset"),
            case.get("weights"),
            cd.trunc_lower,
            cd.trunc_upper,
        )
        ref = A.O.row_loglik(d, t)
        error = float(np.max(np.abs(rows(t) - ref)))
        maximum["likelihood"] = max(maximum["likelihood"], error)
        assert error < 1e-12
    if p.analytic:
        cs = A.O.grad_complex_step(p.complex_mean, t)
        fd = A.ck._fd_grad(p.complex_mean, t, 1e-4)
        error = float(np.max(np.abs(cs - fd)))
        maximum["gradient"] = max(maximum["gradient"], error)
        assert error < 1e-8, (row["name"], error)
    if case.get("kind") == "interaction":
        b = case["basis"]
        cm = A.R.build_constraint_matrices_interaction(
            b,
            q_s=len(t) - b.n_params,
            nonneg_lower=case["base_distribution"] == "exponential",
            X=case["X"][:, 0] if case["base_distribution"] == "exponential" else None,
            offset=case.get("offset"),
        )
        assert np.array_equal(cm.A_ineq, p.A)
        assert np.array_equal(cm.b_ineq, p.b)
        yy = case["y"].exact if isinstance(case["y"], A.CensoredData) else case["y"]
        assert np.max(np.abs(B - b.evaluate(yy, case["X"][:, 0]))) < 1e-14
        assert np.max(np.abs(D - b.derivative(yy, case["X"][:, 0]))) < 1e-12

for order in (2, 4, 8):
    for y in (Fraction(0), Fraction(1, 3), Fraction(1)):
        B, D = A.O.bernstein(np.array([float(y)]), order, (0.0, 1.0))
        ref, der = A.O.bernstein_exact(y, order, (Fraction(0), Fraction(1)))
        error = max(
            np.max(np.abs(B[0] - np.array(ref, float))),
            np.max(np.abs(D[0] - np.array(der, float))),
        )
        maximum["basis"] = max(maximum["basis"], float(error))
        assert error < 1e-13

# Independent known-answer quadratic: acceptance and a strict false success.
base = A.build(manifest["cases"][0])
prob = A.problem(base, A.anchor_for(base))
target = prob.anchor.copy()
prob.f_lib = lambda t: (float(np.sum((t - target) ** 2)), 2 * (t - target))
prob.f_ind = lambda t: float(np.sum((t - target) ** 2))
prob.f_grad = prob.f_ind
prob.hess = lambda t: 2 * np.eye(len(t))
prob.analytic = False
assert A.checked(prob, target)["verdict"] == "accepted"
assert A.checked(prob, target + 0.1)["verdict"] == "rejected"
prob.f_lib = lambda t: (prob.f_ind(t) + 0.01, 2 * (t - target))
assert A.checked(prob, target)["verdict"] == "rejected"


def deadline_hessian(t):
    raise A._Deadline


try:
    A.R.opt._ncg_polish(
        np.array([1.0, 2.0]), lambda t: (float(t @ t), 2 * t), deadline_hessian, 2
    )
except A._Deadline:
    pass
else:
    raise AssertionError("polish swallowed the audit deadline")

out = dict(
    cases=len(manifest["cases"]),
    maximum_errors=maximum,
    checks=(
        "pair witnesses, feasible anchors, rational basis, independent rows, "
        "CS/FD, tensor/constraints, known-answer gate"
    ),
)
(A.HERE / "self_check.json").write_text(json.dumps(out, indent=2))
print(out)
