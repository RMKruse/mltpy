"""Independent certification of the newly exposed truncated-normal basins."""

import json

import numpy as np
import run as A

name = "features_27_s1"
row = next(r for r in A.manifest()["cases"] if r["name"] == name)
case = A.build(row)
payload = json.loads((A.HERE / "results" / (name + ".json")).read_text())
prob = A.problem(case, A.anchor_for(case))
accepted = [
    r for r in payload["records"] if r.get("final", {}).get("verdict") == "accepted"
]
selected = [
    min(accepted, key=lambda r: r["final"]["F_ind"]),
    max(accepted, key=lambda r: r["final"]["F_ind"]),
]
out = []
for r in selected:
    t = np.array(r["theta"])
    H = A.O.hess_cs_richardson(prob.complex_mean, t, 1e-3)
    H2 = A.O.hess_cs_richardson(prob.complex_mean, t, 5e-4)
    accuracy = float(np.max(np.abs(H - H2)))
    assert accuracy < 1e-7
    prob.hess = lambda u: A.O.hess_cs_richardson(prob.complex_mean, u) * prob.W
    result = A.checked(prob, t)
    assert result["verdict"] == "accepted"
    assert result["curvature_min"] > 1e-5
    G = A.O.grad_complex_step(prob.complex_mean, t)
    g, J = prob.ineq(t)
    active = g <= 1e-7
    _, mu, residual = A.ck._multipliers(G, np.zeros((0, len(t))), J[active])
    assert np.min(mu) > 1e-6  # strict complementarity for every active row
    assert np.linalg.matrix_rank(J[active]) == sum(active)
    out.append(
        dict(
            solver=r["solver"],
            start=r["start"],
            theta=t.tolist(),
            independent_F=prob.f_ind(t) / prob.W,
            check=result,
            hessian_resolution=accuracy,
            independent_stationarity=float(np.max(np.abs(residual))),
            active_multipliers=mu.tolist(),
            active_rank=int(sum(active)),
        )
    )
report = dict(
    case=name,
    question="Can distinct local minima explain the objective gaps?",
    candidates=out,
    dF=out[1]["independent_F"] - out[0]["independent_F"],
    conclusion=(
        "Numerical evidence of two competing regular constrained local "
        "minima: positive reduced independent Hessians and strict "
        "complementarity at the audit tolerances. No global claim."
    ),
)
grid = np.linspace(0.01, 0.99, 101)
B, _ = A.O.bernstein(grid, case["basis"].order, case["basis"].support)
cdfs = []
for candidate in out:
    h = B @ np.array(candidate["theta"]) + 0.3
    cdfs.append(
        np.exp(
            A.O.log_interval(np.full(101, h[0]), h, "normal")
            - A.O.log_interval(h[:1], h[-1:], "normal")
        )
    )
report["conditional_cdf_grid"] = grid.tolist()
report["conditional_cdfs"] = [cdf.tolist() for cdf in cdfs]
report["conditional_cdf_difference"] = float(np.max(np.abs(cdfs[0] - cdfs[1])))
(A.HERE / "basins.json").write_text(json.dumps(A.R._clean(report), indent=1))
print(report["conclusion"], report["dF"])
