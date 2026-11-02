"""Independent exact-interaction curvature and feasible-direction evidence."""

import json

import numpy as np
import run as A


def derivatives(case, t):
    _, T, D, _ = A.independent_rows(case)
    n, p = T.shape
    xs = case.get("scaling")
    w = case.get("weights")
    w = np.ones(n) if w is None else w
    off = case.get("offset")
    off = 0.0 if off is None else off
    fac = np.ones(n) if xs is None else np.exp(0.5 * xs @ t[p:])
    hb, hp = (T @ t[:p]) * fac, (D @ t[:p]) * fac
    h = hb + off
    link = case["base_distribution"]
    if link == "normal":
        score, curvature = h, np.ones(n)
    elif link == "logistic":
        score, curvature = np.tanh(h / 2), 0.5 / np.cosh(h / 2) ** 2
    elif link == "min_extreme_value":
        score, curvature = np.exp(h) - 1, np.exp(h)
    elif link == "max_extreme_value":
        score, curvature = 1 - np.exp(-h), np.exp(-h)
    elif link == "exponential":
        score, curvature = np.ones(n), np.zeros(n)
    else:
        raise ValueError("nonsmooth link")
    J, Jp = T * fac[:, None], D * fac[:, None]
    if xs is not None:
        J = np.c_[J, 0.5 * hb[:, None] * xs]
        Jp = np.c_[Jp, 0.5 * hp[:, None] * xs]
    W = w.sum()
    gradient = (J.T @ (w * score) - Jp.T @ (w / hp)) / W
    H = J.T @ ((w * curvature)[:, None] * J)
    H += Jp.T @ ((w / hp**2)[:, None] * Jp)
    if xs is not None:
        cross = T.T @ ((0.5 * w * score * fac)[:, None] * xs)
        cross -= D.T @ ((0.5 * w * fac / hp)[:, None] * xs)
        H[:p, p:] += cross
        H[p:, :p] += cross.T
        H[p:, p:] += xs.T @ ((0.25 * w * (score * hb - 1))[:, None] * xs)
    return gradient, H / W


records = []
for row in A.manifest()["cases"]:
    case = A.build(row)
    if case.get("kind") != "interaction" or row["group"] == "contract":
        continue
    if case["base_distribution"] == "laplace":
        continue
    file = A.HERE / "results" / (row["name"] + ".json")
    if not file.exists():
        continue
    payload = json.loads(file.read_text())
    prob = A.problem(case, A.anchor_for(case))
    for i, r in enumerate(payload["records"]):
        if r.get("final", {}).get("verdict") != "accepted":
            continue
        t = np.asarray(r["theta"], float)
        g, H = derivatives(case, t)
        # Calibrate the closed Hessian against independent analytic gradients.
        Href = A.O.hess_richardson_of_grad(lambda u: derivatives(case, u)[0], t)
        ratio = float(
            np.max(
                np.abs(H - Href) / (1e-6 + 1e-5 * np.maximum(np.abs(H), np.abs(Href)))
            )
        )
        assert ratio <= 0.1, (row["name"], ratio)
        prob.hess = lambda u: derivatives(case, u)[1] * prob.W
        checked = A.checked(prob, t)
        rng = np.random.default_rng(172)
        directions = rng.normal(size=(5, len(t)))
        if len(t) <= 15:
            directions = np.r_[directions, np.eye(len(t))]
        deltas = []
        for d in directions:
            d /= np.linalg.norm(d)
            for step in (1e-4, 1e-3, 1e-2):
                for sign in (-1, 1):
                    u = t + sign * step * d
                    if np.min(prob.ineq(u)[0], initial=0.0) >= 0:
                        value = prob.f_ind(u) / prob.W - r["final"]["F_ind"]
                        if np.isfinite(value):
                            deltas.append(value)
        records.append(
            dict(
                case=row["name"],
                record_index=i,
                solver=r["solver"],
                start=r["start"],
                restarts=r["restarts"],
                gradient_error=float(np.max(np.abs(g - prob.f_lib(t)[1] / prob.W))),
                hessian_calibration_ratio=ratio,
                local_check=checked,
                feasible_steps=len(deltas),
                best_dF=min(deltas, default=None),
            )
        )
out = dict(
    records=records,
    calibrated=len(records),
    negative_curvature=sum(r["local_check"]["verdict"] == "rejected" for r in records),
    feasible_descent=sum(
        r["best_dF"] is not None and r["best_dF"] < -1e-9 for r in records
    ),
)
(A.HERE / "local_quality.json").write_text(json.dumps(A.R._clean(out), indent=1))
print({k: v for k, v in out.items() if k != "records"})
