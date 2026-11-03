"""Independent closed-form curvature and distribution checks for saved points.

For a scalar endpoint h, -log P contributes J' H_endpoint J plus its
endpoint score times the second derivative of h. Truncation subtracts the
corresponding interval NLL. These formulas do not call library derivatives.
"""

import campaign as C
import numpy as np


def context(case, theta):
    inter = isinstance(case["basis"], C.InteractionBasis)
    ybasis = case["basis"].y_basis if inter else case["basis"]
    cd = case["y"]
    if not isinstance(cd, C.CensoredData):
        cd = C.CensoredData.from_exact(cd)
    n = cd.n
    q = 0 if inter or case.get("X") is None else case["X"].shape[1]
    xs = case.get("scaling")
    p = len(theta) - q - (0 if xs is None else xs.shape[1])
    x = np.zeros((n, 0)) if q == 0 else case["X"]
    fac = np.ones(n) if xs is None else np.exp(0.5 * xs @ theta[p + q :])
    offset = np.zeros(n) if case.get("offset") is None else case["offset"]
    bx = C.A.independent_rows(case)[3] if inter else None

    def endpoint(values):
        B, D = C.A.O.bernstein(
            np.clip(
                np.where(np.isfinite(values), values, ybasis.support[0]),
                *ybasis.support,
            ),
            ybasis.order,
            ybasis.support,
        )
        if inter:
            B = np.einsum("ij,ik->ijk", B, bx).reshape(n, -1)
            D = np.einsum("ij,ik->ijk", D, bx).reshape(n, -1)
        hb, hp = B @ theta[:p] * fac, D @ theta[:p] * fac
        J = np.c_[B * fac[:, None], x]
        Jp = np.c_[D * fac[:, None], np.zeros_like(x)]
        if xs is not None:
            J = np.c_[J, 0.5 * hb[:, None] * xs]
            Jp = np.c_[Jp, 0.5 * hp[:, None] * xs]
        return hb + x @ theta[p : p + q] + offset, hp, B, D, hb, J, Jp

    def second(B, hb, scores):
        H = np.zeros((len(theta), len(theta)))
        if xs is not None:
            cross = B.T @ ((0.5 * scores * fac)[:, None] * xs)
            H[:p, p + q :] = cross
            H[p + q :, :p] = cross.T
            H[p + q :, p + q :] = xs.T @ ((0.25 * scores * hb)[:, None] * xs)
        return H

    return cd, endpoint, second


def negative_score(h, link):
    if link == "normal":
        return h, np.ones_like(h)
    if link == "logistic":
        return np.tanh(h / 2), 0.5 / np.cosh(h / 2) ** 2
    if link == "min_extreme_value":
        return np.exp(h) - 1, np.exp(h)
    if link == "max_extreme_value":
        return 1 - np.exp(-h), np.exp(-h)
    if link == "exponential":
        return np.ones_like(h), np.zeros_like(h)
    raise ValueError("nonsmooth or unsupported link")


def closed_hessian(case, theta):
    cd, endpoint, second = context(case, theta)
    link = case["base_distribution"]
    w = np.ones(cd.n) if case.get("weights") is None else case["weights"]
    ex = np.isfinite(cd.exact)
    H = np.zeros((len(theta), len(theta)))
    if ex.any():
        h, hp, B, D, hb, J, Jp = endpoint(cd.exact)
        ns, curvature = negative_score(h, link)
        we = w * ex
        H += J.T @ ((we * curvature)[:, None] * J) + second(B, hb, we * ns)
        inv2 = np.divide(we, hp**2, out=np.zeros_like(we), where=ex)
        inv1 = np.divide(we, hp, out=np.zeros_like(we), where=ex)
        H += Jp.T @ (inv2[:, None] * Jp) - second(D, hp, inv1)

    def interval(lo, hi, weight):
        hl, _, Bl, _, hbl, Jl, _ = endpoint(lo)
        hu, _, Bu, _, hbu, Ju, _ = endpoint(hi)
        finite_l, finite_u = np.isfinite(lo), np.isfinite(hi)
        used = weight != 0
        both = finite_l & finite_u & used
        right, left = finite_l & ~finite_u & used, finite_u & ~finite_l & used
        sl, su = np.zeros(cd.n), np.zeros(cd.n)
        v_l, v_u = np.zeros(cd.n), np.zeros(cd.n)
        logp = C.A.O.log_interval(hl[both], hu[both], link)
        v_l[both] = np.exp(C.A.O.logpdf(hl[both], link) - logp)
        v_u[both] = np.exp(C.A.O.logpdf(hu[both], link) - logp)
        v_l[right] = np.exp(
            C.A.O.logpdf(hl[right], link) - C.A.O.logsf(hl[right], link)
        )
        v_u[left] = np.exp(C.A.O.logpdf(hu[left], link) - C.A.O.logcdf(hu[left], link))
        if link == "exponential":
            v_l[hl < 0] = 0
            v_u[hu < 0] = 0
        sl = v_l
        su = -v_u
        ns_l = negative_score(hl, link)[0]
        ns_u = negative_score(hu, link)[0]
        V = -v_l[:, None] * Jl + v_u[:, None] * Ju
        result = V.T @ (weight[:, None] * V)
        result -= Jl.T @ ((weight * ns_l * v_l)[:, None] * Jl)
        result += Ju.T @ ((weight * ns_u * v_u)[:, None] * Ju)
        result += second(Bl, hbl, weight * sl) + second(Bu, hbu, weight * su)
        return result

    H += interval(cd.lower, cd.upper, w * ~ex)
    if cd.trunc_lower is not None or cd.trunc_upper is not None:
        lo = np.full(cd.n, -np.inf) if cd.trunc_lower is None else cd.trunc_lower
        hi = np.full(cd.n, np.inf) if cd.trunc_upper is None else cd.trunc_upper
        H -= interval(lo, hi, w)
    return H / w.sum()


def point_check(case, rec):
    """Supplement the timed validator, preserving its stricter failure verdicts."""
    if rec["outcome"] != "returned":
        return dict(
            verdict=rec["outcome"],
            solution_verdict="unavailable",
            reason="no returned point for mathematical assessment",
        )
    original = rec.get("validation", {}).get("verdict", "inconclusive")
    linear_support = (
        original == "inconclusive"
        and case["base_distribution"] == "exponential"
        and case.get("scaling") is None
        and rec.get("validation", {}).get("reasons")
        == ["active nonlinear support curvature not certified"]
    )
    if linear_support:
        # The prerequisite checker represents even UNSCALED support rows as a
        # callable. Their Jacobian is constant; no constraint curvature exists.
        original = "accepted"
    result = dict(verdict=original, solution_verdict=original)
    if original != "accepted":
        return result
    theta = np.asarray(rec["theta"], float)
    prob = C.A.problem(case, C.A.anchor_for(case))
    if rec["solver"] == "R":
        actual_gradient = np.asarray(rec["gradient"]) / prob.W
        expected_gradient = prob.f_lib(theta)[1] / prob.W
        gradient_ratio = float(
            np.max(
                np.abs(actual_gradient - expected_gradient)
                / (
                    1e-7
                    + 1e-6
                    * np.maximum(np.abs(actual_gradient), np.abs(expected_gradient))
                )
            )
        )
        slacks, jacobian = prob.ineq(theta)
        scales = np.r_[prob.s_lin, prob.s_nl] if prob.nl is not None else prob.s_lin
        row_error = float(np.max(np.abs(np.asarray(rec["hin"]) / scales - slacks)))
        actual_jacobian = np.asarray(rec["hin_jac"]) / scales[:, None]
        jacobian_ratio = float(
            np.max(
                np.abs(actual_jacobian - jacobian)
                / (1e-7 + 1e-6 * np.maximum(np.abs(actual_jacobian), np.abs(jacobian)))
            )
        )
        result.update(
            r_gradient_ratio=gradient_ratio,
            r_constraint_error=row_error,
            r_jacobian_ratio=jacobian_ratio,
        )
        if (
            not np.all(np.isfinite([gradient_ratio, row_error, jacobian_ratio]))
            or gradient_ratio > 1
            or row_error > 1e-10
            or jacobian_ratio > 1
        ):
            result.update(
                verdict="rejected",
                solution_verdict="rejected",
                reason="R same-parameter derivative/constraint gate",
            )
            return result
    cd, endpoint, _ = context(case, theta)
    if case["base_distribution"] == "exponential":
        exact_h = endpoint(cd.exact)[0][np.isfinite(cd.exact)]
        result["min_exact_h"] = float(exact_h.min(initial=np.inf))
        if np.any(exact_h < 0):
            result.update(
                verdict="rejected",
                solution_verdict="rejected",
                reason="negative exact exponential argument outside original domain",
            )
            return result
    H = closed_hessian(case, theta)
    if linear_support:
        result["support_rows"] = "constant Jacobian; independently linear"
        result["full_curvature_min"] = float(np.linalg.eigvalsh(H).min())
        if result["full_curvature_min"] < -1e-5:
            result.update(
                verdict="rejected",
                solution_verdict="rejected",
                reason="negative independent curvature",
            )
            return result

    def gradient(t):
        return C.A.O.grad_complex_step(prob.complex_mean, t)

    reference = C.A.O.hess_richardson_of_grad(gradient, theta, h=1e-4)
    rng = np.random.default_rng(172)
    directions = (
        np.eye(len(theta)) if len(theta) <= 10 else rng.normal(size=(5, len(theta)))
    )
    directions /= np.linalg.norm(directions, axis=1)[:, None]

    def ratio(other):
        expected, actual = directions @ H, directions @ other
        return float(
            np.max(
                np.abs(expected - actual)
                / (1e-6 + 1e-5 * np.maximum(np.abs(expected), np.abs(actual)))
            )
        )

    calibration = ratio(reference)
    result["closed_curvature_calibration_ratio"] = calibration
    if not np.isfinite(calibration) or calibration > 0.1:
        result.update(
            verdict="inconclusive",
            solution_verdict="inconclusive",
            reason="closed curvature fails independent complex-score calibration",
        )
        return result
    # End-to-end public results eagerly construct statistical information.
    if rec["population"] == "public":
        Hlib = (
            C.likelihood.hessian(
                theta,
                case["basis"],
                case["y"],
                X=case.get("X"),
                censoring=case.get("censoring", C.CensoringType.NONE),
                base_distribution=case["base_distribution"],
                weights=case.get("weights"),
                offset=case.get("offset"),
                scaling=case.get("scaling"),
            )
            / prob.W
        )
        result["public_hessian_action_ratio"] = ratio(Hlib)
        result["inference_verdict"] = (
            "accepted" if result["public_hessian_action_ratio"] <= 1 else "rejected"
        )
        if result["inference_verdict"] == "rejected":
            result.update(
                verdict="rejected",
                reason="public observed-information Hessian fails its action gate",
            )
    if rec["population"] == "r_public" and case.get("scaling") is not None:
        result.update(
            verdict="inconclusive",
            inference_verdict="inconclusive",
            reason="native R scale-model post-fit Hessian not independently inspected",
        )
    return result


def distributions(case, theta):
    """Protocol grid: 101 response values plus endpoints; saved row selection."""
    inter = isinstance(case["basis"], C.InteractionBasis)
    b = case["basis"].y_basis if inter else case["basis"]
    cd = case["y"]
    if not isinstance(cd, C.CensoredData):
        cd = C.CensoredData.from_exact(cd)
    grid = np.linspace(*b.support, 101)
    ends = np.r_[cd.lower, cd.upper]
    grid = np.unique(np.r_[grid, ends[np.isfinite(ends)]])
    for endpoint_values in (cd.trunc_lower, cd.trunc_upper):
        if endpoint_values is not None:
            grid = np.unique(np.r_[grid, endpoint_values[np.isfinite(endpoint_values)]])
    if cd.n <= 300:
        indices = np.arange(cd.n)
    else:
        indices = np.sort(np.random.default_rng(172).choice(cd.n, 100, replace=False))
        extrema = []
        for key in ("X", "scaling", "offset"):
            if case.get(key) is not None:
                values = np.asarray(case[key]).reshape(cd.n, -1)
                extrema.extend(values.argmin(axis=0))
                extrema.extend(values.argmax(axis=0))
        indices = np.unique(np.r_[indices, extrema]).astype(int)
    B, D = C.A.O.bernstein(grid, b.order, b.support)
    if inter:
        xb = C.A.independent_rows(case)[3][indices]
        p = case["basis"].n_params
        h0 = B @ theta[:p].reshape(b.order + 1, -1) @ xb.T
        hp0 = D @ theta[:p].reshape(b.order + 1, -1) @ xb.T
        q = 0
    else:
        p = b.order + 1
        q = 0 if case.get("X") is None else case["X"].shape[1]
        h0 = np.tile((B @ theta[:p])[:, None], (1, len(indices)))
        hp0 = np.tile((D @ theta[:p])[:, None], (1, len(indices)))
    fac = (
        np.ones(len(indices))
        if case.get("scaling") is None
        else np.exp(0.5 * case["scaling"][indices] @ theta[p + q :])
    )
    shift = np.zeros(len(indices)) if q == 0 else case["X"][indices] @ theta[p : p + q]
    offset = (
        np.zeros(len(indices))
        if case.get("offset") is None
        else case["offset"][indices]
    )
    h, hp = h0 * fac + shift + offset, hp0 * fac
    link = case["base_distribution"]
    logcdf, logsf = C.A.O.logcdf(h, link), C.A.O.logsf(h, link)
    if cd.trunc_lower is not None or cd.trunc_upper is not None:
        # All selected valid truncation windows are constant across rows.
        lower = -np.inf if cd.trunc_lower is None else float(cd.trunc_lower[0])
        upper = np.inf if cd.trunc_upper is None else float(cd.trunc_upper[0])
        hlo = (
            np.full(len(indices), -np.inf)
            if not np.isfinite(lower)
            else h[np.searchsorted(grid, lower)]
        )
        hhi = (
            np.full(len(indices), np.inf)
            if not np.isfinite(upper)
            else h[np.searchsorted(grid, upper)]
        )
        # Base probabilities for infinite ends avoid evaluating a polynomial there.
        logden = C.A.O.log_interval(hlo, hhi, link)
        cdf = np.zeros_like(h)
        inside = (grid > lower) & (grid < upper)
        cdf[inside] = np.exp(
            C.A.O.log_interval(np.broadcast_to(hlo, h[inside].shape), h[inside], link)
            - logden
        )
        cdf[grid >= upper] = 1
        density = C.A.O.logpdf(h, link) + np.log(hp) - logden
        density[~inside] = -np.inf
        return (
            np.clip(cdf, 0, 1),
            np.clip(1 - cdf, 0, 1),
            density,
            dict(grid=grid, indices=indices),
        )
    density = C.A.O.logpdf(h, link) + np.log(hp)
    if link == "exponential":
        density[h < 0] = -np.inf
    return np.exp(logcdf), np.exp(logsf), density, dict(grid=grid, indices=indices)
