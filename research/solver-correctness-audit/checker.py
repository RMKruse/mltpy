"""Independent constrained-solution checker for the #174 solver audit.

Applies the #172 protocol gates to a returned point, independently of the
solver's own diagnostics:

* constraints are rebuilt here from the model definition (shift paths) and
  each row is normalised by a fixed scale taken at the shared start;
* multipliers are refitted with ``scipy.optimize.lsq_linear`` (BVLS, equality
  multipliers free, inequality multipliers >= 0) on the active set chosen at
  three slack thresholds, never taken from the solver;
* stationarity is measured on the gradient of F = f / W (mean NLL per unit
  weight), so adding a constant to f or rescaling the weights cannot change
  the verdict;
* the library's analytic gradient is used only after it agrees with a
  Richardson-extrapolated central difference of the *independent* likelihood
  (unclipped, scipy distributions) at the same point.

Interaction problems have no independent constraint reconstruction here: their
rows come from ``build_constraint_matrices_interaction`` and their objective
oracle is the library likelihood itself.  Records say so (``oracle`` field).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.linalg import null_space
from scipy.optimize import lsq_linear

from mltpy.basis import BernsteinBasis
from mltpy.likelihood import hessian, negative_log_likelihood
from mltpy.variables import CensoredData, CensoringType

type Arr = NDArray[np.float64]
# Any: heterogeneous JSON-like evidence records.
type Record = dict[str, Any]

GATES = {
    "same_param_F": 1e-9,
    "grad_atol": 1e-7,
    "grad_rtol": 1e-6,
    "primal": 1e-8,
    "stationarity": 1e-6,
    "complementarity": 1e-6,
    "curvature": 1e-5,
}
SLACK_THRESHOLDS = (1e-8, 1e-7, 1e-6)

_DISTS: dict[str, Any] = {
    "normal": stats.norm,
    "logistic": stats.logistic,
    "min_extreme_value": stats.gumbel_l,
    "max_extreme_value": stats.gumbel_r,
    "exponential": stats.expon,
    "laplace": stats.laplace,
}


@dataclass
class Problem:
    """A constrained fit problem in canonical coordinates (D = identity)."""

    name: str
    n_theta: int
    W: float
    f_lib: Callable[[Arr], tuple[float, Arr]]
    f_ind: Callable[[Arr], float] | None
    A: Arr  # linear rows A θ >= b
    b: Arr
    C: Arr  # equality rows C θ = d
    d: Arr
    nl: Callable[[Arr], tuple[Arr, Arr]] | None
    anchor: Arr
    hess: Callable[[Arr], Arr] | None = None
    oracle: str = "independent"
    f_grad: Callable[[Arr], float] | None = None
    nonsmooth: bool = False
    s_lin: Arr = field(init=False)
    s_eq: Arr = field(init=False)
    s_nl: Arr = field(init=False)

    def __post_init__(self) -> None:
        self.s_lin = np.maximum.reduce(
            [np.ones(len(self.b)), np.abs(self.b), np.abs(self.A).sum(axis=1)]
        )
        self.s_eq = np.maximum.reduce(
            [np.ones(len(self.d)), np.abs(self.d), np.abs(self.C).sum(axis=1)]
        )
        if self.nl is not None:
            g0, J0 = self.nl(self.anchor)
            self.s_nl = np.maximum.reduce(
                [np.ones(len(g0)), np.abs(g0), np.abs(J0).sum(axis=1)]
            )
        else:
            self.s_nl = np.zeros(0)

    def ineq(self, theta: Arr) -> tuple[Arr, Arr]:
        """Normalised inequality values and Jacobian (linear then nonlinear)."""
        g = (self.A @ theta - self.b) / self.s_lin
        J = self.A / self.s_lin[:, None]
        if self.nl is not None:
            gn, Jn = self.nl(theta)
            g = np.concatenate([g, gn / self.s_nl])
            J = np.vstack([J, Jn / self.s_nl[:, None]])
        return g, J


def shift_problem(case: Record, anchor: Arr) -> Problem:
    """Rebuild a shift-basis problem from its definition, without the library's
    constraint builders: monotonicity D θ_b >= 0, pins, ``lower``/``upper``
    equalities and, for the exponential link, h(a|x_i) >= 0 per row."""
    basis: BernsteinBasis = case["basis"]
    y = case["y"]
    X, xs = case.get("X"), case.get("scaling")
    off = case.get("offset")
    w = case.get("weights")
    cens = case.get("censoring", CensoringType.NONE)
    dist_name = case.get("base_distribution", "normal")
    fixed = case.get("fixed_params") or {}
    p = basis.order + 1
    q = 0 if X is None else X.shape[1]
    q_s = 0 if xs is None else xs.shape[1]
    n_theta = p + q + q_s
    n = y.n if isinstance(y, CensoredData) else len(y)
    W = float(n if w is None else np.sum(w))

    def f_lib(t: Arr) -> tuple[float, Arr]:
        v, g = negative_log_likelihood(
            t, basis, y, X, cens, gradient=True, base_distribution=dist_name,
            weights=w, offset=off, scaling=xs,
        )  # fmt: skip
        return float(v), np.asarray(g, dtype=np.float64)

    def hess(t: Arr) -> Arr:
        return np.asarray(
            hessian(t, basis, y, X, cens, dist_name, weights=w, offset=off,
                    scaling=xs),
            dtype=np.float64,
        )  # fmt: skip

    f_ind = independent_nll(case) if dist_name in _DISTS else None
    # Gradient oracle: for the exponential link the feasible-side branch
    # formulas (log f = −h, log S = −h), whose one-sided derivative at the
    # support kink h = 0 is the one the constrained problem sees (#172 §3:
    # no centred differences across a kink).
    f_grad = independent_nll(case, branch=True) if dist_name == "exponential" else f_ind
    A = np.zeros((p - 1, n_theta))
    A[:, :p] = np.diff(np.eye(p), axis=0)
    b = np.zeros(p - 1)
    C_rows, d_vals = [], []
    for j, v in sorted(fixed.items()):
        e = np.zeros(n_theta)
        e[j] = 1.0
        C_rows.append(e)
        d_vals.append(float(v))
    for j, v in ((0, case.get("lower")), (p - 1, case.get("upper"))):
        if v is not None:
            e = np.zeros(n_theta)
            e[j] = 1.0
            C_rows.append(e)
            d_vals.append(float(v))
    C = np.array(C_rows).reshape(-1, n_theta)
    d = np.array(d_vals)
    nl = None
    if dist_name == "exponential":
        # Bernstein value at the lower support end is e_0, so
        # h(a|x_i) = θ_b[0]·f_i + x_i·β + offset_i, f_i = exp(0.5 x_s,i·γ).
        off_v = np.zeros(n) if off is None else np.broadcast_to(off, (n,))
        Xd = np.zeros((n, 0)) if X is None else X
        Xs = np.zeros((n, 0)) if xs is None else xs

        def nl(t: Arr) -> tuple[Arr, Arr]:
            fac = np.exp(0.5 * Xs @ t[p + q :])
            g = t[0] * fac + Xd @ t[p : p + q] + off_v
            J = np.zeros((n, n_theta))
            J[:, 0] = fac
            J[:, p : p + q] = Xd
            J[:, p + q :] = (0.5 * t[0] * fac)[:, None] * Xs
            return g, J

    prob = Problem(case["name"], n_theta, W, f_lib, f_ind, A, b, C, d, nl, anchor, hess)
    prob.f_grad = f_grad
    prob.nonsmooth = dist_name == "laplace"
    return prob


def independent_nll(case: Record, branch: bool = False) -> Callable[[Arr], float]:
    """Unclipped weighted NLL from scipy distributions (extends #171's oracle
    with weights and all smooth/Laplace links).  Reuses the public Bernstein
    evaluator, so it is not an independent basis oracle (#173 owns that)."""
    basis: BernsteinBasis = case["basis"]
    data = case["y"]
    p = basis.order + 1
    x, xs = case.get("X"), case.get("scaling")
    q = 0 if x is None else x.shape[1]
    dist = _DISTS[case.get("base_distribution", "normal")]
    cd = data if isinstance(data, CensoredData) else CensoredData.from_exact(data)
    n = cd.n
    w = np.ones(n) if case.get("weights") is None else np.asarray(case["weights"])
    off = np.zeros(n) + (0.0 if case.get("offset") is None else case["offset"])
    exact = np.isfinite(cd.exact)
    right = ~exact & np.isposinf(cd.upper)
    left = ~exact & np.isneginf(cd.lower)
    interval = ~exact & ~right & ~left
    B_ex, dB_ex = basis.evaluate(cd.exact[exact]), basis.derivative(cd.exact[exact])
    B_r = basis.evaluate(cd.lower[right])
    B_l = basis.evaluate(cd.upper[left])
    B_il = basis.evaluate(cd.lower[interval])
    B_iu = basis.evaluate(cd.upper[interval])

    def nll(theta: Arr) -> float:
        fac = np.ones(n) if xs is None else np.exp(0.5 * (xs @ theta[p + q :]))
        shift = off + (0.0 if x is None else x @ theta[p : p + q])
        tb = theta[:p]
        ll = np.zeros(n)
        if branch:  # exponential, feasible-side branch formulas
            he = B_ex @ tb * fac[exact] + shift[exact]
            ll[exact] = -he + np.log(dB_ex @ tb * fac[exact])
            ll[right] = -(B_r @ tb * fac[right] + shift[right])
            hl = B_l @ tb * fac[left] + shift[left]
            with np.errstate(divide="ignore", invalid="ignore"):
                ll[left] = np.log(-np.expm1(-hl))
            lo = B_il @ tb * fac[interval] + shift[interval]
            hi = B_iu @ tb * fac[interval] + shift[interval]
            with np.errstate(over="ignore"):
                ll[interval] = -lo + np.log(-np.expm1(-(hi - lo)))
            pos = w > 0
            return float(-(w[pos] * ll[pos]).sum())
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ll[exact] = dist.logpdf(B_ex @ tb * fac[exact] + shift[exact]) + np.log(
                dB_ex @ tb * fac[exact]
            )
            ll[right] = dist.logsf(B_r @ tb * fac[right] + shift[right])
            ll[left] = dist.logcdf(B_l @ tb * fac[left] + shift[left])
            lo = B_il @ tb * fac[interval] + shift[interval]
            hi = B_iu @ tb * fac[interval] + shift[interval]
            a, c = dist.logsf(lo), dist.logsf(hi)
            ll[interval] = a + np.log(-np.expm1(c - a))
        pos = w > 0
        return float(-(w[pos] * ll[pos]).sum())

    return nll


def _fd_grad(f: Callable[[Arr], float], theta: Arr, h: float) -> Arr:
    """Richardson-extrapolated central differences, step h·max(1, |θ_j|)."""
    g = np.empty_like(theta)
    for j in range(theta.size):
        hj = h * max(1.0, abs(theta[j]))
        e = np.zeros_like(theta)
        e[j] = 1.0

        def d(s: float) -> float:
            return (f(theta + s * e) - f(theta - s * e)) / (2 * s)

        g[j] = (4 * d(hj / 2) - d(hj)) / 3
    return g


def _multipliers(grad: Arr, Ceq: Arr, Aact: Arr) -> tuple[Arr, Arr, Arr]:
    """λ free, μ >= 0 minimising ||grad − Cᵀλ − Aᵀμ||₂ (BVLS)."""
    M = np.hstack([Ceq.T, Aact.T]) if Ceq.size + Aact.size else np.zeros((grad.size, 0))
    if M.shape[1] == 0:
        return np.zeros(0), np.zeros(0), grad.copy()
    lb = np.r_[np.full(Ceq.shape[0], -np.inf), np.zeros(Aact.shape[0])]
    sol = lsq_linear(M, grad, bounds=(lb, np.inf), method="bvls", tol=1e-14)
    z = sol.x
    return z[: Ceq.shape[0]], z[Ceq.shape[0] :], grad - M @ z


def check(prob: Problem, theta: Arr, *, curvature: bool = True) -> Record:
    """All #172 constrained-solution gates at ``theta``; see module docstring."""
    theta = np.asarray(theta, dtype=np.float64)
    rec: Record = {"oracle": prob.oracle}
    try:
        f_lib, g_lib = prob.f_lib(theta)
    except Exception as exc:  # recorded, the verdict becomes rejected
        return {
            **rec,
            "verdict": "rejected",
            "reasons": [f"library NLL raised {exc!r}"],
        }
    rec["F_lib"] = f_lib / prob.W
    reasons: list[str] = []
    f_ref = prob.f_ind if prob.f_ind is not None else (lambda t: prob.f_lib(t)[0])
    f_ind = f_ref(theta)
    rec["F_ind"] = f_ind / prob.W
    if not np.isfinite(f_ind):
        reasons.append("independent NLL not finite at returned θ")
        return {**rec, "verdict": "rejected", "reasons": reasons}
    rec["same_param_dF"] = abs(f_ind - f_lib) / prob.W
    # Gradient oracle on F.
    G = g_lib / prob.W
    try:
        f_g = prob.f_grad if prob.f_grad is not None else f_ref
        fd1 = _fd_grad(lambda t: f_g(t) / prob.W, theta, 1e-4)
        fd2 = _fd_grad(lambda t: f_g(t) / prob.W, theta, 5e-5)
        rec["grad_oracle_resolution"] = float(np.max(np.abs(fd1 - fd2)))
        err = np.abs(fd1 - G)
        tol = GATES["grad_atol"] + GATES["grad_rtol"] * np.maximum(
            np.abs(fd1), np.abs(G)
        )
        rec["grad_err_max"] = float(err.max())
        rec["grad_ok"] = bool(np.all(err <= tol)) and bool(np.all(np.isfinite(fd1)))
    except Exception as exc:
        rec["grad_ok"] = False
        rec["grad_err_max"] = repr(exc)
    # Feasibility.
    g, J = prob.ineq(theta)
    ceq = (prob.C @ theta - prob.d) / prob.s_eq if prob.d.size else np.zeros(0)
    Cn = prob.C / prob.s_eq[:, None] if prob.d.size else np.zeros((0, theta.size))
    rec["min_slack_norm"] = float(g.min()) if g.size else None
    rec["primal_viol"] = float(
        max(np.max(-g, initial=0.0), np.max(np.abs(ceq), initial=0.0))
    )
    feas = rec["primal_viol"] <= GATES["primal"]
    per: dict[str, Record] = {}
    for tau in SLACK_THRESHOLDS:
        act = g <= tau
        lam, mu, r = _multipliers(G, Cn, J[act])
        Ja = np.vstack([Cn, J[act]])
        sv = np.linalg.svd(Ja, compute_uv=False) if Ja.size else np.zeros(0)
        rank_tol = 100 * np.finfo(float).eps * max(Ja.shape) * (sv[0] if sv.size else 0)
        comp = np.abs(mu * g[act])
        per[f"{tau:g}"] = {
            "n_active": int(act.sum()),
            "stationarity": float(np.max(np.abs(r))),
            "complementarity_sum": float(comp.sum()),
            "complementarity_max": float(comp.max(initial=0.0)),
            "rank": int(np.sum(sv > rank_tol)),
            "rank_x10": [
                int(np.sum(sv > rank_tol * 10)),
                int(np.sum(sv > rank_tol / 10)),
            ],
            "sigma_min": float(sv[-1]) if sv.size else None,
            "rows": int(Ja.shape[0]),
            "mu_max": float(mu.max(initial=0.0)),
            "pass": bool(
                feas
                and np.max(np.abs(r)) <= GATES["stationarity"]
                and comp.sum() <= GATES["complementarity"]
            ),
            "_mu": mu,
            "_act": act,
        }
    passes = [v["pass"] for v in per.values()]
    if not feas:
        verdict = "rejected"
        reasons.append(f"primal violation {rec['primal_viol']:.3g} > 1e-8")
    elif all(passes):
        verdict = "accepted"
    elif not any(passes):
        verdict = "rejected"
        mid = per["1e-07"]
        reasons.append(
            f"stationarity {mid['stationarity']:.3g} / complementarity "
            f"{mid['complementarity_sum']:.3g} at every slack threshold"
        )
    else:
        verdict = "inconclusive"
        reasons.append("pass/fail depends on the activity threshold")
    if prob.nonsmooth and verdict != "rejected" or (prob.nonsmooth and feas):
        verdict = "inconclusive"
        reasons.append(
            "nonsmooth objective (Laplace kink): smooth KKT/oracle gates do not "
            "apply; subgradient analysis not performed"
        )
    if verdict == "accepted" and not rec.get("grad_ok", False):
        verdict = "inconclusive"
        reasons.append("library gradient disagrees with the independent oracle")
    # Second order on the critical cone's linear part (regular, linear-active only).
    mid = per["1e-07"]
    rec["curvature_min"] = None
    if curvature and prob.hess is not None and verdict == "accepted":
        strong = mid["_act"].copy()
        strong[mid["_act"]] = mid["_mu"] > 1e-8
        nl_active = prob.nl is not None and bool(np.any(strong[len(prob.b) :]))
        if nl_active:
            rec["curvature_min"] = "not assessed (nonlinear active rows)"
        else:
            Z = (
                null_space(np.vstack([Cn, J[strong]]))
                if (Cn.size or strong.any())
                else np.eye(theta.size)
            )
            if Z.shape[1]:
                H = prob.hess(theta) / prob.W
                ev = np.linalg.eigvalsh(Z.T @ H @ Z)
                rec["curvature_min"] = float(ev.min())
                if ev.min() < -GATES["curvature"]:
                    verdict = "rejected"
                    reasons.append(f"negative critical curvature {ev.min():.3g}")
            else:
                rec["curvature_min"] = "null space empty (vertex)"
    rec["per_threshold"] = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
        for k, v in per.items()
    }
    rec["stationarity"] = mid["stationarity"]
    rec["complementarity"] = mid["complementarity_sum"]
    rec["verdict"] = verdict
    rec["reasons"] = reasons
    return rec


def returned_multiplier_residual(
    prob: Problem,
    theta: Arr,
    A_rep: Arr | None,
    C_rep: Arr | None,
    mu: Arr | None,
    lam: Arr | None,
) -> float | None:
    """||∇F − Aᵀμ − Cᵀλ||∞ / W using the *solver's returned* multipliers and
    reported rows: do they certify the returned point?"""  # fmt: skip
    if mu is None or A_rep is None:
        return None
    _, g = prob.f_lib(theta)
    r = g - A_rep.T @ mu
    if lam is not None and C_rep is not None and lam.size:
        r = r - C_rep.T @ lam
    return float(np.max(np.abs(r)) / prob.W)
