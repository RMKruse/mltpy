"""Probe 08-04: can the shift path's censored kernels carry the interaction path?

Prototype for (d) censoring, (e) truncation, (i) a shift block beta and (h)
exponential + scaling. A "row-bound" basis evaluates a(y) (x) b(x_i) at each group's
rows, so `_CensoredDesign` runs with p := p*q and theta = [vec_C(Theta) | beta | gamma].
It is injected into the library's own interaction problem, solvers, polish and gate by
patching two names in `mltpy.optimizer`; no library file changes. R references from 08-02.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import mltpy.optimizer as opt
import numpy as np
from mltpy import BernsteinBasis, CensoredData, CensoringType, InteractionBasis, OneHotBasis
from mltpy import ConditionalTransformationModel as CTM
from mltpy import OptimizerConfig
from mltpy.basis import _kron_rows
from mltpy.constraints import ConstraintMatrices, build_constraint_matrices_interaction
from mltpy.likelihood import _CensoredDesign, _get_dist

R = Path(sys.argv[1])
rd = lambda f: np.loadtxt(R / f)  # noqa: E731
NONE, RIGHT, INT = CensoringType.NONE, CensoringType.RIGHT, CensoringType.INTERVAL


class RowBasis:
    """a(y) (x) b(x_i), with the rows of each prepared group looked up by array id."""

    def __init__(self, ib, x):
        self.ib, self.x, self.order, self.support, self.rows = ib, x, ib.n_params - 1, ib.support, {}

    def bind(self, design):
        def add(v, r):
            self.rows[id(v)] = (v, self.x if r.index is None else self.x[r.index])

        g = design.kernels.rows
        pts = [g] if hasattr(g, "y") else [g.exact, g.censored]
        if not hasattr(g, "y") and g.interval is not None:
            iv = g.interval
            pts += [iv.only_hi, iv.only_lo]
            if iv.both is not None:
                add(iv.both.lower, iv.both.rows), add(iv.both.upper, iv.both.rows)
        t = design.truncation
        if t is not None:
            add(t.window.lower, t.window.rows), add(t.window.upper, t.window.rows)
            pts += [t.upper_only, t.lower_only]
        for p in pts:
            if p is not None:
                add(p.y, p.rows)

    def evaluate(self, y):
        return _kron_rows(self.ib.y_basis.evaluate(y), self.ib.x_basis.evaluate(self.rows[id(y)][1]))

    def evaluate_with_derivative(self, y):
        A, D = self.ib.y_basis.evaluate_with_derivative(y)
        B = self.ib.x_basis.evaluate(self.rows[id(y)][1])
        return _kron_rows(A, B), _kron_rows(D, B)


class GenDesign:
    """What `_InteractionProblem.build` needs, answered by a `_CensoredDesign`."""

    def __init__(self, ib, y, x, cens, Z=None, S=None, weights=None, offset=None, inner=None, rb=None):
        self.basis, self.y, self.X, self.cens, self.Z, self.S = ib, y, x, cens, Z, S
        self.weights, self.offset = weights, offset
        q = (0 if Z is None else Z.shape[1]) + (0 if S is None else S.shape[1])
        # the problem reads only scaling.shape[1]: the unconstrained trailing columns
        self.scaling = np.empty((len(x), q)) if q else None
        self.n = len(x)
        if inner is None:
            rb = RowBasis(ib, np.asarray(x, float).ravel())
            inner = _CensoredDesign.build(rb, y, cens, Z, weights, offset, S)
            rb.bind(inner)
        self.inner, self.rb = inner, rb
        self.nll, self.nll_and_grad = inner.nll, inner.nll_and_grad
        self.hessian, self.score_rows = inner.hessian, inner.score_rows

    def reweighted(self, w):
        inner = self.inner.reweighted(w)
        self.rb.bind(inner)
        return GenDesign(self.basis, self.y, self.X, self.cens, self.Z, self.S, w, self.offset, inner, self.rb)


_orig = opt._InteractionDesign.build
_orig_rows = opt.FitRows.interaction.__func__


def fit(ib, y, x, cens=NONE, dist="min_extreme_value", Z=None, S=None, offset=None, solver="auglag"):
    d = GenDesign(ib, y, x, cens, Z, S, offset=offset)
    opt._InteractionDesign.build = classmethod(lambda cls, *a, **k: d)

    def rows(cls, basis, *, q_s, nonneg_lower, X, offset):
        # (h): without an offset h(a|x_i) >= 0 <=> g(a|x_i) >= 0, since f_i > 0: linear, gamma-free
        if not (nonneg_lower and q_s):
            return _orig_rows(cls, basis, q_s=q_s, nonneg_lower=nonneg_lower, X=X, offset=offset)
        assert offset is None and Z is None
        cm = build_constraint_matrices_interaction(basis, nonneg_lower=True, X=X)
        A = np.hstack([cm.A_ineq, np.zeros((len(cm.b_ineq), q_s))])
        return cls(n_params=basis.n_y_params, total_params=A.shape[1],
                   matrices=ConstraintMatrices(A, cm.b_ineq, np.zeros((0, A.shape[1])), np.zeros(0)))

    opt.FitRows.interaction = classmethod(rows)
    opt._reject_interaction_options = lambda *a, **k: None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = opt._optimize(ib, y, X=np.asarray(x, float)[:, None], censoring=cens, base_distribution=dist,
                          config=OptimizerConfig(solver=solver, random_state=0), offset=offset,
                          scaling=d.scaling)
    return r, d


def fd_check(lab, d, theta, dist):
    ops = _get_dist(dist)
    g, H = d.nll_and_grad(theta, ops)[1], d.hessian(theta, ops)
    e = np.eye(theta.size)
    st = 1e-5
    gfd = np.array([(d.nll(theta + st * v, ops) - d.nll(theta - st * v, ops)) / (2 * st) for v in e])
    Hfd = np.array([(d.nll_and_grad(theta + st * v, ops)[1] - d.nll_and_grad(theta - st * v, ops)[1]) / (2 * st) for v in e])
    s = np.abs(d.score_rows(theta, ops).sum(0) + g).max()
    print(f"  {lab:34s} grad vs FD {np.abs(g - gfd).max() / np.abs(g).max():.1e}  Hessian vs FD "
          f"{np.abs(H - Hfd).max() / np.abs(H).max():.1e}  -sum(score rows)=grad {s:.1e}")


if __name__ == "__main__":
    c = np.genfromtxt(R / "cox.csv", delimiter=",", names=True)
    iv = np.genfromtxt(R / "int.csv", delimiter=",", names=True)
    e = np.loadtxt(R / "trunc.csv", skiprows=1)
    sup = tuple(rd("cox_support.txt"))
    t, ev, s = c["time"], c["ev"] == 1, c["s"]
    z, u = c["z"][:, None], c["u"][:, None]
    yb = BernsteinBasis(4, sup)
    ib = InteractionBasis(yb, OneHotBasis(2))
    cd = CensoredData.right_censored(t, ~ev)
    nan = np.full(len(t), np.nan)
    ci = CensoredData(exact=nan, lower=iv["lo"], upper=iv["hi"])
    ct = CensoredData(exact=cd.exact, lower=cd.lower, upper=cd.upper, trunc_lower=e)

    print("derivatives, theta random in the cone (smooth x-basis, normal and MEV links)")
    rng = np.random.default_rng(0)
    ib2 = InteractionBasis(yb, BernsteinBasis(2, (0.0, 1.0)))
    xc = rng.uniform(size=len(t))
    Th = np.cumsum(np.abs(rng.normal(0.4, 0.3, (5, 3))), 0) - 1.5
    for lab, y_, cens, Z, S in (
        ("right + beta + gamma", cd, RIGHT, z, u), ("interval + beta + gamma", ci, INT, z, u),
        ("left-truncated, right + beta", ct, RIGHT, z, None),
    ):
        th = np.concatenate([Th.ravel(), [0.3] if Z is not None else [], [-0.2] if S is not None else []])
        for dist in ("normal", "min_extreme_value"):
            fd_check(f"{lab} [{dist[:6]}]", GenDesign(ib2, y_, xc, cens, Z, S), th, dist)

    print("\nfits against R mlt 1.8-4 (one-hot x bs, min extreme value)")
    for lab, y_, cens, Z, S in (
        ("strat", cd, RIGHT, None, None), ("stratshift", cd, RIGHT, z, None),
        ("stratscale", cd, RIGHT, None, u), ("stratshiftscale", cd, RIGHT, z, u),
        ("stratint", ci, INT, None, None), ("strattrunc", ct, RIGHT, None, None),
    ):
        thR = rd(f"{lab}_theta.txt")
        thR = np.concatenate([thR[:10].reshape(2, 5).T.ravel(), thR[10:]])
        llR = float(rd(f"{lab}_ll.txt"))
        for solver in ("auglag", "trust-constr", "slsqp"):
            r, d = fit(ib, y_, s, cens, Z=Z, S=S, solver=solver)
            ops = _get_dist("min_extreme_value")
            mine = d.inner.intercept_scores(thR, ops)
            res = np.abs(-mine - rd(f"{lab}_res.txt")).max()
            if y_ is ct and solver == "auglag":  # partition of unity: dl_i/dalpha = sum_j dl_i/dTheta_j
                ef = rd(f"{lab}_estfun.txt")
                print(f"    truncated residuals: |intercept score - sum of own score rows| "
                      f"{np.abs(mine - d.score_rows(thR, ops)[:, :10].sum(1)).max():.1e}; R: |residuals - sum of R's "
                      f"estfun| {np.abs(np.abs(rd(f'{lab}_res.txt')) - np.abs(ef.sum(1))).max():.1e}; "
                      f"|own score rows - R estfun| {np.abs(d.score_rows(thR, ops).sum(1) - ef.sum(1)).max():.1e} "
                      f"(+sign) {np.abs(d.score_rows(thR, ops).sum(1) + ef.sum(1)).max():.1e} (-sign)")
            print(f"  {lab:16s}{solver:13s} {r.verification['verdict']:12s} ll-llR {r.log_likelihood - llR:+.1e}  "
                  f"ll(thetaR)-llR {-d.nll(thR, ops) - llR:+.1e}  |tail block - R| "
                  f"{np.abs(r.theta[10:] - thR[10:]).max() if len(thR) > 10 else 0:.1e}  "
                  f"|theta-R| {np.abs(r.theta - thR).max():.1e}  residuals at R theta {res:.1e}")

    print("\nindependent oracle: one-hot strata = separate shift fits on each stratum")
    for lab, y_, cens in (("right", cd, RIGHT), ("interval", ci, INT), ("trunc+right", ct, RIGHT)):
        r, _ = fit(ib, y_, s, cens)
        ll, th = 0.0, []
        for k in (0, 1):
            m = s == k
            sub = CensoredData(exact=y_.exact[m], lower=y_.lower[m], upper=y_.upper[m],
                               trunc_lower=None if y_.trunc_lower is None else y_.trunc_lower[m])
            mm = CTM(yb, censoring=cens, base_distribution="min_extreme_value",
                     optimizer_config=OptimizerConfig(random_state=0))
            mm.fit(sub)
            ll += mm.result_.log_likelihood
            th.append(mm.theta_)
        print(f"  {lab:12s} ll diff {r.log_likelihood - ll:+.1e}  max|Theta - per-stratum theta| "
              f"{np.abs(r.theta.reshape(5, 2) - np.array(th).T).max():.1e}  verdict {r.verification['verdict']}")

    print("\n(h) exponential + scaling, zero offset: support rows are linear in Theta and gamma-free")
    te = t
    for lab, basis in (("one-hot(2)", ib), ("bs(2)", ib2), ("intercept", None)):
        from mltpy import InterceptBasis
        b_ = basis or InteractionBasis(yb, InterceptBasis(support=(0.0, 1.0)))
        xx = s if lab.startswith("one") else (xc if lab.startswith("bs") else np.zeros(len(t)))
        for solver in ("auglag", "trust-constr", "slsqp"):
            try:
                r, d = fit(b_, te, xx, NONE, dist="exponential", S=u, solver=solver)
                extra = ""
                if lab == "intercept":
                    m = CTM(yb, base_distribution="exponential", scaling=u, optimizer_config=OptimizerConfig(random_state=0))
                    m.fit(te)
                    extra = f"  vs shift path: ll {r.log_likelihood - m.result_.log_likelihood:+.1e} theta {np.abs(r.theta - m.theta_).max():.1e}"
                print(f"  {lab:11s}{solver:13s} {r.verification['verdict']:12s} ll {r.log_likelihood:.6f} restarts {r.n_restarts}"
                      f" gamma {r.theta[-1]:+.5f}{extra}")
            except Exception as exc:  # noqa: BLE001
                print(f"  {lab:11s}{solver:13s} {type(exc).__name__}: {str(exc)[:160]}")
