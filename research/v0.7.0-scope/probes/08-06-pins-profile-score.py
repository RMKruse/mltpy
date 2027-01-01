"""Probe 08-06: pins, theta_start, profile confint() and a score test on InteractionBasis.

Prototype for (f), (g), (k). Pins enter auglag as the equality rows it already takes on the
shift path (`FitRows.matrices.C_eq`); starts are projected per column. No library file changes.
"""

from __future__ import annotations

import importlib.util
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import mltpy.optimizer as opt
import numpy as np
from mltpy import BernsteinBasis, CensoredData, CensoringType, Coxph, InteractionBasis, OneHotBasis
from mltpy import ConditionalTransformationModel as CTM
from mltpy import OptimizerConfig
from mltpy._covariance import covariance, standard_errors
from mltpy._profile import InnerFitFailure, profile_interval
from mltpy.constraints import ConstraintMatrices
from mltpy.likelihood import _get_dist
from scipy.stats import chi2

warnings.simplefilter("ignore")
here = Path(__file__).parent
R = Path(sys.argv[1])
sp = importlib.util.spec_from_file_location("gen", here / "08-04-general-interaction-design.py")
gen = importlib.util.module_from_spec(sp)
sp.loader.exec_module(gen)

_rows0 = opt.FitRows.interaction.__func__
_run0 = opt._optimize_interaction
PINS: dict[int, float] = {}
START: list = [None]


def _rows(cls, basis, **kw):
    r = _rows0(cls, basis, **kw)
    if not PINS:
        return r
    C = np.eye(r.total_params)[list(PINS)]
    keep = ~np.all(np.delete(r.matrices.A_ineq, list(PINS), axis=1) == 0, axis=1)
    cm = ConstraintMatrices(r.matrices.A_ineq[keep], r.matrices.b_ineq[keep], C, np.array(list(PINS.values())))
    return replace(r, matrices=cm, pins=dict(PINS), pin_rows=dict(PINS))


def _project(theta, p, q):
    """Per column: sort, then clip between the pins (what _project_shift_start does for one column)."""
    t = theta.copy()
    for j in range(q):
        col, lo, hi = np.sort(t[j : p * q : q]), np.full(p, -np.inf), np.full(p, np.inf)
        for k, v in PINS.items():
            if k < p * q and k % q == j:
                lo[k // q :] = np.maximum(lo[k // q :], v)
                hi[: k // q + 1] = np.minimum(hi[: k // q + 1], v)
        t[j : p * q : q] = np.clip(col, lo, hi)
    for k, v in PINS.items():
        t[k] = v
    return t


def _run(problem, config):
    start = START[0] if START[0] is not None else problem.start
    return _run0(replace(problem, start=opt._frozen(_project(np.asarray(start), problem.p, problem.q))), config)


opt.FitRows.interaction = classmethod(_rows)
opt._optimize_interaction = _run
opt._reject_interaction_options = lambda *a, **k: None


def refit(m, pins, start=None):
    PINS.clear(), PINS.update(pins)
    START[0] = start
    try:
        return opt._optimize(m.basis, m._y_train_, X=m._X_train_, config=OptimizerConfig(random_state=0, search_budget=1),
                             base_distribution=m.base_distribution, scaling=m.scaling)
    finally:
        PINS.clear()
        START[0] = None


def profile(m, j, level=0.95):
    def f(v):
        r = refit(m, {j: v}, m.theta_)
        if not r.converged:
            raise InnerFitFailure(str(r.verification["reason"]))
        f.n += 1
        return r.log_likelihood

    f.n = 0
    se = float(standard_errors(m._vcov("active"))[j])
    out = profile_interval(f, j=j, theta_hat=float(m.theta_[j]), ll_hat=m.result_.log_likelihood,
                           total_weight=float(m.n_obs_), se=se, lower=None, upper=None, feasible_range=False,
                           level=level, strict=False, warning=UserWarning)
    return out, f.n


ref = Path("/Users/entropy/Git/mltpy/reference")
y, x = np.loadtxt(ref / "interaction_bs_bs_y_train.txt"), np.loadtxt(ref / "interaction_bs_bs_x_train.txt")
ab = tuple(np.loadtxt(ref / "interaction_bs_bs_y_support.txt"))
m = CTM(InteractionBasis(BernsteinBasis(2, ab), BernsteinBasis(2, (0.0, 1.0))), optimizer_config=OptimizerConfig(random_state=0))
m.fit(y, X=x)
print("(f) pinned bs x bs fits (compare with the PIN lines of 08-06-r-pins-score.R)")
for lab, p in (("Bs2(y):Bs1(x)=0.5", {1 * 3 + 0: 0.5}), ("Bs1(y):Bs3(x)=-4", {2: -4.0}), ("two pins", {3: 0.5, 2 * 3 + 1: 2.0})):
    r = refit(m, p)
    print(f"  {lab:20s} ll {r.log_likelihood:.12f} {r.verification['verdict']} max pin error {max(abs(r.theta[k] - v) for k, v in p.items()):.1e}")

print("(g) profile intervals: one-hot strata against the per-stratum shift models' own profile confint()")
rng = np.random.default_rng(3)
s = rng.integers(0, 2, 300).astype(float)
yy = np.where(s == 1, rng.normal(0.5, 1.5, 300), rng.logistic(0, 0.6, 300))
sup = (yy.min() - 0.3, yy.max() + 0.3)
yb = BernsteinBasis(4, sup)
ms = CTM(InteractionBasis(yb, OneHotBasis(2)), optimizer_config=OptimizerConfig(random_state=0))
ms.fit(yy, X=s)
t0 = time.time()
prof = np.array([profile(ms, j)[0] for j in range(10)])
nfit = sum(profile(ms, j)[1] for j in range(2))
t1 = time.time() - t0
sub = np.empty((5, 2, 2))
for k in (0, 1):
    mk = CTM(yb, optimizer_config=OptimizerConfig(random_state=0))
    mk.fit(yy[s == k])
    sub[:, k] = mk.confint(type="profile")
print(f"  10 intervals, max |difference| {np.nanmax(np.abs(prof.reshape(5, 2, 2) - sub)):.1e}, NaN here/there "
      f"{np.isnan(prof).sum()}/{np.isnan(sub).sum()}, about {nfit / 2:.0f} refits each, {t1:.1f} s in all")
t0 = time.time()
print("  bs x bs, all 9:", " ".join(f"[{a:.2f},{b:.2f}]" for (a, b), _ in (profile(m, j) for j in range(9))), f"{time.time() - t0:.1f} s")
wz = rng.normal(size=300)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mz = CTM(m.basis, scaling=wz, optimizer_config=OptimizerConfig(random_state=0))
    mz.fit(y, X=x)
(lo, hi), nf = profile(mz, 9)
print(f"  gamma on a scaled bs x bs fit: profile [{lo:.4f}, {hi:.4f}] ({nf} refits), Wald {np.round(mz.confint(parm=[9])[0], 4)}")

print("(k) score tests")
D = _get_dist("normal")
# gamma = 0 on the scaled interaction model: the constrained fit is the unscaled fit
th0 = np.r_[m.theta_, 0.0]
from mltpy.likelihood import _InteractionDesign  # noqa: E402

d = _InteractionDesign.build(m.basis, y, x[:, None], None, None, wz[:, None])
U = -d.nll_and_grad(th0, D)[1]
V = np.linalg.inv(d.hessian(th0, D))
W = mz.theta_[9] ** 2 / mz.vcov()[9, 9]
LR = 2 * (mz.result_.log_likelihood - m.result_.log_likelihood)
print(f"  H0 gamma=0, scaled bs x bs: score chi2 {U @ V @ U:.4f}  Wald {W:.4f}  LR {LR:.4f}  (nuisance score max {np.abs(U[:9]).max():.1e})")
c = np.genfromtxt(R / "cox.csv", delimiter=",", names=True)
cd = CensoredData.right_censored(c["time"], c["ev"] == 0)
supc = tuple(np.loadtxt(R / "cox_support.txt"))
mc = Coxph(support=supc, order=4, optimizer_config=OptimizerConfig(random_state=0, fixed_params={5: 0.0}))
mc.fit(cd, X=c["z"])
H = mc.hessian_
print(f"  H0 beta=0, shift Coxph on HEAD through fixed_params: Z {mc.estfun()[:, 5].sum() * np.sqrt(np.linalg.inv(H)[5, 5]):.8f} (R: SCORE shift z)")
# stratified Cox with a shift: constrained fit = strata only, on the general design of 08-04
s2 = c["s"]
ib = InteractionBasis(BernsteinBasis(4, supc), OneHotBasis(2))
opt._optimize_interaction = _run0
r0, _ = gen.fit(ib, cd, s2, CensoringType.RIGHT)
dz = gen.GenDesign(ib, cd, s2, CensoringType.RIGHT, Z=c["z"][:, None])
M = _get_dist("min_extreme_value")
th = np.r_[r0.theta, 0.0]
V = covariance(dz.hessian(th, M), A_ineq=None, mu_ineq=None, fixed=None, total_weight=400.0, regularize="active").matrix
print(f"  H0 beta=0, stratified Cox (prototype design): Z {-dz.nll_and_grad(th, M)[1][10] * np.sqrt(V[10, 10]):.8f} (R: SCORE strata z)")
print("  chi2 5% critical value", round(chi2.ppf(0.95, 1), 3))
