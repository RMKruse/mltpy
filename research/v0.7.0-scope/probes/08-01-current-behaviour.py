"""Probe 08-01: what each v0.7.0 candidate does today on InteractionBasis (HEAD)."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np
from mltpy import (
    MLT,
    BernsteinBasis,
    CensoredData,
    CensoringType,
    ConditionalTransformationModel as CTM,
    InteractionBasis,
    OneHotBasis,
    OptimizerConfig,
    anova,
)
from mltpy.tram import BoxCox, Coxph

rng = np.random.default_rng(0)
n = 300
x = rng.uniform(0, 1, n)
s = rng.integers(0, 2, n).astype(float)
z = rng.normal(size=n)
y = (1 + x) * rng.normal(size=n) + 2 * x
sup = (float(y.min()) - 0.5, float(y.max()) + 0.5)
yb = lambda k=4: BernsteinBasis(order=k, support=sup)  # noqa: E731
xb = BernsteinBasis(order=2, support=(0.0, 1.0))


def call(label, fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = fn()
            res = getattr(out, "shape", None) or (repr(out)[:100].replace("\n", " "))
            msg = f"OK {res}"
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {str(e)[:150]}"
    extra = f"  [warns: {', '.join(sorted({type(i.message).__name__ + ': ' + str(i.message)[:70] for i in w}))}]" if w else ""
    print(f"{label:58s} -> {msg}{extra}")


cfg = OptimizerConfig(random_state=0)


def fit(basis, y=y, X=x, dist="normal", scaling=None, cens=CensoringType.NONE, cfg=cfg, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CTM(basis, base_distribution=dist, scaling=scaling, censoring=cens, optimizer_config=cfg)
        m.fit(y, X=X, **k)
    return m


m = fit(InteractionBasis(yb(), xb))
ms = fit(InteractionBasis(yb(), xb), scaling=z)
grid = np.linspace(sup[0] + 0.5, sup[1] - 0.5, 5)
print("unscaled", m.result_.verification["verdict"], "scaled", ms.result_.verification["verdict"])
for lab, mm in (("unscaled", m), ("scaled", ms)):
    kw = {} if mm is m else {"X_scale": np.array([0.3])}
    for t in ("score", "cox-snell", "deviance"):
        call(f"(a) residuals({t}) {lab}", lambda t=t: mm.residuals(t))
    for wh in ("trafo", "distribution", "survivor", "density", "hazard", "cumhazard"):
        call(f"(b,c) confband({wh}) {lab}", lambda wh=wh: mm.confband(grid, X=np.array([0.5]), what=wh, **kw))
    call(f"(g) confint(profile, parm=[0]) {lab}", lambda: mm.confint(parm=[0], type="profile"))
    call(f"    confint(wald) {lab}", lambda: mm.confint())
    call(f"    sandwich_se {lab}", lambda: mm.sandwich_se())
    call(f"    estfun {lab}", lambda: mm.estfun())
    call(f"    wald_test Theta[0,0]=Theta[0,1] {lab}", lambda: mm.wald_test(np.eye(mm.theta_.size)[[0]] - np.eye(mm.theta_.size)[[1]]))
    call(f"    simulate {lab}", lambda: mm.simulate(5, X=np.full(5, 0.5), random_state=0, **({} if mm is m else {"X_scale": np.full((5, 1), 0.3)})))
    call(f"(l) plot {lab}", lambda: mm.plot(grid, X=np.array([[0.2], [0.8]])))
# (c) shift path cumhazard
sh = fit(yb(), X=x[:, None])
call("(c) shift confband(cumhazard)", lambda: sh.confband(grid, X=np.array([0.5]), what="cumhazard"))
call("(c) shift predict(cumhazard)", lambda: sh.predict(grid, X_new=np.full((5, 1), 0.5), what="cumhazard"))
call("(c) interaction predict(cumhazard)", lambda: m.predict(grid, X_new=np.full(5, 0.5), what="cumhazard"))
call("(l) plot shift model with X, no arg", lambda: sh.plot(grid))
call("(l) plot shift model, X given", lambda: sh.plot(grid, X=np.array([[0.5]])))
# (d) censored
yp = np.exp(y / 4)
ev = rng.uniform(size=n) < 0.7
supp = (0.0, float(yp.max()) + 0.5)
cd = CensoredData.right_censored(yp, ~ev)
ipb = InteractionBasis(BernsteinBasis(order=4, support=supp), OneHotBasis(2))
call("(d) right-censored onehot x bs", lambda: fit(ipb, y=cd, X=s, dist="min_extreme_value", cens=CensoringType.RIGHT))
call("(d) Coxph(interacting=onehot) censored", lambda: Coxph(support=supp, order=4, interacting=OneHotBasis(2)).fit(cd, X=s))
tr = CensoredData.exact_obs(yp) if hasattr(CensoredData, "exact_obs") else None
# (f)
for kw in ({"fixed_params": {0: -2.0}}, {"lower": -2.0}, {"upper": 3.0}):
    call(f"(f) {kw}", lambda kw=kw: fit(InteractionBasis(yb(), xb), cfg=OptimizerConfig(random_state=0, **kw)))
# (h)
ype = yp
call("(h) exponential unscaled", lambda: fit(ipb, y=ype, X=s, dist="exponential"))
call("(h) exponential + scaling", lambda: CTM(ipb, base_distribution="exponential", scaling=z))
# (i) multi-column X
call("(i) X with two columns", lambda: fit(InteractionBasis(yb(), xb), X=np.column_stack([x, z])))
call("(i) onehot, X two columns", lambda: fit(ipb, y=yp, X=np.column_stack([s, z])))
# (j)
bc = BoxCox(support=sup, order=4, interacting=OneHotBasis(2))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    bc.fit(y, X=s)
call("(j) fitted_transformation", lambda: bc.fitted_transformation(grid))
call("(j) beta_", lambda: bc.beta_)
call("(j) coef_ on CTM (ADR 0001 says 2-D)", lambda: m.coef_)
call("(j) coef_ on BoxCox", lambda: bc.coef_)
call("(j) gamma_ unscaled (ADR 0003 says None)", lambda: m.gamma_)
call("(j) predict trafo", lambda: bc.predict(grid, X_new=np.zeros(5), what="trafo"))
# (k)
call("(k) score_test attr", lambda: getattr(m, "score_test"))
call("(k) anova shift vs interaction", lambda: anova(sh, m))
call("    score(newdata)", lambda: m.score(y, X=x))
call("    summary scaled", lambda: ms.summary() if hasattr(ms, "summary") else "none")
print("AIC/BIC", m.aic(), m.bic(), "n_free", m.n_free_params_)
