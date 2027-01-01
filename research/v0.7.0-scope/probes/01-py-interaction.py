"""What mltpy's interaction path does today, and parity of what #119 / #121 need.

Usage: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<repo>/src python 01-py-interaction.py <resid.json from 01-r-residuals.R> <calpha.json>
"""

import json
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np
from mltpy import (MLT, BernsteinBasis, BoxCox, CensoredData, CensoringType, Coxph, InteractionBasis,
                   OneHotBasis, OptimizerConfig, anova)
from mltpy import ConditionalTransformationModel as CTM
from mltpy._covariance import delta_method_variance
from mltpy._transformation import fitted_transformation
from mltpy.likelihood import _exact_neg_score, _get_dist

ref = json.load(open(sys.argv[1]))
D = {k: np.array(v) for k, v in ref["data"].items() if k != "s"}
s = np.array([{"a": 0, "b": 1, "c": 2}[v] for v in ref["data"]["s"]], float)
y, x, z, sup, w = D["y"], D["x"], D["z"], tuple(ref["sup"]), np.array(ref["w"], float)
By = BernsteinBasis(3, sup)
BASES = {"bsbs": (InteractionBasis(By, BernsteinBasis(1, (0.0, 1.0))), x),
         "ohbs": (InteractionBasis(By, OneHotBasis(3)), s)}
NAME = {"normal": "normal", "logistic": "logistic", "minimum extreme value": "min_extreme_value"}

print("== 1. residuals at R's theta: r = w * (-psi(h)), scaling: w * (-psi(h) h - 1) / 2")
for nm in ("bsbs", "ohbs", "bsbs_z", "ohbs_z", "bsbs_w", "bsbs_zw", "bsbs_logis", "bsbs_mev"):
    e = ref[nm]
    basis, X = BASES[nm[:4]]
    p, q = 4, basis.n_x_params
    c = np.array(e["coef"])
    th = np.r_[c[: p * q].reshape(q, p).T.ravel(), c[p * q:]]  # R: y fastest; mltpy: row-major
    zz = z[:, None] if "z" in nm[4:] else None
    ww = w if nm.endswith("w") else np.ones_like(y)
    tr = fitted_transformation(basis, th, zz)
    h = tr.evaluate(y, X, zz, None).h
    ns = _exact_neg_score(h, _get_dist(NAME[e["dist"]]))
    r1 = np.abs(ww * ns - np.array(e["resid"])).max()
    r2 = np.abs(ww * 0.5 * (ns * h - 1) - np.array(e["scaling"])).max()
    print(f"   {nm:11s} shifting {r1:.1e}   scaling {r2:.1e}")


def t(label, f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            r = f()
            st = "ok"
        except Exception as ex:  # noqa: BLE001
            r, st = None, f"{type(ex).__name__}: {str(ex)[:110]}"
    k = sorted({type(i.message).__name__ for i in W})
    print(f"   {label:40s} {st}{'  [' + ','.join(k) + ']' if k else ''}")
    return r


cfg = OptimizerConfig(random_state=0)
print("== 2. methods on fitted interaction models")
fits = {}
for nm in ("bsbs", "ohbs", "bsbs_z", "ohbs_z"):
    basis, X = BASES[nm[:4]]
    zz = z[:, None] if nm.endswith("z") else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CTM(basis, optimizer_config=cfg, scaling=zz).fit(y, X=X)
    fits[nm] = (m, X, zz)
    print(f"-- {nm}: loglik - R = {m.result_.log_likelihood - ref[nm]['loglik']:+.2e}, converged {m.result_.converged}")
    kw = {} if zz is None else {"X_scale_new": zz[:3]}
    ks = {} if zz is None else {"X_scale": zz[:3]}
    for ty in ("score", "cox-snell", "deviance"):
        t(f"residuals({ty})", lambda ty=ty: m.residuals(ty))
    t("confband()", lambda: m.confband(np.linspace(*sup, 5), X=X[:1]))
    V = t("vcov()", m.vcov)
    t("standard_errors()", m.standard_errors)
    ef = t("estfun()", m.estfun)
    t("sandwich_vcov()", m.sandwich_vcov)
    R = np.zeros((1, m.theta_.size)); R[0, 0], R[0, 1] = 1, -1
    t("wald_test()", lambda: m.wald_test(R))
    t("confint(wald)", m.confint)
    t("confint(profile)", lambda: m.confint(parm=[0], type="profile"))
    t("aic(), bic()", lambda: (m.aic(), m.bic()))
    t("score(new data)", lambda: m.score(y[:3], X[:3], **({} if zz is None else {"X_scale": zz[:3]})))
    t("simulate()", lambda: m.simulate(3, X=X[:3], random_state=0, **ks))
    for wh in ("distribution", "cumhazard", "quantile"):
        t(f"predict({wh})", lambda wh=wh: m.predict(np.array([.3, .5, .7]), X_new=X[:3], what=wh, **kw))
    t("plot()", lambda: m.plot(y[:20], X=X[:2]))
t("anova(bsbs, bsbs_z)", lambda: anova(fits["bsbs"][0], fits["bsbs_z"][0]))

print("== 3. data and model forms the path refuses")
ev = np.arange(len(y)) % 4 == 0
t("right-censored rows", lambda: Coxph(support=sup, interacting=OneHotBasis(3), optimizer_config=cfg).fit(CensoredData.right_censored(y, ev), X=s))
t("y | s ~ x1 (extra shift column)", lambda: BoxCox(support=sup, interacting=OneHotBasis(3), optimizer_config=cfg).fit(y, X=np.c_[s, D["x1"]]))
t("pins (lower/upper)", lambda: CTM(BASES["ohbs"][0], optimizer_config=OptimizerConfig(random_state=0, fixed_params={0: -3.0})).fit(y, X=s))
b = t("BoxCox(interacting) fit", lambda: BoxCox(support=sup, interacting=OneHotBasis(3), optimizer_config=cfg).fit(y, X=s))
print("   summary has a coefficient table:", "Coefficients" in b.summary())
bz = t("BoxCox(interacting, scaling) fit", lambda: BoxCox(support=sup, interacting=OneHotBasis(3), scaling=z[:, None], optimizer_config=cfg).fit(y, X=s))
print("   scaled summary has a scaling table:", "Scaling coefficients" in bz.summary())

print("== 4. confband estimate and SE from mltpy's Jacobian and vcov against R's X, V (R's theta)")
cal = json.load(open(sys.argv[2]))
for nm in ("bsbs", "ohbs"):
    e = cal[f"{nm}_K20"]; basis, X = BASES[nm]
    p, q = 4, basis.n_x_params
    perm = np.arange(p * q).reshape(q, p).T.ravel()  # position in R's vector of mltpy's entry
    th = np.array(e["coef"])[perm]; Vr = np.array(e["V"])[np.ix_(perm, perm)]
    evl = fitted_transformation(basis, th, None).evaluate(np.array(e["q"]), X[:1], None, None, jacobian=True)
    seR = np.sqrt(np.einsum("ij,jk,ik->i", np.array(e["X"]), np.array(e["V"]), np.array(e["X"])))
    se1 = np.sqrt(delta_method_variance(evl.dh_dtheta, Vr))
    se2 = np.sqrt(delta_method_variance(evl.dh_dtheta, fits[nm][0].vcov()))
    est = np.array(e["X"]) @ np.array(e["coef"])
    print(f"   {nm}: est {np.abs(evl.h - est).max():.1e}  se with R's V {np.abs(se1 / seR - 1).max():.1e}  "
          f"se with mltpy's own fit {np.abs(se2 / seR - 1).max():.1e}  h of own fit {np.abs(fits[nm][0]._transformation().evaluate(np.array(e['q']), X[:1], None, None).h - est).max():.1e}")
