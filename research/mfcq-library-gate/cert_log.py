"""Certify every library MFCQ-verified gate point with the test checker.

Wraps ``_optimize`` (optimizer and model) to capture the fit's data, and
``mltpy.optimizer.verify``. At each MFCQ-verified gate call it builds the
oracle design from the captured data (rows from the gate's own ``cm``,
gradient from the independent oracle by complex step) and logs ``S.accept``.
"""

import contextvars
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

_LOG = os.environ["CERT_LOG"]
_FIT = contextvars.ContextVar("fit", default=None)


def _h(theta):
    a = np.ascontiguousarray(np.asarray(theta, dtype=np.float64))
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


def _write(rec):
    with open(_LOG, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def _design(oracle, fit):
    from mltpy.basis import BernsteinBasis, InteractionBasis
    from mltpy.variables import CensoredData

    basis, y, X = fit["basis"], fit["y"], fit["X"]
    link = fit["base_distribution"]
    w, off, sc = fit["weights"], fit["offset"], fit["scaling"]
    Xs = None if sc is None else np.asarray(sc, float).reshape(len(sc), -1)
    if isinstance(basis, InteractionBasis):
        if isinstance(y, CensoredData):
            if not np.isfinite(y.exact).all():
                return None, "interaction with censored rows"
            y = y.exact
        yb = basis.y_basis
        a, ad = oracle.bernstein(np.asarray(y, float), yb.order, yb.support)
        xb = basis.x_basis
        x = basis._coerce_x(X)
        if isinstance(xb, BernsteinBasis):
            bx, _ = oracle.bernstein(x, xb.order, xb.support)
        else:
            bx = xb.evaluate(x)  # a design matrix, not the likelihood
        return oracle.InteractionDesign(
            link, a, ad, bx, Xs=Xs, offset=off, weights=w
        ), None
    if type(basis) is not BernsteinBasis:
        return None, f"basis {type(basis).__name__}"
    if isinstance(y, CensoredData):
        exact, lower, upper = y.exact, y.lower, y.upper
        tl, tu = y.trunc_lower, y.trunc_upper
    else:
        exact = lower = upper = np.asarray(y, float)
        tl = tu = None
    Xd = None if X is None else np.asarray(X, float).reshape(len(exact), -1)
    if Xd is not None and Xd.shape[1] == 0:
        Xd = None
    d = oracle.Design(
        link,
        basis.order,
        basis.support,
        np.asarray(exact, float),
        np.asarray(lower, float),
        np.asarray(upper, float),
        X=Xd,
        Xs=Xs,
        offset=off,
        weights=w,
        tl=tl,
        tu=tu,
    )
    return d, None


def pytest_configure(config):
    tests_dir = Path(str(config.rootpath)) / "tests"
    sys.path.insert(0, str(tests_dir))
    import _likelihood_oracle as O
    import _solver_checker as S

    import mltpy.model as model
    import mltpy.optimizer as opt

    orig_opt = opt._optimize

    def wrapped_optimize(
        basis,
        y,
        X=None,
        censoring=None,
        config=None,
        base_distribution="normal",
        weights=None,
        offset=None,
        scaling=None,
        **kw,
    ):
        tok = _FIT.set(
            dict(
                basis=basis,
                y=y,
                X=X,
                base_distribution=base_distribution,
                weights=weights,
                offset=offset,
                scaling=scaling,
            )
        )
        try:
            args = [basis, y, X]
            kwargs = dict(
                config=config,
                base_distribution=base_distribution,
                weights=weights,
                offset=offset,
                scaling=scaling,
                **kw,
            )
            if censoring is not None:
                kwargs["censoring"] = censoring
            return orig_opt(*args, **kwargs)
        finally:
            _FIT.reset(tok)

    opt._optimize = wrapped_optimize
    model._optimize = wrapped_optimize

    orig = opt.verify

    def wrapped(theta, value, gradient, cm, anchor, *args, **kwargs):
        rec = orig(theta, value, gradient, cm, anchor, *args, **kwargs)
        if (
            rec.get("constraint_qualification") != "MFCQ"
            or rec["verdict"] != "verified"
        ):
            return rec
        out = {
            "test": os.environ.get("PYTEST_CURRENT_TEST", ""),
            "theta": _h(theta),
            "t_star_lib": min(rec["t_star"].values()),
        }
        fit = _FIT.get()
        if fit is None:
            out["skip"] = "no captured fit"
            _write(out)
            return rec
        try:
            d, why = _design(O, fit)
            if d is None:
                out["skip"] = why
                _write(out)
                return rec
            W = d.W
            F = (
                d.F
                if hasattr(d, "F") and not isinstance(d, O.Design)
                else (lambda t: O.mean_nll(d, t))
            )
            th = np.asarray(theta, float).copy()
            val, grad = float(value), np.asarray(gradient, float) * W

            def f_lib(t):
                return val, grad

            def f_ind(t):
                return float(np.real(F(t))) * W, O.grad_complex_step(F, t) * W

            prob = S.Problem(
                W,
                f_lib,
                f_ind,
                cm.A_ineq,
                cm.b_ineq,
                cm.C_eq,
                cm.d_eq,
                np.asarray(anchor, float),
                nl=cm.nonlinear_ineq,
                definition=d,
            )
            acc = S.accept(prob, th)
            out.update(
                accepted=acc["accepted"],
                strict=acc["strict"]["verdict"],
                strict_reasons=acc["strict"].get("reasons"),
                mfcq=acc["mfcq"]["verdict"],
                mfcq_reasons=acc["mfcq"].get("reasons"),
                grad_err=acc["strict"].get("grad_err_max"),
                t_star_chk=(
                    min(acc["mfcq"]["t_star"].values())
                    if acc["mfcq"].get("t_star")
                    else None
                ),
            )
        except Exception as exc:  # noqa: BLE001
            out["error"] = repr(exc)[:300]
        _write(out)
        return rec

    opt.verify = wrapped
