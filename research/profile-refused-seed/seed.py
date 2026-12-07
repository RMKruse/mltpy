"""Profile intervals at the exponential vertex witnesses under three seeds (#260).

Usage: python seed.py <outdir>

For the #240 exponential vertex witnesses (n = 1000, order 6, offset 0.2,
unscaled and scaled) on auglag, SLSQP and trust-constr, run
``confint(type="profile")`` for every coefficient with the bracket seed

- ``today``: ``_standard_errors("active")`` (refused on the scaled vertex,
  R's ridge on the unscaled one);
- ``small``: where ``vcov()`` is refused or ridge-regularised,
  1e-4·max(1, |θ̂_j|), the ADR 0010 Decision 11 zero-SE seed;
- ``diag``: there, 1/sqrt(H_jj) where H_jj > 0, else the small seed.

Fits whose ``vcov()`` is neither refused nor ridged keep the SE in both
prototypes.  Records the intervals, the number of pinned refits, the wall
time and every warning, to ``seed.json`` and ``seed.out``.
"""

import json
import sys
import time
import warnings
from typing import Any

import numpy as np

from mltpy import MLT
from mltpy.optimizer import OptimizerConfig

OUT = sys.argv[1]
N = 1000


def fit(scaled: bool, solver: str) -> MLT:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(N, 2))
    Xs = rng.normal(size=(N, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MLT(
            order=6,
            support=(0.0, float(y.max()) * 1.01),
            base_distribution="exponential",
            scaling=Xs if scaled else None,
            optimizer_config=OptimizerConfig(solver=solver),
        ).fit(y, X, offset=np.full(N, 0.2))


def install_seed(m: MLT, kind: str) -> None:
    if kind == "today":
        return
    orig = m._standard_errors

    def seed(reg: str | None) -> Any:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                se = orig(reg)
                if not any("not invertible" in str(x.message) for x in w):
                    return se
            except RuntimeError:
                pass
        small = 1e-4 * np.maximum(1.0, np.abs(m.theta_))
        if kind == "small":
            return small
        d = np.diag(m.hessian_)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = 1.0 / np.sqrt(d)
        return np.where(np.isfinite(s) & (d > 0), s, small)

    m._standard_errors = seed  # type: ignore[method-assign]


records = []
for scaled in [False, True]:
    for solver in ["auglag", "slsqp", "trust-constr"]:
        for kind in ["today", "small", "diag"]:
            m = fit(scaled, solver)
            install_seed(m, kind)
            calls = [0]
            inner = m._profile_loglik_at

            def counted(j: int, v: float) -> float:
                calls[0] += 1
                return inner(j, v)

            m._profile_loglik_at = counted  # type: ignore[method-assign]
            t0 = time.perf_counter()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    ci: Any = m.confint(type="profile").tolist()
                    err = None
                except RuntimeError as e:
                    ci, err = None, str(e)[:300]
            rec = dict(
                scaled=scaled,
                solver=solver,
                seed=kind,
                verdict=(m.result_.verification or {}).get("verdict"),
                theta=m.theta_.tolist(),
                hdiag=np.diag(m.hessian_).tolist(),
                ci=ci,
                error=err,
                refits=calls[0],
                seconds=time.perf_counter() - t0,
                warnings=[str(x.message)[:200] for x in w],
            )
            records.append(rec)

with open(f"{OUT}/seed.json", "w") as fh:
    json.dump(records, fh, indent=1)
with open(f"{OUT}/seed.out", "w") as fh:
    for r in records:
        fh.write(
            f"{'scaled' if r['scaled'] else 'unscaled'} {r['solver']} "
            f"seed={r['seed']} verdict={r['verdict']} refits={r['refits']} "
            f"{r['seconds']:.1f}s\n"
        )
        if r["error"]:
            fh.write(f"   raises: {r['error']}\n")
        else:
            for j, (a, b) in enumerate(r["ci"]):
                fh.write(f"   theta[{j}]={r['theta'][j]: .5f}  [{a: .6f}, {b: .6f}]\n")
        for s in r["warnings"]:
            fh.write(f"   W: {s}\n")
