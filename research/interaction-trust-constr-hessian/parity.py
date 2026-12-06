"""#255: R parity of interaction trust-constr, BFGS route versus Hessian route.

Fits every interaction R fixture (``interaction_bs_bs_*``,
``interaction_hessian_*``, ``stram_bs_bs_*``) with trust-constr on both routes
of ``measure.py`` (same in-process patch) and with auglag, and compares with R
at the tolerances the fixture's own tests use.

    VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python parity.py --out results/parity.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("measure255", HERE / "measure.py")
assert spec is not None and spec.loader is not None
M = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = M
spec.loader.exec_module(M)

from mltpy import (  # noqa: E402
    BernsteinBasis,
    ConditionalTransformationModel,
    InteractionBasis,
    OptimizerConfig,
)
from mltpy.tram import Colr, Coxph  # noqa: E402

REF = M.ROOT / "reference"


def ld(name: str) -> Any:
    return np.loadtxt(REF / f"{name}.txt")


def col_to_row(theta_r: Any, p: int, q: int) -> Any:
    """R's y-fastest vec(Θ) (then γ) to mltpy's row-major [vec_C(Θ) | γ]."""
    return np.concatenate([theta_r[: p * q].reshape(q, p).T.ravel(), theta_r[p * q :]])


def fixtures() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for label in ("normal", "logistic"):
        sup = tuple(ld("interaction_bs_bs_y_support"))
        out.append(
            {
                "name": f"interaction_bs_bs_{label}",
                "make": lambda solver, sup=sup, label=label: ConditionalTransformationModel(
                    basis=InteractionBasis(
                        y_basis=BernsteinBasis(order=2, support=sup),
                        x_basis=BernsteinBasis(order=2, support=(0.0, 1.0)),
                    ),
                    base_distribution=label,
                    optimizer_config=OptimizerConfig(solver=solver, random_state=0),
                ),
                "y": ld("interaction_bs_bs_y_train"),
                "X": ld("interaction_bs_bs_x_train").reshape(-1, 1),
                "w": None,
                "theta_R": col_to_row(ld(f"interaction_bs_bs_{label}_theta"), 3, 3),
                "ll_R": float(ld(f"interaction_bs_bs_{label}_loglik")),
                "theta_tol": {"rtol": 1e-4, "atol": 1e-4},
            }
        )
    sup = tuple(ld("interaction_hessian_support"))
    for label in ("normal", "logistic", "min_extreme_value", "normal_weighted"):
        dist = label.removesuffix("_weighted")
        out.append(
            {
                "name": f"interaction_hessian_{label}",
                "make": lambda solver, dist=dist: ConditionalTransformationModel(
                    basis=InteractionBasis(
                        y_basis=BernsteinBasis(order=3, support=sup),
                        x_basis=BernsteinBasis(order=2, support=(0.0, 1.0)),
                    ),
                    base_distribution=dist,
                    optimizer_config=OptimizerConfig(solver=solver, random_state=0),
                ),
                "y": ld("interaction_hessian_y"),
                "X": ld("interaction_hessian_x").reshape(-1, 1),
                "w": ld("interaction_hessian_weights") if label.endswith("_weighted") else None,
                # Already in mltpy's layout (the tests pass it to hessian() as is).
                "theta_R": ld(f"interaction_hessian_{label}_theta"),
                "ll_R": float(ld(f"interaction_hessian_{label}_loglik")),
                # R stops early here; the tests compare vcov at mltpy's own θ.
                "theta_tol": None,
            }
        )
    p = "stram_bs_bs_normal_"
    out.append(
        {
            "name": "stram_bs_bs_normal",
            "make": lambda solver, p=p: ConditionalTransformationModel(
                basis=InteractionBasis(
                    y_basis=BernsteinBasis(order=2, support=tuple(ld(p + "y_support"))),
                    x_basis=BernsteinBasis(order=2, support=(0.0, 1.0)),
                ),
                scaling=ld(p + "x_s_train").reshape(-1, 1),
                base_distribution="normal",
                optimizer_config=OptimizerConfig(solver=solver, random_state=0),
            ),
            "y": ld(p + "y_train"),
            "X": ld(p + "x_train").reshape(-1, 1),
            "w": None,
            "theta_R": col_to_row(ld(p + "theta"), 3, 3),
            "ll_R": float(ld(p + "loglik")),
            "theta_tol": {"rtol": 1e-6, "atol": 1e-10},
        }
    )
    for tag, cls in (("mev", Coxph), ("logistic", Colr)):
        p = f"stram_bs_bs_{tag}_"
        a, b = ld(p + "y_support")
        out.append(
            {
                "name": f"stram_bs_bs_{tag}",
                "make": lambda solver, cls=cls, p=p, a=a, b=b: cls(
                    support=(float(a), float(b)),
                    order=2,
                    interacting=BernsteinBasis(order=1, support=(0.0, 1.0)),
                    scaling=ld(p + "x_s_train").reshape(-1, 1),
                    optimizer_config=OptimizerConfig(solver=solver, random_state=0),
                ),
                "y": ld(p + "y_train"),
                "X": ld(p + "x_train"),
                "w": None,
                "theta_R": col_to_row(ld(p + "theta"), 3, 2),
                "ll_R": float(ld(p + "loglik")),
                "theta_tol": {"rtol": 1e-6, "atol": 1e-10},
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    results: list[dict[str, Any]] = []
    for fx in fixtures():
        for route in ("bfgs", "hess", "auglag"):
            M.ROUTE["name"] = "hess" if route == "hess" else "bfgs"
            M.EVENTS.clear()
            solver = "auglag" if route == "auglag" else "trust-constr"
            model = fx["make"](solver)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(fx["y"], fx["X"], weights=fx["w"])
            r = model.result_
            theta = np.asarray(model.theta_)
            ll = float(r.log_likelihood)
            rec: dict[str, Any] = {
                "fixture": fx["name"],
                "route": route,
                "verdict": (r.verification or {}).get("verdict"),
                "ll": ll,
                "ll_R": fx["ll_R"],
                "ll_minus_R": ll - fx["ll_R"],
                "ll_rel": abs(ll - fx["ll_R"]) / abs(fx["ll_R"]),
                "ll_pass_1e-6": bool(abs(ll - fx["ll_R"]) <= 1e-10 + 1e-6 * abs(fx["ll_R"])),
                "max_abs_dtheta_R": float(np.max(np.abs(theta - fx["theta_R"]))),
                "tc_attempts": [
                    (e.get("hess"), e.get("status"), e.get("nit"))
                    for e in M.EVENTS
                    if e["event"] == "trust-constr"
                ],
                "slsqp_changed": [
                    e.get("dtheta") for e in M.EVENTS if e["event"] == "slsqp_refinement" and e["changed"]
                ],
                "theta": theta.tolist(),
            }
            tol = fx["theta_tol"]
            if tol is not None:
                rec["theta_tol"] = tol
                rec["theta_pass"] = bool(
                    np.all(np.abs(theta - fx["theta_R"]) <= tol["atol"] + tol["rtol"] * np.abs(fx["theta_R"]))
                )
            results.append(rec)
            print(
                f"{fx['name']:36s} {route:6s} {rec['verdict']:12s} dll={rec['ll_minus_R']:+.3e} "
                f"llpass={rec['ll_pass_1e-6']} dθ={rec['max_abs_dtheta_R']:.2e} "
                f"θpass={rec.get('theta_pass')} tc={rec['tc_attempts']} slsqp={rec['slsqp_changed']}",
                flush=True,
            )
    # Route-to-route distance per fixture.
    by = {(r["fixture"], r["route"]): np.array(r["theta"]) for r in results}
    for fx in {r["fixture"] for r in results}:
        d = float(np.max(np.abs(by[(fx, "hess")] - by[(fx, "bfgs")])))
        print(f"{fx:36s} max|θ_hess − θ_bfgs| = {d:.2e}")
    Path(args.out).write_text(json.dumps({"env": M.env_info(), "results": results}, indent=1))


if __name__ == "__main__":
    main()
