"""Seeded replay: fits Decision 10 must leave bit for bit (#262).

ADR 0010 Decisions 10 and 11 change only fits with linear exponential
support rows and at least one pin, and profiles on fits with linear support
rows. Every other fit, and the profiles of fits without linear support rows,
must replay bit for bit. This script fits a corpus of such designs on the
tree selected by ``PYTHONPATH`` and writes every fitted value exactly
(θ as hex bytes, floats by ``repr``):

    PYTHONPATH=<base src> python replay.py base.json
    PYTHONPATH=<change src> python replay.py change.json
    python replay.py --compare base.json change.json

Every fit passes ``random_state=0`` (an unverified fit's failure retries
otherwise draw a fresh seed).
"""

from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

SOLVERS = ("auglag", "slsqp", "trust-constr")


def _designs() -> dict[str, Callable[[str], Any]]:
    from mltpy import MLT, OptimizerConfig

    rng = np.random.default_rng(2620)
    y_ln = rng.lognormal(size=120)
    sup_ln = (float(y_ln.min() - 0.05), float(y_ln.max() + 0.05))
    x = rng.normal(size=(100, 1))
    y_lin = 0.7 * x[:, 0] + rng.logistic(size=100)
    sup_lin = (float(y_lin.min() - 0.1), float(y_lin.max() + 0.1))
    y_exp = np.random.default_rng(0).exponential(size=40)
    x_e = rng.normal(size=(80, 1))
    y_e = rng.exponential(scale=np.exp(0.3 * x_e[:, 0]))
    off_e = rng.uniform(0.0, 0.3, size=80)
    xs_e = rng.normal(size=(80, 1))

    def mlt(dist: str, support: tuple[float, float], solver: str, **pins: Any) -> Any:
        return MLT(
            order=4,
            support=support,
            base_distribution=dist,
            optimizer_config=OptimizerConfig(solver=solver, random_state=0, **pins),
        )

    sup_e = (0.0, float(y_e.max() + 0.1))
    return {
        # No linear support rows, with pins.
        "normal_interior_pin": lambda s: mlt(
            "normal", sup_ln, s, fixed_params={2: 0.3}
        ).fit(y_ln),
        "normal_lower_upper": lambda s: mlt(
            "normal", sup_ln, s, lower=-3.0, upper=3.0
        ).fit(y_ln),
        "normal_squeezed": lambda s: mlt(
            "normal", sup_ln, s, fixed_params={1: 0.5, 3: 0.5}
        ).fit(y_ln),
        "logistic_shift_pin": lambda s: mlt(
            "logistic", sup_lin, s, fixed_params={0: -2.0}
        ).fit(y_lin, x),
        "exp_scaled_nonlinear_pin": lambda s: MLT(
            order=4,
            support=sup_e,
            base_distribution="exponential",
            scaling=xs_e,
            optimizer_config=OptimizerConfig(
                solver=s, random_state=0, fixed_params={2: 1.5}
            ),
        ).fit(y_e, x_e),
        # Linear support rows, no pins.
        "exp_unconditional": lambda s: MLT(
            order=3,
            support=(0.0, float(y_exp.max() + 0.1)),
            base_distribution="exponential",
            optimizer_config=OptimizerConfig(solver=s, random_state=0),
        ).fit(y_exp),
        "exp_shift_offset": lambda s: MLT(
            order=4,
            support=sup_e,
            base_distribution="exponential",
            optimizer_config=OptimizerConfig(solver=s, random_state=0),
        ).fit(y_e, x_e, offset=off_e),
        "exp_scaled_collapse": lambda s: MLT(
            order=4,
            support=sup_e,
            base_distribution="exponential",
            scaling=xs_e,
            optimizer_config=OptimizerConfig(solver=s, random_state=0),
        ).fit(y_e),
    }


# Profiles whose bounds Decision 11 leaves alone (no linear support rows).
PROFILED = ("normal_interior_pin", "normal_squeezed", "logistic_shift_pin")


def _record(model: Any, profile: bool) -> dict[str, Any]:
    res = model.result_
    out: dict[str, Any] = {
        "theta": np.ascontiguousarray(model.theta_).tobytes().hex(),
        "loglik": repr(float(res.log_likelihood)),
        "verdict": (res.verification or {}).get("verdict"),
        "n_iter": int(res.n_iter),
        "message": res.solver_message,
        "fixed_idx": [int(i) for i in model._fixed_idx_],
        "n_free": int(model.n_free_params_),
    }
    if profile:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                ci = model.confint(type="profile")
            except (RuntimeError, ValueError) as exc:
                # Recorded, not raised: both trees must fail the same way.
                out["profile"] = f"{type(exc).__name__}: {exc}"
            else:
                out["profile"] = np.ascontiguousarray(ci).tobytes().hex()
    return out


def run(path: str) -> None:
    import mltpy

    records: dict[str, Any] = {"mltpy": mltpy.__file__}
    for name, fit in _designs().items():
        for solver in SOLVERS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = fit(solver)
            records[f"{name}/{solver}"] = _record(model, name in PROFILED)
            print(name, solver, records[f"{name}/{solver}"]["verdict"], flush=True)
    with open(path, "w") as fh:
        json.dump(records, fh, indent=1)


def compare(base_path: str, change_path: str) -> int:
    with open(base_path) as fh:
        base = json.load(fh)
    with open(change_path) as fh:
        change = json.load(fh)
    print("base:  ", base.pop("mltpy"))
    print("change:", change.pop("mltpy"))
    differ = [k for k in sorted(base) if base[k] != change.get(k)]
    print(f"{len(base)} fits; {len(differ)} differ")
    for k in differ:
        fields = [f for f in base[k] if base[k][f] != change[k].get(f)]
        print(f"- {k}: {fields}")
    return 1 if differ else 0


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    run(sys.argv[1])
