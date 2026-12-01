"""Which refinement should support-row trust-constr attempts run?

Evidence for the amendment of ADR 0012, Decision 2, made while implementing
[trust-constr barrier and active-set polish on support-row fits](https://github.com/RMKruse/mltpy/issues/238).
ADR 0012 let the active-set polish *replace* the SLSQP refinement on
trust-constr fits with observation-wise exponential support rows. Its evidence
had at least 10,000 rows, where the refinement never runs (it is skipped above
1000 rows). This probe compares four rules on smaller support-row designs:

- ``replace``: active-set polish only (ADR 0012 as first written);
- ``fallback``: polish first; the SLSQP refinement only when the polish
  proposes no accepted candidate (the committed rule);
- ``then``: SLSQP refinement first, then the polish on its result;
- ``large``: SLSQP refinement up to 1000 rows, the polish only above.

On the committed tree the rules are emulated by wrapping
``optimizer._polish_scipy_attempt`` and ``optimizer._scipy_polish``, which
``_optimize_scipy`` and ``_interaction_scipy`` call in that order. Run with
``PYTHONPATH`` on a checkout of the parent commit ``697f08f``, where the first
function does not exist, the probe measures that tree as ``base``.

Measurements, all with ``solver="trust-constr"`` and ``random_state=0``:

- ``interaction``: 96 exponential interaction designs (n = 200, 500, 1000;
  y-order 3 and 4; offsets zero, ±0.3 and varying; four data seeds), fitted
  with ``max_restarts=0`` and with the default 3, scored by ``accept`` in
  ``tests/_solver_checker.py``;
- ``audit``: the #174 finding-5 interaction case of
  ``test_interaction_barrier_bias_case_is_reported_truthfully``,
  log-likelihood relative to SLSQP's (the test asks for 1e-10);
- ``shift``: the all-active exponential witnesses of the #238 comment (order
  6, two covariates; unscaled and scaled, offset 0.2 or 0; n = 50, 200, 1000),
  ``max_restarts=0``, log-likelihood minus auglag's per observation;
- ``comment_seeds``: the same witnesses at n = 1000 with default retries for
  random_state 0–7: how often trust-constr raises.

Run from the repository root (about ten minutes per rule):

    env PYTHONPATH=src PYTHONWARNINGS=ignore \\
      .venv/bin/python research/trust-constr-barrier-polish/probe.py \\
      replace fallback then large
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import _likelihood_oracle as O  # noqa: E402
import _solver_checker as S  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy import MLT, OptimizerConfig  # noqa: E402
from mltpy.basis import BernsteinBasis, InteractionBasis  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402

warnings.simplefilter("ignore")
MODE = {"name": "fallback"}
COMMITTED = hasattr(opt, "_polish_scipy_attempt")
if COMMITTED:
    REAL_POLISH = opt._polish_scipy_attempt
    REAL_SLSQP = opt._scipy_polish
    PENDING: list[tuple[Any, dict[str, Any]]] = []

    def polish(result: Any, problem: Any, **kw: Any) -> Any:
        mode = MODE["name"]
        if mode == "then":
            PENDING.append((problem, kw))  # the polish runs after SLSQP
            return result
        if mode == "large":
            rows = problem.A.shape[0]
            if problem.nonlinear is not None:
                rows += problem.nonlinear(kw.get("to_full", lambda t: t)(result.x))[
                    0
                ].size
            if rows <= 1000:
                return result  # declines, so the SLSQP refinement runs
        out = REAL_POLISH(result, problem, **kw)
        if mode == "replace" and out is result:
            PENDING.append((None, {}))  # suppress the SLSQP fallback
        return out

    def slsqp(result: Any, *args: Any) -> Any:
        if PENDING:
            problem, kw = PENDING.pop()
            if problem is None:  # replace: no fallback
                return result
            return REAL_POLISH(REAL_SLSQP(result, *args), problem, **kw)
        return REAL_SLSQP(result, *args)

    opt._polish_scipy_attempt = polish
    opt._scipy_polish = slsqp


def interaction_design(
    seed: int, n: int, order: int, off: str
) -> tuple[InteractionBasis, Any, Any, Any, S.Problem]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=n)
    y = 0.05 + 0.9 / (1 + np.exp(-((x - 0.5) + rng.logistic(size=n)) / 2))
    offset = {
        "zero": np.zeros(n),
        "pos": np.full(n, 0.3),
        "neg": np.full(n, -0.3),
        "vary": 0.4 * (x - 0.5),
    }[off]
    X = x[:, None]
    basis = InteractionBasis(
        BernsteinBasis(order, (0.0, 1.0)), BernsteinBasis(1, (0.0, 1.0))
    )
    p = order + 1
    a, ad = O.bernstein(y, order, (0.0, 1.0))
    bx, _ = O.bernstein(x, 1, (0.0, 1.0))
    oracle = O.InteractionDesign("exponential", a, ad, bx, offset=offset)
    A = np.vstack(
        [
            np.kron(np.diff(np.eye(p), axis=0), np.eye(2)),
            np.c_[bx, np.zeros((n, 2 * p - 2))],
        ]
    )

    def library(t: Any) -> Any:
        return negative_log_likelihood(
            t,
            basis,
            y,
            X=X,
            offset=offset,
            base_distribution="exponential",
            gradient=True,
        )

    def independent(t: Any) -> Any:
        return float(np.real(oracle.F(t))) * n, O.grad_complex_step(oracle.F, t) * n

    anchor = np.repeat(np.linspace(0.0, 1.0, p), 2) + max(0.0, float(-offset.min()))
    prob = S.Problem(
        n,
        library,
        independent,
        A,
        np.r_[np.zeros(len(A) - n), -offset],
        np.zeros((0, 2 * p)),
        np.zeros(0),
        anchor,
        definition=oracle,
    )
    return basis, y, X, offset, prob


def interaction(max_restarts: int) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    missed = []
    started = time.monotonic()
    for n in (200, 500, 1000):
        for order in (3, 4):
            for off in ("zero", "pos", "neg", "vary"):
                for seed in range(4):
                    basis, y, X, offset, prob = interaction_design(seed, n, order, off)
                    try:
                        r = opt.optimize(
                            basis,
                            y,
                            X=X,
                            offset=offset,
                            base_distribution="exponential",
                            config=opt.OptimizerConfig(
                                solver="trust-constr",
                                random_state=0,
                                max_restarts=max_restarts,
                            ),
                        )
                        ok = bool(S.accept(prob, r.theta)["accepted"])
                        outcome = "accepted" if ok else "not accepted"
                    except RuntimeError:
                        outcome = "raises"
                    counts[f"n={n} {outcome}"] += 1
                    if outcome != "accepted":
                        missed.append([n, order, off, seed, outcome])
    return {
        "counts": dict(sorted(counts.items())),
        "missed": missed,
        "wall_s": time.monotonic() - started,
    }


def audit() -> float:
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 0.4, 200)
    y = rng.uniform(0.05, 0.95, 200)
    basis = InteractionBasis(
        BernsteinBasis(3, (0.0, 1.0)), BernsteinBasis(2, (0.0, 1.0))
    )
    ll = {
        solver: opt.optimize(
            basis,
            y,
            x[:, None],
            config=opt.OptimizerConfig(solver=solver, random_state=0),
            offset=-(x**3),
            base_distribution="exponential",
        ).log_likelihood
        for solver in ("trust-constr", "slsqp")
    }
    return float((ll["trust-constr"] - ll["slsqp"]) / abs(ll["slsqp"]))


def comment_design(variant: str, n: int) -> tuple[Any, Any, Any, Any]:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 2))
    Xs = rng.normal(size=(n, 1)) if variant.startswith("scaled") else None
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    offset = np.full(n, 0.0 if variant.endswith("_0") else 0.2)
    return y, X, Xs, offset


def fit_comment(
    variant: str, n: int, solver: str, random_state: int, max_restarts: int
) -> float:
    y, X, Xs, offset = comment_design(variant, n)
    try:
        model = MLT(
            order=6,
            support=(0.0, float(y.max()) * 1.01),
            base_distribution="exponential",
            scaling=Xs,
            optimizer_config=OptimizerConfig(
                solver=solver, random_state=random_state, max_restarts=max_restarts
            ),
        ).fit(y, X, offset=offset)
    except RuntimeError:
        return float("nan")
    assert model.result_ is not None
    return float(model.result_.log_likelihood)


VARIANTS = ("unscaled_0.2", "scaled_0.2", "scaled_0")


def shift() -> dict[str, float]:
    return {
        f"{v} n={n}": (
            fit_comment(v, n, "trust-constr", 0, 0) - fit_comment(v, n, "auglag", 0, 0)
        )
        / n
        for v in VARIANTS
        for n in (50, 200, 1000)
    }


def comment_seeds() -> dict[str, int]:
    return {
        v: sum(
            int(np.isnan(fit_comment(v, 1000, "trust-constr", seed, 3)))
            for seed in range(8)
        )
        for v in VARIANTS
    }


def main() -> None:
    modes = sys.argv[1:] if COMMITTED else ["base"]
    out = Path(__file__).with_name("results.json")
    evidence = json.loads(out.read_text()) if out.exists() else {"modes": {}}
    for mode in modes:
        MODE["name"] = mode
        source = Path(opt.__file__)
        evidence["modes"][mode] = {
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=source.parent, text=True
            ).strip(),
            "optimizer_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "environment": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "platform": platform.platform(),
            },
            "interaction_no_retries": interaction(0),
            "interaction_default_retries": interaction(3),
            "audit_ll_rel_to_slsqp": audit(),
            "shift_ll_minus_auglag_per_obs": shift(),
            "comment_seeds_raising_of_8": comment_seeds(),
        }
        out.write_text(json.dumps(evidence, indent=1) + "\n")
        print(mode, "done", flush=True)


if __name__ == "__main__":
    main()
