"""#247 witnesses and cost record: the library gate under MFCQ (ADR 0015).

Refits every witness set the ticket names through the public API, records the
library's verdict, constraint qualification, t*, warnings and timings, and
judges each returned point with the test checker's ``accept`` against the
independent oracle (rows from the gate's own ``ConstraintMatrices``, gradient
by complex step on ``tests/_likelihood_oracle.py``).

Sets:

- ``interval``: the four nonzero-offset exponential interval designs
  (``research/exp-offset-remeasure/``), auglag and SLSQP, package defaults
  with ``random_state=0``.
- ``breadth``: the 62 all-active scaled exponential fits of
  ``research/degenerate-support-mle/structure/breadth.json`` (its
  ``inconclusive`` fits), refitted with ``breadth.py``'s call.
- ``constant``: the unscaled constant-offset (0.2) design of #227 / #240,
  order 6, two normal covariates, at n = 10³ and 10⁴ (auglag).
- ``cost``: gate and fit time for the unscaled design at n = 10⁴ and 10⁵ and
  the scaled one at n = 10⁴ (auglag). The checker is not run on this set.

The same script runs against the baseline source (``PYTHONPATH`` set to a
copy of ``src`` at the base commit), where no ``constraint_qualification``
exists, to give the before side of the comparison.

    PYTHONPATH=src .venv/bin/python research/mfcq-library-gate/replay.py \
        --label after [--sets interval,breadth,constant,cost]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "research/degenerate-support-mle/structure"))

import _likelihood_oracle as O  # noqa: E402
import _solver_checker as S  # noqa: E402

import mltpy  # noqa: E402
import mltpy.optimizer as opt  # noqa: E402
from mltpy import (  # noqa: E402
    MLT,
    CensoringType,
    ConditionalTransformationModel,
    ConvergenceWarning,
    OptimizerConfig,
)
from mltpy.basis import BernsteinBasis  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402
from mltpy.variables import CensoredData  # noqa: E402

type Record = dict[str, Any]


def _module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


class GateSpy:
    """Times every library gate call and keeps the last one's inputs."""

    def __init__(self, fit_kwargs: Record) -> None:
        self.real = opt.verify
        self.fit_kwargs = fit_kwargs
        self.calls = 0
        self.seconds = 0.0
        self.last: tuple[Any, ...] | None = None

    def __call__(
        self, theta: Any, value: Any, gradient: Any, cm: Any, anchor: Any, **kwargs: Any
    ) -> Any:
        t0 = time.perf_counter()
        out = self.real(theta, value, gradient, cm, anchor, **kwargs)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        self.last = (np.array(theta), cm, np.array(anchor))
        return out

    @contextlib.contextmanager
    def installed(self) -> Iterator[GateSpy]:
        opt.verify = self  # type: ignore[assignment]
        try:
            yield self
        finally:
            opt.verify = self.real  # type: ignore[assignment]


def oracle_design(
    basis: BernsteinBasis, y: Any, X: Any, offset: Any, scaling: Any
) -> O.Design:
    if isinstance(y, CensoredData):
        exact, lower, upper = y.exact, y.lower, y.upper
        tl, tu = y.trunc_lower, y.trunc_upper
    else:
        exact = lower = upper = np.asarray(y, float)
        tl = tu = None
    Xd = None if X is None else np.asarray(X, float).reshape(len(exact), -1)
    Xs = None if scaling is None else np.asarray(scaling, float).reshape(len(exact), -1)
    return O.Design(
        "exponential",
        basis.order,
        tuple(basis.support),
        np.asarray(exact, float),
        np.asarray(lower, float),
        np.asarray(upper, float),
        X=Xd if Xd is not None and Xd.shape[1] else None,
        Xs=Xs,
        offset=offset,
        tl=tl,
        tu=tu,
    )


def checker(spy: GateSpy, design: O.Design, theta: np.ndarray, result: Any) -> Record:
    """``S.accept`` at the returned point, rows from the gate's own matrices."""
    assert spy.last is not None
    seen, cm, anchor = spy.last
    if not np.array_equal(seen, theta):
        return {"error": "last gate call was not at the returned point"}
    W = design.W
    value = -result.log_likelihood

    def F(t: Any) -> Any:
        return O.mean_nll(design, t)

    # The gate does not store its gradient; recompute the library's.
    _, grad = negative_log_likelihood(theta, gradient=True, **spy.fit_kwargs)
    prob = S.Problem(
        W,
        lambda t: (value, np.asarray(grad, float)),
        lambda t: (float(np.real(F(t))) * W, O.grad_complex_step(F, t) * W),
        cm.A_ineq,
        cm.b_ineq,
        cm.C_eq,
        cm.d_eq,
        anchor,
        nl=cm.nonlinear_ineq,
        definition=design,
    )
    out = S.accept(prob, theta)
    mfcq = out["mfcq"]
    return {
        "accepted": bool(out["accepted"]),
        "strict": out["strict"]["verdict"],
        "mfcq": mfcq["verdict"],
        "mfcq_reasons": mfcq["reasons"],
        "t_star_checker": None
        if not mfcq.get("t_star")
        else float(min(mfcq["t_star"].values())),
        "grad_err_max": out["strict"].get("grad_err_max"),
    }


def run_fit(
    label: str,
    name: str,
    make: Any,
    fit: Any,
    design: O.Design | None,
    fit_kwargs: Record,
) -> Record:
    spy = GateSpy(fit_kwargs)
    model = make()
    with spy.installed(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        fit(model)
        fit_s = time.perf_counter() - t0
    r = model.result_
    v = r.verification
    rec: Record = {
        "set": label,
        "name": name,
        "solver": (model.optimizer_config or OptimizerConfig()).solver,
        "converged": bool(r.converged),
        "verdict": v["verdict"],
        "constraint_qualification": v.get("constraint_qualification"),
        "reason": v["reason"],
        "t_star_min": None if not v.get("t_star") else float(min(v["t_star"].values())),
        "n_restarts": int(r.n_restarts),
        "convergence_warnings": sum(
            issubclass(w.category, ConvergenceWarning) for w in caught
        ),
        "fit_s": fit_s,
        "gate_s": spy.seconds,
        "gate_calls": spy.calls,
        "log_likelihood": float(r.log_likelihood),
        "theta_sha1": hashlib.sha1(np.ascontiguousarray(r.theta).tobytes()).hexdigest(),
    }
    if design is not None:
        try:
            rec["checker"] = checker(spy, design, r.theta, r)
        except Exception as exc:  # recorded, not hidden
            rec["checker"] = {"error": repr(exc)[:300]}
    return rec


def interval_set() -> list[Record]:
    harness = _module(ROOT / "research/exp-offset-remeasure/run.py", "exp_offset")
    out = []
    for case in harness.designs():
        for solver in ("auglag", "slsqp"):
            kw = harness.fit_kwargs(case)

            def make(case: Record = case, solver: str = solver, kw: Record = kw) -> Any:
                return ConditionalTransformationModel(
                    case["basis"],
                    censoring=CensoringType.INTERVAL,
                    optimizer_config=OptimizerConfig(solver=solver, random_state=0),
                    base_distribution="exponential",
                    scaling=kw["scaling"],
                )

            def fit(m: Any, case: Record = case) -> None:
                m.fit(case["y"], X=case["X"], offset=case["offset"])

            design = oracle_design(
                case["basis"], case["y"], case["X"], case["offset"], case["scaling"]
            )
            out.append(
                run_fit(
                    "interval",
                    case["name"],
                    make,
                    fit,
                    design,
                    dict(
                        basis=case["basis"],
                        y=case["y"],
                        X=case["X"],
                        censoring=CensoringType.INTERVAL,
                        base_distribution="exponential",
                        offset=case["offset"],
                        scaling=case["scaling"],
                    ),
                )
            )
    return out


def breadth_set() -> list[Record]:
    breadth = _module(
        ROOT / "research/degenerate-support-mle/structure/breadth.py", "breadth"
    )
    saved = json.loads(
        (ROOT / "research/degenerate-support-mle/structure/breadth.json").read_text()
    )["fits"]
    wanted = {(f["family"], f["name"]) for f in saved if f["verdict"] == "inconclusive"}
    assert len(wanted) == 62, len(wanted)
    designs = (
        breadth.probe_designs()
        + breadth.shift_fixture_designs()
        + breadth.no_shift_designs()
        + breadth.misc_test_designs()
        + breadth.variation_designs()
        + breadth.conv_reporting_designs()
    )
    out = []
    for d in designs:
        if (d["family"], d["name"]) not in wanted:
            continue

        def make(d: Record = d) -> Any:
            return ConditionalTransformationModel(
                d["basis"],
                censoring=d["censoring"],
                optimizer_config=OptimizerConfig(random_state=0),
                base_distribution="exponential",
                scaling=d["scaling"],
            )

        def fit(m: Any, d: Record = d) -> None:
            m.fit(d["y"], X=d["X"], offset=d["offset"])

        out.append(
            run_fit(
                "breadth",
                f"{d['family']}:{d['name']}",
                make,
                fit,
                oracle_design(d["basis"], d["y"], d["X"], d["offset"], d["scaling"]),
                dict(
                    basis=d["basis"],
                    y=d["y"],
                    X=d["X"],
                    censoring=d["censoring"],
                    base_distribution="exponential",
                    offset=d["offset"],
                    scaling=d["scaling"],
                ),
            )
        )
    assert len(out) == 62, len(out)
    return out


def constant_design(n: int, scaled: bool) -> tuple[Any, ...]:
    """#227 / #240's vertex design: every support row active at the MLE."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 2))
    Xs = rng.normal(size=(n, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    return y, X, (Xs if scaled else None), np.full(n, 0.2)


def constant_fit(label: str, n: int, scaled: bool, check: bool) -> Record:
    y, X, Xs, offset = constant_design(n, scaled)
    support = (0.0, float(y.max()) * 1.01)

    def make() -> Any:
        return MLT(
            order=6,
            support=support,
            base_distribution="exponential",
            scaling=Xs,
            optimizer_config=OptimizerConfig(solver="auglag", random_state=0),
        )

    def fit(m: Any) -> None:
        m.fit(y, X, offset=offset)

    basis = BernsteinBasis(6, support)
    return run_fit(
        label,
        f"{'scaled' if scaled else 'unscaled'}_constant_0.2_n{n}",
        make,
        fit,
        oracle_design(basis, y, X, offset, Xs) if check else None,
        dict(
            basis=basis,
            y=y,
            X=X,
            base_distribution="exponential",
            offset=offset,
            scaling=Xs,
        ),
    )


def provenance() -> Record:
    src = Path(mltpy.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(src.rglob("*.py")):
        digest.update(path.read_bytes())
    return {
        "worktree_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "mltpy_source": str(src),
        "mltpy_source_sha256": digest.hexdigest(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--sets", default="interval,breadth,constant,cost")
    args = ap.parse_args()
    sets = args.sets.split(",")
    records: list[Record] = []
    if "interval" in sets:
        records += interval_set()
    if "breadth" in sets:
        records += breadth_set()
    if "constant" in sets:
        records += [constant_fit("constant", n, False, True) for n in (1000, 10000)]
    if "cost" in sets:
        records += [
            constant_fit("cost", 10000, False, False),
            constant_fit("cost", 100000, False, False),
            constant_fit("cost", 10000, True, False),
        ]
    for r in records:
        chk = r.get("checker", {})
        t_star = r["t_star_min"]
        t_star = t_star if t_star is None else round(t_star, 3)
        print(
            f"{r['set']:8s} {r['name'][:48]:48s} {r['solver']:6s} "
            f"conv={r['converged']!s:5s} cq={r['constraint_qualification']!s:5s} "
            f"t*={t_star!s:6s} "
            f"cw={r['convergence_warnings']} restarts={r['n_restarts']} "
            f"fit={r['fit_s']:.2f}s gate={r['gate_s']:.3f}s/{r['gate_calls']} "
            f"chk={chk.get('mfcq', chk.get('error', '-'))}",
            flush=True,
        )
    doc = {"provenance": provenance(), "records": records}
    (HERE / f"results_{args.label}.json").write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
