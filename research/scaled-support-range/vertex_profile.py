"""A1 of #272: every profile interval at the #240 scaled vertex.

Fits the scaled vertex (n = 1000, order 6, offset 0.2, two shift and one
scale covariate; ``random_state=0``) on auglag, SLSQP and trust-constr,
profiles every coefficient and records each interval, every warning and the
number of pinned refits. Then checks A1:

- θ0's interval is finite on both sides with lower end exactly −0.2;
- θ0's upper end agrees across solvers to 1e-6, and the oracle's likelihood
  ratio at a verified refit pinned there is χ²₁ (to brentq's xtol: the LR
  moves by about 2W·1e-6 = 2e-3);
- no inner-fit warning (every endpoint comes from a verified refit);
- θ1–θ6, β and γ equal #266's intervals
  (``research/profile-refused-seed/implementation_after.json``) to 1e-6,
  listing any lower side that moved.

    PYTHONPATH=src python research/scaled-support-range/vertex_profile.py out.json
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import warnings

import numpy as np
from scipy.stats import chi2

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import _likelihood_oracle as O  # noqa: E402

from mltpy import MLT  # noqa: E402
from mltpy.optimizer import OptimizerConfig, optimize  # noqa: E402

N = 1000
SOLVERS = ("auglag", "slsqp", "trust-constr")


def _data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(N, 2))
    Xs = rng.normal(size=(N, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    return y, X, Xs


def _fit(solver: str) -> MLT:
    y, X, Xs = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MLT(
            order=6,
            support=(0.0, float(y.max()) * 1.01),
            base_distribution="exponential",
            scaling=Xs,
            optimizer_config=OptimizerConfig(solver=solver, random_state=0),
        ).fit(y, X, offset=np.full(N, 0.2))


def _oracle_lr(model: MLT, solver: str, v: float) -> tuple[str, float]:
    y, X, Xs = _data()
    offset = np.full(N, 0.2)
    refit = optimize(
        model.basis,
        y,
        X=X,
        scaling=Xs,
        config=OptimizerConfig(solver=solver, random_state=0, fixed_params={0: v}),
        base_distribution="exponential",
        offset=offset,
    )
    design = O.Design(
        "exponential",
        6,
        (0.0, float(y.max()) * 1.01),
        y,
        y,
        y,
        X=X,
        Xs=Xs,
        offset=offset,
    )
    lr = (
        2.0
        * design.W
        * float(O.mean_nll(design, refit.theta) - O.mean_nll(design, model.theta_))
    )
    return str(refit.verification["verdict"]), lr


def run(path: str) -> None:
    import mltpy

    recs: dict[str, object] = {"mltpy": mltpy.__file__}
    for solver in SOLVERS:
        m = _fit(solver)
        calls = [0]
        inner = m._profile_loglik_at

        def counted(j: int, v: float, _inner=inner) -> float:  # type: ignore[no-untyped-def]
            calls[0] += 1
            return _inner(j, v)

        m._profile_loglik_at = counted  # type: ignore[method-assign]
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ci = m.confint(type="profile")
        seconds = time.perf_counter() - t0
        verdict, lr = _oracle_lr(m, solver, float(ci[0, 1]))
        recs[solver] = dict(
            verdict=m.result_.verification["verdict"],
            theta=m.theta_.tolist(),
            fixed=m._fixed_idx_.tolist(),
            bounds0=list(m._profile_bounds(0)),
            ci=ci.tolist(),
            warnings=[str(w.message)[:200] for w in caught],
            refits=calls[0],
            seconds=round(seconds, 1),
            upper_refit_verdict=verdict,
            upper_lr=lr,
        )
        print(solver, recs[solver]["verdict"], ci[0].tolist(), lr, flush=True)
    with open(path, "w") as fh:
        json.dump(recs, fh, indent=1)


def check(path: str) -> int:
    with open(path) as fh:
        recs = json.load(fh)
    with open(ROOT / "research/profile-refused-seed/implementation_after.json") as fh:
        before = {r["solver"]: r for r in json.load(fh) if r["scaled"]}
    crit = float(chi2.ppf(0.95, df=1))
    failures = []
    his = []
    for solver in SOLVERS:
        r = recs[solver]
        ci = np.array(r["ci"])
        his.append(ci[0, 1])
        print(
            f"{solver}: θ0 [{ci[0, 0]!r}, {ci[0, 1]!r}], range end {r['bounds0']}, "
            f"upper refit {r['upper_refit_verdict']}, LR {r['upper_lr']:.6f} "
            f"(χ²₁ {crit:.6f}), {r['refits']} refits, {r['seconds']} s, "
            f"{len(r['warnings'])} warnings"
        )
        if not (ci[0, 0] == -0.2 and np.isfinite(ci[0, 1])):
            failures.append(f"{solver}: θ0 interval {ci[0].tolist()}")
        if r["upper_refit_verdict"] != "verified" or abs(r["upper_lr"] - crit) > 4e-3:
            failures.append(f"{solver}: LR at the upper end {r['upper_lr']}")
        if r["warnings"]:
            failures.append(f"{solver}: warnings {r['warnings']}")
        old = np.array(before[solver]["ci"], dtype=float)
        diff = np.abs(ci[1:] - old[1:])
        print(f"  max |Δ| against #266 on θ1–θ6, β, γ: {diff.max():.2e}")
        for j, side in zip(*np.nonzero(diff > 1e-6), strict=True):
            failures.append(
                f"{solver}: coefficient {j + 1} {('lower', 'upper')[side]} side "
                f"moved {old[j + 1, side]!r} -> {ci[j + 1, side]!r}"
            )
    spread = max(his) - min(his)
    print(f"θ0 upper ends across solvers: spread {spread:.2e}")
    if spread > 1e-6:
        failures.append(f"θ0 upper ends spread {spread}")
    for f in failures:
        print("FAIL:", f)
    print("A1:", "pass" if not failures else "FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        sys.exit(check(sys.argv[2]))
    run(sys.argv[1])
