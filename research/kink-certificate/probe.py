"""#271: probe two causes of not-certified points (diagnostics, not gates).

    python probe.py

1. Convex points at the best F that fail at every threshold: the smallest
   |h| over exact rows, to see whether a further row sits just outside the
   widest threshold (the point stops short of a vertex).
2. Smooth-gradient disagreements on truncated designs: the oracle's smooth
   gradient by Richardson at the default step 1e-3 and at 1e-4, against the
   library's, to see whether the disagreement is the oracle's step error.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("holdout", HERE / "holdout.py")
assert _spec is not None and _spec.loader is not None
Hd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Hd)
O, S = Hd.O, Hd.S  # noqa: E741

SHORT = [
    ("core_left_n100_o4_s0_w0_t0_seed7", "slsqp"),
    ("core_left_n1000_o4_s0_w0_t0_seed6", "slsqp"),
    ("core_exact_n1000_o4_s0_w0_t0_seed8", "slsqp"),
    ("core_right_n100_o4_s0_w0_t0_seed6", "trust-constr"),
]
GRADIENT = [
    ("trunc_exact_n100_o4_s0_w0_t1_seed14", "auglag"),
    ("trunc_right_n100_o4_s0_w0_t1_seed20", "slsqp"),
    ("trunc_exact_n1000_o4_s0_w0_t1_seed24", "auglag"),
]


def returned(name: str, solver: str) -> tuple[dict, tuple]:
    spec = next(s for s in Hd.grid() if s.name == name)
    case = Hd.make_design(spec)
    rec = Hd.fit(case, solver, with_checker=False)
    theta = None
    for p in Hd.POINTS.values():
        if Hd._sha(p[1]) == rec["sha"]:
            theta = p
    assert theta is not None
    return case, theta


def main() -> None:
    print("## 1. smallest |h| at convex points that fail every threshold")
    for name, solver in SHORT:
        case, point = returned(name, solver)
        d = Hd.oracle_design(case)
        h = np.sort(np.abs(S._exact_h(d, point[1])))
        print(f"  {name} {solver}: smallest |h| {np.array2string(h[:5], precision=2)}")
    print("\n## 2. smooth-gradient disagreement against the Richardson step")
    for name, solver in GRADIENT:
        case, point = returned(name, solver)
        _, theta, objective, _, _, W = point
        d = Hd.oracle_design(case)
        keep = (d.weights if d.weights is not None else np.ones(d.n)) > 0
        rows = keep & np.isfinite(d.exact)
        h = np.real(O.kink_h(d, theta, rows))
        Jh = O.kink_jacobian(d, theta, rows)
        w = (d.weights if d.weights is not None else np.ones(d.n))[rows]
        full = (np.sign(h) * w) @ Jh / d.W  # every row's |h| term, signed
        _, g_lib = objective(theta)

        def Fs(t: np.ndarray) -> complex:
            return O.mean_nll_smooth(d, t, rows)

        for step in (1e-3, 1e-4):
            G = O.grad_richardson(Fs, theta, h=step) + full
            err = float(np.max(np.abs(np.asarray(g_lib) / W - G)))
            print(
                f"  {name} {solver}: step {step:g}: max |G_lib - G_oracle| = {err:.2e}"
            )


if __name__ == "__main__":
    main()
