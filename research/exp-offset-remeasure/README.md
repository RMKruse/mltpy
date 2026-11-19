# Re-measuring the nonzero-offset exponential interval designs (#212)

Evidence for
[Re-measure the nonzero-offset exponential interval designs after the fixes](https://github.com/RMKruse/mltpy/issues/212),
package P13 of the
[implementation umbrella](https://github.com/RMKruse/mltpy/issues/176). It reruns
finding 2 of the [solver audit](../solver-correctness-audit/README.md) on the
current code. **No production code, default, tolerance or test was changed.**

Library: `v0.6.0` at `2cecbac` (source sha256 `0de06e11…ab4e3`, clean `src/`).
Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, Accelerate BLAS, macOS 26.6.2 arm64, all
thread variables set to 1. Every fit completed in under 2 s.

## Answer

- **The solver failure is gone.** Every solver reaches the same point on all four
  designs from every start that could be run, which makes 56 of 57 fits:
  - each point is feasible to 1e-15, with F = 1.609487056763 on every design
    (spread ≤ 5e-13);
  - auglag reaches it in 19 of 19 runs. In the audit it was 0 of 23 accepted,
    returning infeasible points or F up to 7.2e-2 worse;
  - the exception is trust-constr from one perturbed start, which hit its
    evaluation limit at an F 1.95 worse. It reports `converged=False` and is rejected.
- **#212's acceptance is not met.** The ported checker accepts no point, and every
  fit reports `converged=False`. Under the ticket, a follow-up issue is required:
  [Can the degenerate support MLE of the nonzero-offset exponential interval designs be accepted?](https://github.com/RMKruse/mltpy/issues/225).
- **Why.** The common point is a degenerate vertex: θ₀ = −offset, β = 0, γ = 0, all
  within 3e-13. All 150 support rows h(a|x_i) + offset_i ≥ 0 are active there, plus
  one monotonicity row: 151 active columns of rank 3, or 4 with the shift block.
  - The 30 lowest-bin rows have intervals that start at the support end a = 0.
    Their probability F(h_hi) − F(h_lo) falls as h_lo rises (feasible-side score
    −f(h_lo)/P < 0), so the fit pushes each of them to its bound h_lo = 0.
  - The offset is constant while x_s and x_d vary, so all 30 rows can sit on the
    bound together only at β = γ = 0, which is generically the only solution.
    That point puts every support row on its bound.
- **Two separate gaps block acceptance:**
  1. *Oracle branch at the kink.* `tests/_likelihood_oracle.py` switches
     exponential interval and survival terms to the infeasible branch once
     Re h ≤ 0, so it drops −f(h_lo)/P at an active support row. The library keeps
     the feasible side for h_lo ≥ −1e-7 (`_pair_density_weights`). The ported
     checker's "library gradient disagrees with oracle" error is exactly
     1.007·k/30, where k is the number of lowest-bin rows that rounding puts at
     h ≤ 0. With a feasible-side oracle, which the audit protocol prescribes at
     the kink (`diagnose.py`), the gradients agree to 1e-14.
  2. *Rank.* With that oracle, all 56 points pass every residual gate at all
     three activity thresholds; the worst stationarity is 4.1e-7. They remain
     inconclusive only because the active Jacobian is rank-deficient. The library
     gate reports the same. This is the class that
     [#213](https://github.com/RMKruse/mltpy/issues/213) keeps unverified and
     [#215](https://github.com/RMKruse/mltpy/issues/215) decides.
- **Before and after.** The audit accepted SLSQP on three designs at this same
  objective, because its checker had no rank requirement. Under today's contract
  those points would also be inconclusive.

## What was run

| Asset | Content |
|---|---|
| [`run.py`](run.py) → [`results.json`](results.json) | 4 designs × 3 solvers × 6 jobs: 57 fits and 15 starts not run. |
| [`diagnose.py`](diagnose.py) → [`diagnosis.json`](diagnosis.json) | Support activity, kink rows and a feasible-side recheck of every returned point. |
| [`summarise.py`](summarise.py) → [`summary.md`](summary.md) | All tables: verdict per start, objectives, mechanism, status against the checker, before and after, and acceptance. |

- **Designs.**
  - The four `coverage_interval_shift_{False,True}_offset_{-0.2,+0.2}` cases are built
    by `research/optimizer-regressions/probe.py`, so the data are the same and no new
    draw is made.
  - Each has 150 interval rows in quintile bins, the exponential base, Bernstein
    order 4, scaling `xs`, an optional shift `xd`, and a constant offset of ±0.2.
- **Jobs per design and solver.**
  - Five controlled starts, each fitted with `max_restarts=0` and
    `search_budget=1`: the package start, and the audit's four perturbations of it
    (seed 172, radii 0.1, 0.1, 1, 1; the first draw in 100 that is strictly
    feasible on every row and has a finite independent likelihood).
  - The package-default fit (`max_restarts=3`, `search_budget="auto"`, so K = 1).
  - Every fit uses `random_state=0`. Starts go in through the internal
    `_optimize(theta_start=…)`, which keeps the package start as the
    certificate anchor.
  - The same five starts were not run as in the audit, which shows the draws
    replicate.
- **Checker.**
  - Every returned θ goes through `tests/_solver_checker.py` with
    `tests/_likelihood_oracle.py` (complex-step gradients).
  - The rows are the monotonicity rows plus the nonlinear support rows
    θ₀·exp(0.5·x_s·γ) + x_d·β + offset ≥ 0 (ADR 0005).
  - Solver status is recorded, never trusted.

## Limitations

- These designs were not compared with R.
- The mechanism describes the fitted objective of these synthetic designs, which
  have a constant offset and a lowest bin that starts at the support end. It is not
  a claim about other exponential designs.
- trust-constr on exponential support rows may still change with
  [#210](https://github.com/RMKruse/mltpy/issues/210) and
  [#211](https://github.com/RMKruse/mltpy/issues/211).
- The counts are deterministic at the seeds above; they are not a population sample.

## Rerun

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src .venv/bin/python research/exp-offset-remeasure/run.py        # ~20 s
PYTHONPATH=src .venv/bin/python research/exp-offset-remeasure/diagnose.py
.venv/bin/python research/exp-offset-remeasure/summarise.py > research/exp-offset-remeasure/summary.md
```
