# Interaction trust-constr: BFGS or the closed-form Hessian? (#255)

Evidence for [#255](https://github.com/RMKruse/mltpy/issues/255) on map #176.
The question: should interaction trust-constr fits **without** exponential
support rows pass `_hessian_interaction` (`hess=`) with the shift path's
initial barrier 1e-6 (ADR 0012), instead of running on BFGS?

No library code changed. `measure.py` patches, in its own process only, every
trust-constr `minimize` call that `_interaction_scipy` makes on a design without
support rows: it adds `hess=polish_problem.hess` (the closed form on F's
mean-weight scale, as used by `hessian_` and the polish) and
`initial_barrier_parameter = 1e-6`. As on the shift path, an attempt whose start
NLL is undefined keeps BFGS (it never happened here). Everything else, including
the SLSQP refinement, restarts, the gate and the ranking, is the library's own.
`candidate.patch` is the equivalent library change (Laplace excluded) that the
suite was run against; it was reverted afterwards.

Measured on `v0.6.0` at `bc04384` (src clean), Apple M5 Pro, macOS 26.6.2 arm64,
Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, Accelerate with
`VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`, `random_state=0`. R 4.6.1 with mlt
1.8.4 produced the fixtures (not rerun). Each JSON result records its environment.

## Reproduce

From the repository root (in a worktree, add `PYTHONPATH=<worktree>/src`):

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python research/interaction-trust-constr-hessian/measure.py --out research/interaction-trust-constr-hessian/results/grid.jsonl   # ~20 min
.venv/bin/python research/interaction-trust-constr-hessian/summarize.py research/interaction-trust-constr-hessian/results/grid.jsonl > research/interaction-trust-constr-hessian/results/summary.md
.venv/bin/python research/interaction-trust-constr-hessian/parity.py --out research/interaction-trust-constr-hessian/results/parity.json  # ~10 s
```

Suite-wide verdicts: apply `candidate.patch`, run the suite once on each tree
with `PYTHONPATH=<src>:research/mfcq-library-gate VERDICT_LOG=<log> pytest tests/ -p verdict_log`,
then `suite_verdicts.py before.jsonl after.jsonl` (`results/suite_verdicts.txt`).

## Case matrix

The #139 interaction cells (`fit-phase-baseline/harness.py`: Bernstein 3×1 at
n = 250, 1000, 4000; 4×2 at 1000; 6×3 at 250, 1000) plus #148's m = 28 cells at
n = 2000 and 10,000, with the #139 data generator. Each cell runs every base the
path accepts without support rows (normal, logistic, min- and
max-extreme-value, Cauchy, Laplace), unscaled and scaled (`x_s` from the #139
scaled case), and unweighted and weighted (integer weights 0–3, about a quarter
zero). That makes 192 configurations, each fitted on three routes: trust-constr
BFGS (today), trust-constr Hessian, and auglag as the F reference. Every fit is
judged by the library gate and by the test checker (`accept`: strict, convex
KKT, MFCQ) against the independent oracle. See `results/summary.md` for all
tables.

## Findings

**Smooth bases (normal, logistic, both extreme-value bases, Cauchy; 160
configurations).**

- Verdicts: the routes agree on 158 configurations. In one more, the 6×3
  n = 10,000 max-extreme-value fit, BFGS hits `maxiter` on all four attempts and
  is rejected (4.3 s), while the Hessian route verifies on its first attempt
  (1.2 s), within 2e-16 of auglag's F. Both routes are rejected on the 4×2
  n = 1000 max-extreme-value fit (`maxiter` × 4, where auglag verifies). The
  checker agrees with the library everywhere (strict accepted = library verified).
- F: every verified point on either route is within 1.8e-10 of the best verified
  F of the three routes. Hessian minus BFGS lies in [−1.4e-10, 2.6e-11], with no
  case beyond 1e-9 and none at the 1e-4 distinct-objective threshold.
- Status 4 (iterates leaving the domain ∂h/∂y > 0): none on either route, and no
  attempt raised. Restarts: 6 fits used them on BFGS, 1 on Hessian.
  `maxiter` exits: 16 attempts on BFGS, 4 on Hessian.
- SLSQP refinement (≤ 1000 rows): it replaced the trust-constr point in 158 of
  174 BFGS attempts and 159 of 163 Hessian attempts, and moved it by more than
  1e-6 in 46 and 30 of them (max |Δθ| 1.1e-4 and 7.3e-5, ΔNLL ≤ 6.1e-5 and
  3.7e-5). It remains a real step on both routes.
- Above 1000 rows (no refinement): ADR 0008's polish from the returned point
  converges on all 60 fits per route and lowers F by at most 4.3e-10 (BFGS) and
  1.7e-10 (Hessian). Neither route ends materially barrier-biased; the |Δθ| up to
  4e-3 lies along flat directions.
- Time: the Hessian route is faster in every cell, by a median ratio of 1.9 to
  3.5. At 6×3, n = 2000 it takes 0.055 s against BFGS's 0.205 s and auglag's
  0.186 s; at n = 10,000 it takes 0.34 s against 0.52 s and 0.71 s.

**Laplace (32 configurations).** No route verifies: the MLE sits on h = 0
kinks, and auglag is unverified too (#205). Here the Hessian route is clearly
worse. Its F is the lowest of the three in 4 configurations (BFGS 15, auglag
18), more than 1e-6 above the lowest in 27 (BFGS 13), with a median gap of
1.9e-3 (BFGS 2.1e-8) and a maximum of 2.1e-2 (BFGS 3.7e-3). It is also slower
at n ≥ 1000. The closed form puts ψ' = 0 off and on the kink, so Newton's model
has no curvature in h at all. That is ADR 0003's a.e. convention, correct for
inference at a smooth point but a poor model for the step.

**R parity.** On all 9 interaction fixtures (`interaction_bs_bs_{normal,logistic}`,
`interaction_hessian_{normal,logistic,min_extreme_value,normal_weighted}`,
`stram_bs_bs_{normal,mev,logistic}`), both routes verify. Both pass the
log-likelihood check (rtol 1e-6) and, where the tests compare θ, the θ check
(1e-4 for `interaction_bs_bs`, 1e-6 for `stram_bs_bs`). The routes differ by at
most 9.1e-7 in θ, and the Hessian route needs 29–64 trust-constr iterations
against BFGS's 79–134 (`results/parity.json`).

**Test suite with `candidate.patch` (Laplace keeps BFGS).** 7,022 passed and 36
skipped. 4 failed, all `test_constraint_routing[interaction{,_intercept}-normal-trust-constr-*]`,
which assert `hess is None` on interaction trust-constr. Library and checker
verdicts are otherwise identical test by test, with 24,740 verified gate calls
on both trees (`results/suite_verdicts.txt`).
`test_interaction_barrier_bias_case_is_reported_truthfully` is exponential, so
its route is unchanged and it passes.

## Rerun on the implementation (#256)

[#256](https://github.com/RMKruse/mltpy/issues/256) implemented the route in
`_interaction_scipy` (`4222c23`). `measure.py --routes library` fits every
configuration with trust-constr and no patch, so the library's own routing
decides, and `compare_library.py` compares each fit with the measurement run
(`results/library_summary.txt`). Same machine and environment as above, src
clean at `4222c23`.

- Smooth bases (160): every fit is bit-identical to the `hess` route of
  `results/grid.jsonl` in θ, log-likelihood, library verdict and checker
  record. All 163 trust-constr attempts received the Hessian. 159 verified and
  checker-accepted, the worst verified F is 1.7e-10 above the best verified F
  of all routes, and no fit raised or exited with status 4.
- Laplace (32): every fit is bit-identical to the `bfgs` route; none of the
  128 attempts received a Hessian.

Reproduce:

```sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python research/interaction-trust-constr-hessian/measure.py --routes library --out research/interaction-trust-constr-hessian/results/library.jsonl   # ~7 min
.venv/bin/python research/interaction-trust-constr-hessian/compare_library.py research/interaction-trust-constr-hessian/results/grid.jsonl research/interaction-trust-constr-hessian/results/library.jsonl
```

Suite-wide verdicts (`results/suite_verdicts_256.txt`): the #256 test suite run
once on the parent library (`c5aed87`'s `optimizer.py` in a copy of `src`) and
once on `4222c23`, each with `research/mfcq-library-gate/verdict_log.py`. The
parent fails only the four `test_constraint_routing[interaction{,_intercept}-normal-trust-constr-*]`
cases, which now expect the Hessian; the implementation passes all 7,071 tests
(36 skipped). Checker verdicts are identical (345 / 228 / 104). Library
verdicts differ in five tests:

- the four routing cases, whose stub now reaches the gate instead of failing
  first (2 `rejected` calls each, on the stub's unmoved start);
- `test_fitted_vcov_matches_r[normal-trust-constr]`, a case #256 added. One
  intermediate gate call moves from `inconclusive` (pass/fail depends on the
  activity threshold, LICQ) to `verified`: on BFGS the raw trust-constr point
  needed the SLSQP refinement to verify, on the Hessian route it verifies as
  returned. The fit's final verdict is `verified` on both.

## Files

| File | Content |
|---|---|
| `measure.py` | Route patch, case matrix, library and checker verdicts, polish gap, timing |
| `summarize.py` | `results/summary.md` from `results/grid.jsonl` |
| `parity.py` | R fixtures on both routes and auglag |
| `suite_verdicts.py` | Per-test verdict multisets of two `verdict_log.py` runs |
| `candidate.patch` | The library change the suite was run against (implemented in #256) |
| `compare_library.py` | #256: the implemented route against `results/grid.jsonl` |
| `results/grid.jsonl` | 576 fits, every attempt's status, refinement and polish data |
| `results/library.jsonl`, `results/library_summary.txt` | #256: 192 fits on the implemented route, and their comparison |
| `results/suite_verdicts_256.txt` | #256: per-test verdicts, parent library against the implementation |
| `results/summary.md`, `results/parity.json`, `results/suite_verdicts.txt` | Tables and raw parity data |
