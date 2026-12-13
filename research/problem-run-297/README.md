# Problem and run: bit-for-bit parity (#297)

#297 restructures `optimizer.py` into a frozen per-fit problem
(`_ShiftProblem`, `_InteractionProblem`) and a fresh `_Run` per solver call.
It is a refactor: fitted results must not change at all. This folder holds the
evidence. The base is the parent commit `1a0749b` (`git archive`); the
changed tree is the #297 commit.

## Tools

- `fit_log.py`: a pytest plugin. For each *outermost* `optimizer._optimize`
  call it logs the raw bytes of θ, the original log-likelihood and every
  search record (`search`, `fallback_search`). It also logs the verdict,
  solver, seed, counts and message, plus every library-gate call
  (`mltpy.optimizer.verify`: θ bytes, verdict). Logging the outermost call
  keeps the ADR 0016 fallback inside its fit on both trees: before #297 the
  fallback re-entered `_optimize`, and after it does not.
- `diff.py BEFORE AFTER --noise RERUN`: compares per test, in call order,
  and requires every field to be identical. The only exception is the seed of
  an unseeded fit, whose effect on θ the comparison still sees. Tests that
  differ between two runs of the base are listed as noise.
- `corpus_parity.py OUT SHARD SHARDS`: fits all 302 designs of #180's corpus
  (`research/solver-mandatory-corpus`) on auglag, SLSQP and trust-constr with
  `random_state=0`, with single-threaded BLAS. Each fit records the same fields
  plus its ordered gate calls.
- `corpus_diff.py BEFORE_GLOB AFTER_GLOB`: requires every record to be
  identical.

## Results (2026-12-13, Apple M5 Pro, Python 3.13, NumPy 2.5, SciPy 1.18)

- **Suite:** 2,553 tests compared, with 9,641 fits and 48,545 gate calls:
  **0 moves**. Two base runs differ on 78 tests. All are known
  nondeterministic tests: unseeded seed replays (9), hypothesis (2),
  `test_trust_constr_objective_hessian` (64),
  `test_rank_deficient_exponential_polr_fit_stays_inconclusive`,
  `test_verbose_warns_on_non_convergence` and
  `test_boxcox_fitted_transformation_monotone`. The after run differs from
  the base on exactly those 78. The 14 tests found only in the after run are
  #297's new tests.
- **Corpus:** 906 fits (302 designs × 3 solvers) and 6,157 gate calls:
  **0 moves**. There are 880 verified fits, 8 rejected fits and 18 contract
  probes that raise.

## Research scripts that no longer run on #297

They all still import. These patch a solver path with a keyword-only wrapper
(`**kw`), which the `(problem, run)` signature breaks when the path is called:

- `research/convergence-verification/run.py`
- `research/interaction-trust-constr-hessian/measure.py`
- `research/laplace-kink-trust-constr-bfgs/kink_route.py`
- `research/laplace-shift-trust-constr-hessian/bfgs_route.py`

These still run, but each fallback now shows up as one `_optimize_held`
call, not two:

- `research/fit-rows-296/fit_log.py`
- `research/scaled-gradient-product/record_fits.py`

They stay frozen, as the issue asks.
