# One candidate type for every solver's attempts (#328)

auglag attempts are finished in `_attempt.finish_attempt`, as SciPy's are since
#298. Both return a `Candidate`, which `_restart_loop` ranks, and
`optimizer._build_result` alone builds the `OptimizationResult`. The criterion:
θ, raw statuses, verdicts and search records are unchanged across the suite.

## Tools

- `fit_log.py`: pytest plugin (copy of `research/interaction-design-327/`'s).
  It logs every outermost `_optimize` return and every library-gate call, one
  file per xdist worker. New here: auglag's diagnostics (KKT residual, ρ, outer
  iterations, multipliers and reported constraint rows, as bytes).
- `diff.py BEFORE_DIR AFTER_DIR [--noise RERUN_DIR]`: every fit and gate call,
  bit for bit, per test.
- `records.py BEFORE_DIR AFTER_DIR --noise RERUN_DIR`: the fit records as sets,
  whatever test logged them. It is blind to which test sets up a shared
  fixture, the cause of `diff.py`'s fit-count moves.
- `coverage_lines.py`: the `term-missing` uncovered lines, by source text, that
  are new after the change.

## Results (base `d8763ba`, 2026-12-20)

Two base runs, one after run (its suite split into four parts).

- `records.py`: 8 of 5,918 distinct fit records are in both base runs and not
  in the after run. None is a deterministic fit:
  - 3 come from tests with random inputs: two Hypothesis tests
    (`test_cdf_is_monotone_hypothesis`,
    `test_boxcox_fitted_transformation_monotone`) and the unseeded replay test
    `test_recorded_seed_replays_restarts[None-False-trust-constr]`. The last
    two also vary between six more runs of the base tree.
  - 5 come from tests that replace a solver path with a stub
    (`test_optimize_passes_parallel_lifted_start`,
    `test_tie_keeps_auglag_point`). The path now builds and judges the result
    itself, so a stub's result is no longer judged after it returns. θ and the
    log-likelihood are the same.
- Gate: of the 18,947 (test, θ) points judged in both runs, none changes its
  verdict.
- `diff.py`: the other moves are fit counts that differ by one between tests
  sharing a class- or module-scoped fixture, which `records.py` shows hold the
  same fits, and one more gate call in `test_interaction_scipy_omits_empty_rows`,
  which calls the path directly and so now sees its final judgement.
- Every other θ, log-likelihood, raw status, message, search record and auglag
  diagnostic is bit-identical; no arithmetic was reordered.
- Coverage: no uncovered line after the change that was not uncovered before
  (156 before, 152 after, by source text).
