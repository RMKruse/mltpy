# The interaction design as the interaction path's evaluator (#327)

`_InteractionDesign` became the interaction path's likelihood evaluator, with
the `(θ, dist)` methods of `_CensoredDesign`, and both problems' polish
problems come from one builder, `optimizer._polish_problem`. The criterion:
interaction fits are unchanged across the suite (θ bit-identical, verdicts
identical), and the replaced kernels' values are unchanged bit for bit.

## Tools

- `fit_log.py`: pytest plugin (copy of `research/attempt-298/fit_log.py`).
  It logs every outermost `_optimize` return (θ, log-likelihood and search
  records as bytes; verdict, solver, counts, message) and every library-gate
  call, and marks interaction fits. Each xdist worker writes its own
  `fits.<worker>.jsonl`, so the suite runs in parallel.
- `diff.py BEFORE_DIR AFTER_DIR [--noise RERUN_DIR]`: every fit and gate
  call, bit for bit, per test (copy of `research/attempt-298/diff.py`).
- `interaction_fits.py BEFORE_DIR AFTER_DIR [--noise RERUN_DIR]`: each
  test's interaction fits, θ bytes and verdict.
- `kernels.py OUT.json`, run once per tree (`PYTHONPATH=<tree>/src`): the
  old free kernels or the new design methods on 576 inputs (8 distributions
  including the Laplace smooth part, 3 weightings, offset and scaling on and
  off, 3 θ including an infeasible one, 2 seeds); `compare_kernels.py
  BEFORE AFTER` compares the outputs and errors bit for bit.
- `coverage_lines.py`: the `term-missing` uncovered lines, keyed by module
  and source text, that are new after the change.

## Results (base `b08c833`, 2026-12-18)

Kernels: `log_likelihood`, `nll`, `nll_and_grad` and `hessian` are
bit-identical on all 576 inputs, errors included (same type and message).
`score_rows` is bit-identical on 504; the other 72 are exactly the Laplace
smooth part, where the old score kernel used `_neg_score` and the gradient
`_exact_neg_score` (the drift the ticket fixes).

Suite (two base runs, one after run, all parallel):

- 424 interaction fits in 301 tests. Every θ is bit-identical and every
  verdict identical, except in the two unseeded `random_state=None` replay
  tests (`test_recorded_seed_replays_restarts[None-True-slsqp]` and
  `[None-True-trust-constr]`), which also differ between the two base runs;
  their verdicts are identical.
- All 9070 fits and 46698 gate calls: 15 deterministic moves. 9 are
  shift-path fit-count swaps between tests sharing a class- or module-scoped
  fixture, which xdist's work stealing sets up in different tests; a serial
  rerun of their files on both trees shows none of them. The other 6 are
  `test_fit_callbacks_and_invalid_trials_are_translation_invariant`'s
  interaction cases: the test now shifts the design's `nll` as well as
  `nll_and_grad`, as its shift cases already did, so the reported
  log-likelihood and search objectives move by the constant; θ and the
  verdict do not.
- Coverage: no uncovered line after the change that was not uncovered
  before (159 before, 156 after, by source text).

The trust-constr undefined-start probe now calls `solver_true_nll` (the
solver weights), as the shift path's does; no fit or verdict in the suite
moved with it.

Error order: the design's messages are those the adapters raised before,
word for word. One order moves on doubly invalid fits: the fit's design is
built in `_optimize_held`, where the shift design is, and evaluates its
positive-weight rows at build, so an off-support response is now refused
before an invalid option (`search_budget`, `fixed_params`, exponential with
`scaling`), where the option error came first before. A missing `X` keeps
its message and its place after the input and option checks.
