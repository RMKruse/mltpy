# Mean-weight objective acceptance (#201)

This checkpoint addresses the numerical regressions left by the objective
normalization draft and its integration with sparse trust-constr support rows.
It does not complete the separate convergence, candidate-selection or
rank-deficient certification work.

## What changed

All solver callbacks still minimize `F = NLL / W`; statistical reporting keeps
the original weights. The fixes calibrate fit defaults for that scale, refine
small SciPy solves, and correct auglag's saved-iterate ordering:

- SciPy defaults to `tol=1e-12`; trust-constr applies it to `gtol` and `xtol`.
- Auglag fit defaults use `rho_init=0.1` (`1` for exponential interaction
  support), `outer_tol=feas_tol=1e-10`, `theta_tol=1e-12`, and inner
  `gtol=1e-12`, `ftol=1e-15`, `maxiter=500`. Explicit options and standalone
  auglag defaults are unchanged.
- With `polish=True`, raw SciPy successes receive one SLSQP refinement within
  the remaining iteration budget. The original NLL must remain finite and
  cannot increase; every original constraint is checked. Rejected refinement
  iterations count. Accepted messages retain both stages.
- Dense refinement is capped at 1000 constraint rows. An uncapped diagnostic
  replay of the 100,000-row workload took 113.31 s, including 69.24 s in a
  rejected SLSQP refinement. Large systems await sparse polishing.
- Among saved auglag outer iterates, a feasible point now takes priority over
  an infeasible point with a smaller mixed KKT residual. A regression test
  exercises that ordering directly.

## Weight and statistical-scale evidence

Run from the repository root using the dev environment:

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python research/mean-weight-acceptance/run.py
```

The runner reuses the test-suite designs and independent checker. It records
source hashes and environment details in [results.json](results.json).
Python 3.13.13, NumPy 2.5.4 and SciPy 1.18.1 were used on macOS arm64.

The 240 fits cover all three backends, 16 paths, and weight multipliers
`1e-8`, `1e-4`, `1`, `1e4`, `1e8`. Paths include shift, scaling, pinned and
scaled-pinned refits, left/right/interval censoring, left/right/two-sided
truncation, interaction, scaled interaction, ordinal, and scaled, unscaled
and interaction exponential support rows. One row has zero weight.

- Every fit retains its unit-multiplier parameter vector within the declared
  `2e-5` absolute tolerance. The maximum observed change is `1.061e-5`.
- Raw convergence flags and independent checker classifications are constant
  across the five weight multipliers in every solver/path group.
- Independent verdicts: **210 accepted, 30 inconclusive, zero rejected**.
  The inconclusive certificates are the scaled and unscaled exponential shift
  cases for each solver: their active support Jacobians are rank deficient.
  They have not been promoted to accepted solutions.
- Five auglag exponential-interaction fits have raw `converged=False` while
  passing the independent checker. The raw flag is deliberately retained;
  verified production status belongs to #203.
- The largest original-log-likelihood error after dividing out the multiplier
  is `1.528e-9` (test limits: `rtol=1e-9`, `atol=1e-8`).

Real callback tests also compare F-scale values, gradients and supplied Hessians
to independent calculations, including absent weights and reduced pin
coordinates. Statistical tests verify original-weight likelihood, information,
scores, covariance, active covariance and fixed-parameter profile-LR values.
No likelihood or parameter comparison tolerance was relaxed.

The substantive SLSQP regression is now resolved. On the existing exponential
scaling fixture with one seeded normal shift column, original NLL previously
stopped at 43.497537 with normalized stationarity 27.31. It now reaches
33.658475632 with stationarity `2.66e-8`. Trust-constr reaches the same NLL
with stationarity `9.35e-12`; auglag differs by about `1.1e-10` in NLL.
All three certificates remain inconclusive because of the active Jacobian rank.

## Status compatibility and test changes

Fitted-value comparisons remain separate from backend status. The
right-censored exponential shift/scale fixture and the exponential interaction
fixture now require a rejected auglag stall under the tighter defaults.
Their existing likelihood, parameter and support comparisons still pass.
The no-offset scaled-exponential comparator also reports a rejected auglag
stall while matching the other solvers' likelihoods.

The exponential no-covariate R fixture used to demand the exact floating-point
inequality `theta[0] >= 0`. Values near `-4e-11` now pass the complete independent
checker, including the agreed `1e-8` normalized feasibility gate, instead of
being rejected by that exact-zero guard. Its R likelihood/parameter tolerances
are unchanged. One exponential start-sensitivity expected failure now passes
and its xfail marker was removed. Routing/Hessian inspection tests explicitly
disable polish when they inspect only the first solver stage.

## Resource checks and limits

The existing external-RSS harness was rerun against this source snapshot:

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python research/sparse-support-acceptance/run.py \
  --output /private/tmp/mltpy-201-acceptance-resources.json
```

[resource-results.json](resource-results.json) preserves the output separately
from the historical #210 evidence. All 38 workers meet the harness budgets:

| Workload | Maximum sampled RSS | Maximum worker wall time |
| --- | ---: | ---: |
| 36 historical 10,000-row shift/interaction cells | 155.29 MiB | 3.11 s |
| Scaled 10,000-row probe | 177.21 MiB | 6.29 s |
| 100,000-row shift growth probe | 687.02 MiB | 46.19 s |

Resource compliance is not solution acceptance. The 37 quality-checked workers
are **36 inconclusive and one rejected**. The rejected saved-start case is
`joint_shift_13_s0 / perturbed_1_r0.1 / R0`, with normalized primal violation
`0.0267441` and raw `converged=False`. The growth probe checks resources only.
These findings remain with the broader gate/selection and rank-policy work;
this checkpoint does not certify the large corpus or close #210.

## Final verification

- `pytest tests/ -q`: **4734 passed, 36 skipped, 3 xfailed** (59.02 s).
- `ruff check src/ tests/ research/mean-weight-acceptance/run.py`: pass.
- `ruff format --check src/ tests/ research/mean-weight-acceptance/run.py`: pass.
- `mypy src/mltpy --strict`: pass, all nine source files.
- `sphinx-build -b html -W --keep-going docs/ docs/_build/html`: pass.

Logs on the task host are `/private/tmp/mltpy-201-acceptance-pytest-final.log`,
`/private/tmp/mltpy-201-acceptance-sweep.log`,
`/private/tmp/mltpy-201-acceptance-sphinx.log` and
`/private/tmp/mltpy-201-acceptance-resources.log`. Expected experimental-path,
invalid-trial overflow and SciPy quasi-Newton warnings remain visible.
