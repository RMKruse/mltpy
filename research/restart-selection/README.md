# Restart selection (#206)

Implemented against `b4db247`, with #203's production gate unchanged except
that it now retains feasibility evidence when the gradient is nonfinite.
The restart/polish policies proposed in #217 were confirmed by the user on
2026-11-10: stop only on verified convergence, raise `RuntimeError` when every
attempt is unusable, and compare polished points with their originals.
No attempt limit, iteration limit, solver option or gate threshold changed.

`tests/test_optimizer_selection.py` covers raw-success false positives,
raw-failure verified points, lower-NLL infeasible/nonfinite/sentinel attempts,
within-class ordering, all solver/basis routes, exhausted verification budgets,
and polish acceptance under the same ordering. The existing optimizer tests
cover no usable candidate, exceptions, original likelihood units, seed replay
and the caller's `converged=False` behavior. No public attempt-history API was
added; backend status objects remain unchanged and selected raw status is
reported separately from convergence.

## Frozen audit counterexamples

The regression tests reconstruct the original data and replay the attempt
parameters from `research/solver-correctness-audit/results.json`, package-default
start, three allowed retries. NLL is recomputed from the original likelihood.
These tests do not depend on current solvers reproducing historical trajectories.
Attempt indices below are zero-based.

| Case | Historical selection | Selection using recorded audit verdicts | Selection using today's production gate |
|---|---|---|---|
| `160_offset_+0.5`, SLSQP | 3, support violation `3.8916e-8` | 2, accepted despite raw failure | 0, feasible but inconclusive; violation `9.6834e-9` |
| `160_offset_-0.5`, SLSQP | 2, feasible but rejected | 0, accepted despite raw failure | 2, feasible but inconclusive; violation `1.7620e-9` |
| `weights_global_1e+08`, auglag | 0, violation `3.1346e-2` | 1, feasible, raw success, inconclusive | 1, feasible but inconclusive; zero primal violation |

The first ordering test maps the recorded `accepted` audit verdict to verified
for the purpose of isolating candidate selection. It is not a production
certificate. A separate test injects the same raw backend points through
`optimize()` and uses the actual production gate.

**Acceptance limitation:** the literal historical negative-offset control does
not keep its formerly accepted point with today's gate. Both offset designs
have dependent active rows, making all their historical candidates inconclusive
under #203's stricter rank rule. The specified no-verified fallback therefore
selects the lowest-NLL finite, feasible point. The heavy-weight feasible point
is also inconclusive because its activity-threshold verdicts disagree. It must
not be reported as converged merely because the old backend said so.

The support-violating positive-offset attempt and the infeasible heavy-weight
attempt can no longer win. Reinstating the audit's accepted-point classifications
would require a separate convergence-certificate decision; this change does not
weaken the gate to satisfy an older acceptance label.

## Validation

- Full `pytest tests/ -q`: 5,035 passed, 36 skipped, 2 expected failures.
- Ruff lint and format checks pass for `src/`, `tests/` and the three adapted
  research callers. Strict mypy passes for the same production/checker scope
  used in CI (12 source files).
- Sphinx passes with warnings treated as errors and all notebooks executed.
  Its notebook kernel needed execution outside the filesystem/process sandbox.
- Repository-wide Ruff lint still reports 157 existing findings in 20 notebook
  and research files. Each finding was compared with that file at the base
  commit and matches. Repository-wide formatting also has existing failures;
  unrelated style cleanup is outside this change.

The broad optimizer audit and performance campaigns were not rerun. The three
frozen counterexamples above and the normal test suite are the acceptance
evidence for selection, not a new numerical-certification or performance claim.
