# Solver correctness and convergence reporting audit (#174)

Evidence for [Audit solver correctness and convergence reporting](https://github.com/RMKruse/mltpy/issues/174),
part of [Audit optimizer correctness, R parity, and performance](https://github.com/RMKruse/mltpy/issues/168).
It applies the agreed [acceptance protocol](https://github.com/RMKruse/mltpy/issues/172#issuecomment-6563332662).
**No production code, default, tolerance or test was changed.**

Library: baseline `2659daca`; the source hash `47fbb2b7…cebf` equals the one recorded by
[the regression baseline](../optimizer-regressions/README.md). Evidence checkout `3e67ae9`
plus this directory. Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, Apple M5 Pro, macOS 26.6.2
arm64, Accelerate BLAS, all thread variables set to 1. Every fit completed within 1.5 s;
no timeouts or exceptions occurred.

## Answer

**No.** Under the protocol's independent gates, none of the three solvers solves the
constrained problem and reports truthfully across all supported paths. Each solver has
a regime where its raw `converged` flag disagrees with independent validity, and these
regimes differ by solver:

- **auglag:** reliable on unit-scale shift fits. It fails or falsely succeeds when the
  total weight is far from 1. It fails on every nonzero-offset exponential interval
  design. Its stall exit reports convergence at non-stationary points. It also returns
  monotonicity and support violations up to 4e-8, which is above the 1e-8 gate.
- **SLSQP:** the most scale-robust, because the wrapper normalises its weights. Its raw
  status is the noisiest: it reports success at gradients of 1e-6 to 1e12, and failure
  at independently accepted exponential-offset points.
- **trust-constr:** accepted at unit scale. It reports success on `xtol` and under
  absolute barrier and `gtol` settings that change with weight scale. Its interior points
  often leave a slack-dependent, inconclusive activity classification.
- **Shared restart loop:** it ranks attempts by NLL alone, so an infeasible or
  non-converged attempt can replace an accepted or converged one, and the reported status
  is that attempt's.

No case shows competing local basins. Wherever two or more controlled starts were
accepted, their F values agree within 1e-8. The defects are in stopping, scaling,
selection and reporting, not in the presence of multiple optima.

## What was run

| Asset | Content |
|---|---|
| [`checker.py`](checker.py) | Independent gate implementation; see the method notes below. |
| [`run_audit.py`](run_audit.py) → [`results.json`](results.json) | 39 cases × 3 solvers × {0, 3} restarts, plus the five-start diagnostic: 639 records, 549 fits and 90 starts not run. Every restart attempt is checked separately. |
| [`analytic_probes.py`](analytic_probes.py) → [`analytic.json`](analytic.json) | `auglag_minimize` on known-answer problems: translation, scale, inner failure, saddle, failed constraint qualification, unbounded AL subproblem, transient `LinAlgError`, multiplier freshness. |
| [`scale_sweep.py`](scale_sweep.py) → [`scale_sweep.json`](scale_sweep.json) | Uniform weight multiplier k = 1e-8 … 1e8, on two cases, for all solvers. |
| [`contract_probes.py`](contract_probes.py) → [`contract.json`](contract.json) | Unsupported and invalid input per solver. |
| [`summarise.py`](summarise.py) → [`matrix.md`](matrix.md); [`analyse.py`](analyse.py) → [`classification.json`](classification.json) | Validity matrix, status-versus-verdict tables, restart selection, five-start table, and the mechanism of each non-accepted fit. |

**Cases.** The corpus has five groups:

- the 17 baseline regression designs, including the four nonzero-offset interval designs
  and the literal and corrected #162 flags;
- shift fits for normal, logistic, minimum and maximum extreme value, Laplace and
  exponential links, exact; normal, minimum extreme value and exponential right-censored;
  and normal interval-censored;
- weights: total multipliers 1e-8 and 1e8, non-uniform, and 10% zero-weight rows;
- pins: β pinned, `lower`/`upper` pins, and the scaled exponential with β pinned;
- an exact interaction Bernstein tensor design, the #178 exponential-support interaction,
  and the captured scaled `Coxph` R-parity fit, checked against R's own point.

**Method notes on `checker.py`.**

- **Objective scale.** All gates use F = f/W, the mean NLL per unit weight.
- **Constraints.** Rows are rebuilt from the model definition for shift paths:
  monotonicity, h(a|x_i) ≥ 0 for the exponential link, pins, and `lower`/`upper`. Each
  row is normalised as in #172 §2 at the shared start.
- **Multipliers.** They are refitted by BVLS (`lsq_linear`) at activity thresholds 1e-8,
  1e-7 and 1e-6. A pass at all three is *accepted*, a fail at all three is *rejected*,
  and a mixed result is *inconclusive*.
- **Gradient oracle.** The library gradient is used only if it agrees with a
  Richardson central difference of the **independent** scipy likelihood.
  - For the exponential link the oracle uses the feasible-side branch formulas, because
    the protocol forbids centred differences across the h = 0 kink.
  - Laplace fits are marked inconclusive because the objective is nonsmooth.
- **Second order.** The reduced-Hessian check runs only on regular cases with linear
  active rows.
- **Limits.**
  - Interaction rows and the interaction objective come from the library. They are
    labelled as such in each record and are not independent.
  - The Bernstein evaluator is the public one; the mathematics audit owns basis
    independence.

## Validity matrix (default start, `random_state=0`)

Each cell shows the raw status (✓ converged, ✗ not) followed by the verdict (A accepted,
R rejected, I inconclusive). † marks a run where an accepted attempt was discarded;
`rN` gives the number of restarts used. The full table with all six cells per case is in
[matrix.md](matrix.md).

| solver | budget | ✓A | ✓R false success | ✓I | ✗A false failure | ✗R | ✗I |
|---|---|---|---|---|---|---|---|
| auglag | 0 | 19 | 8 | 2 | 0 | 10 | 0 |
| auglag | 3 | 19 | 8 | 2 | 0 | 10 | 0 |
| SLSQP | 0 | 23 | 10 | 1 | 3 | 2 | 0 |
| SLSQP | 3 | 23 | 10 | 1 | 2 | 3 | 0 |
| trust-constr | 0 | 21 | 5 | 9 | 0 | 3 | 1 |
| trust-constr | 3 | 21 | 5 | 11 | 0 | 1 | 1 |

These are 39 deterministic cases, not a population sample. The restart budget changes
little. Restarts lifted two trust-constr interval fits from ✗R to ✓I. On the two
exponential-offset designs they made SLSQP return a different attempt (†), turning one
accepted fit into a rejected one.

Grouped by mechanism, across both restart budgets ([classification.json](classification.json)):

| Mechanism | auglag | SLSQP | trust-constr |
|---|---|---|---|
| Accepted | 38 | 51 (5 with raw ✗) | 42 |
| Stationarity miss with objective within 1e-8 of the best accepted | 3 | 16 | 4 |
| Stationarity miss with objective gap ≤ 1e-6 | 3 | 2 | 0 |
| Materially worse objective (gap > 1e-6) | 4 (2 raw ✓) | 0 | 5 (4 raw ✓) |
| Infeasible return (> 1e-8 normalised) | 20 (10 raw ✓) | 1 | 0 |
| Non-finite independent likelihood at the returned θ | 2 | 0 | 0 |
| Inconclusive: activity-threshold dependent | 4 | 0 | 20 |
| Inconclusive: oracle disagreement (Laplace and literal clipping) | 0 | 2 | 2 |
| Rejected with no accepted comparator (ill-posed literal flags, Laplace, hard interval) | 4 | 6 | 5 |

## Findings

Severity reflects the effect on what a user receives. Confidence is *confirmed* when a
reproducible counterexample exists, and *code* when the finding is established by reading
the code while its runtime impact remains unmeasured.

### F1. Convergence tests depend on objective scale (high; confirmed)

auglag's `outer_tol`, inner `gtol`, `feas_tol` and `rho_max` are absolute. So are
trust-constr's `gtol` and `initial_barrier_parameter = tol`. A uniform weight multiplier
k changes neither the MLE nor any audit verdict, yet it changes their outcomes:

- **Analytic.** For ½‖θ−t‖²·k subject to θ₁ ≥ 1, auglag at k = 1e-8 reports "KKT
  conditions satisfied" after one outer iteration at θ = (1, 0). The answer is (1, 2).
  `analytic.json`, probe *translation/scale*.
- **Sweep, from `scale_sweep.json`:**
  - auglag: false success at k = 1e-8 (normal, F gap 5.1e-2, stationarity 0.10). Failure
    at 1e-6. At 1e8 it returns infeasible points (3.1e-2) or a θ whose independent
    likelihood is infinite.
  - trust-constr: `converged=True` with stationarity ≈ 1 on the exponential-offset design
    at k = 1e-8, 1e-6, 1e-4, 1e-2 **and** 1e4. It is not monotone in k.
  - SLSQP: accepted at every k, because the wrapper normalises weights to mean 1
    (`optimizer.py` `_solver_weights`).
- **Reach.** `model.fit(weights=…)` with a small or large total weight hits this path
  directly. auglag's `rho_max = 1e8` cannot dominate an objective scaled by 1e8, which
  explains the infeasible returns.
- **Minimal remediation scope.** Give every solver the same scale-free objective (F, or
  the SLSQP normalisation generalised), and express feasibility on normalised rows.
  Changing defaults is a decision for the remediation plan.
- **Regression test.** For each solver and each k in 10^{−8,…,8} on
  `family_normal_exact` and `160_offset_-0.5`: the same status, and θ equal within the
  coefficient diagnostic.

### F2. Nonzero-offset exponential interval designs (high; confirmed)

- **auglag.** It fails all four designs from every start: 0 of 23 runs accepted. It
  returns infeasible points (up to 5.7e-2) or points with an F gap of 7.2e-2. Its raw
  status is truthful (✗).
- **SLSQP.** It is accepted on three designs.
- **trust-constr.** It hits the evaluation limit on two designs at `max_restarts=0`
  (`hess=None`, using the BFGS shortcut for exponential intervals). Default restarts
  recover inconclusive points.
- **`coverage_interval_shift_False_offset_+0.2`.** No solver or start produced an
  accepted point. SLSQP reports ✓ at stationarity 2.9e-6.
- **Coordination.** The kink and branch semantics belong to the mathematics audit. The
  solver failure is this audit's.
- **Tests.** All four designs on each solver, from the default and five controlled
  starts. Expect independent acceptance, or an explicit non-convergence status.

### F3. Restart selection keeps the lowest NLL whatever its feasibility or status (medium-high; confirmed)

`_restart_loop` (`optimizer.py:869–873`) keeps the attempt with the lowest verified NLL.
The verification catches only `InfeasibleParameterError`, so violated monotonicity or
support rows pass. The loop stops at the first success. The reported `converged` and
message come from the *kept* attempt.

- **`160_offset_+0.5`, SLSQP.** Attempt 2 was accepted. Attempt 3, which violates support
  by 3.9e-8 and has an NLL lower by 3.1e-8 per unit weight, is returned instead.
  `160_offset_-0.5` behaves the same way.
- **`weights_global_1e+08`, auglag.** Attempt 1 converged and was feasible. Attempt 0,
  not converged and infeasible by 3.1e-2, is returned with `converged=False`.
- **#178 independently.** The interaction exponential-support fit returns infeasible
  attempts from 8 of 10 perturbed starts.
- **Remediation.** Lexicographic selection: normalised feasibility, then raw success,
  then NLL.
- **Test.** A synthetic `run_fn` yields an infeasible attempt with lower NLL followed by a
  feasible converged attempt; the loop must return the second one, with its status.

### F4. auglag's stall acceptance is neither translation-invariant nor a stationarity certificate (medium; confirmed)

The floor `θ_tol^(2/3)·(1+|f|)` (`_auglag.py:799`) changes when a constant is added to f.
Its working set takes rows with slack whenever `max(0, μ−ρg) > 0`.

- **Analytic.** With a 1e-3-biased gradient, the inner L-BFGS-B fails. At c = 0 auglag
  reports "stalled". At c ≥ 1e3 it reports "Converged". The point is the same and its
  true stationarity is ≈1.
- **Scaled `Coxph` R-parity fit.**
  - auglag reports `converged=True` at stationarity 2.4e-2, with the nearest rows about
    2e-5 from active.
  - Its F is 8.2e-7 per unit weight worse than SLSQP and trust-constr. Those two reach
    0.920980836, which is better than R's own point by 2.1e-9.
  - R's point itself fails the gates: monotonicity violation 1.7e-8, stationarity 1.9e-5.
    The protocol classes it as *reference inconclusive*.
  - All 3 controlled starts for auglag were ✓R.
- **Elsewhere.** Small-gap ✓R on `family_logistic_exact`, `family_normal_right` and
  `family_min_extreme_value_right`.
- **Remediation.** A scale given before the fit, such as W or start-gradient units, in
  place of `1+|f|`. Admit only rows with normalised slack ≤ τ, and require
  complementarity in F units. This revisits ADR 0004 and is a decision for the
  remediation plan.
- **Test.** auglag status is invariant to `fun + c` on `analytic_probes` and on a
  stalling corpus fit.

### F5. trust-constr and SLSQP success flags pass through without verification (medium; confirmed)

The wrapper reports `bool(result.success)`.

- **trust-constr.** It counts `xtol` termination (status 2) as success. Example:
  `162_normal_literal` reports ✓ at stationarity 48.
- **SLSQP.** It reports "Optimization terminated successfully" at stationarity 6.8e12 on
  the same design. That design's likelihood may have no finite maximiser (ill-posedness
  is unproven), and the status is false regardless.
- **Interaction trust-constr.** It does not set `initial_barrier_parameter` (only the
  shift path does, at `optimizer.py:1362`). On `interaction_exp_offset_cubic` it reports
  ✓ at stationarity 2.2e-4, a barrier bias with an F gap of 2.5e-10.
- **Inconclusive verdicts.** trust-constr's 20 activity-threshold-dependent verdicts are
  interior points with slack between 1e-7 and 1e-6.
- **Remediation.** Report `converged` only after an independent first-order check on the
  returned point (the `checker.py` logic, made a library function), and do not count
  `xtol` termination as success.
- **Test.** Every corpus fit whose verdict is ✓R must report `converged=False` or carry a
  qualifying flag.

### F6. auglag's feasibility tolerance is looser than the protocol (low-medium; confirmed)

- **Tolerances.** `feas_tol = 1e-7` applies to raw rows, and `_ncg_polish` accepts
  violations down to −1e-8 raw.
- **Effect.** 10 coverage fits report ✓ while violating monotonicity or support by
  1.1e-8 to 3.9e-8 normalised. Their F gaps are within ±2.5e-9: being infeasible buys a
  slightly better objective.
- **Consequence.** A negative Bernstein increment permits h' < 0 between support points
  (a model-validity edge case).
- **Decision needed.** Either 1e-8 normalised becomes the contract, or the finished point
  is projected.
- **Test.** The minimum normalised slack is ≥ −1e-8 on every accepted corpus fit.

### F7. SLSQP status fidelity at tolerance level (low; confirmed)

- **False successes.** 16 ✓R fits have stationarity 1.1e-6 to 4.3e-6. Fourteen are
  within 1e-8 of the best accepted objective and two within 5.7e-7. `ftol = 1e-8` applies
  to f normalised by W.
- **False failures.** 5 ✗A fits on the exponential-offset designs end with "Positive
  directional derivative for linesearch" at independently accepted points.

### F8. Inner failures are not propagated (low; confirmed)

- **Inner status ignored.** `auglag_minimize` never reads the inner `result.success`.
- **`LinAlgError` swallowed.** It is caught at `_auglag.py:680` and ends the loop with
  the message "Maximum outer iterations reached" after 3 of 50 iterations (probe
  *transient LinAlgError*). The restart loop's own `LinAlgError` handling is therefore
  unreachable for auglag inner solves.
- **Truthful failures.** The failed constraint qualification and redundant rows at
  ρ = 1e6 both end non-converged, correctly.
- **No failure observed.** The unbounded AL subproblem was solved from both starts.

### F9. Diagnostic freshness (low; confirmed, small impact)

- **Pre-update multipliers.** `mu_ineq` and `lambda_eq` are the multipliers from before
  the last update (`_auglag.py:734–740`).
- **Pre-polish diagnostics.** After a polish, `kkt_residual`, `mu_ineq` and the message
  describe the pre-polish point. Polish ran on 10 auglag fits, all non-converged, with
  reported KKT residuals up to 5e6 for the old point.
- **Measured impact.** On the 81 accepted auglag fits, the returned multipliers explain
  the gradient within 1.8e-7 per unit weight, so the active-set covariance mask
  (`model.py:1942`) is not materially affected in this corpus.

### F10. Profile CI accepts unverified pinned refits (medium; code)

`model.py:2569–2572` rejects a refit only if `not converged and kkt is not None and
kkt > 0.1`.

- **SLSQP and trust-constr.** `kkt_residual` is always `None`, so every non-converged
  refit is accepted.
- **auglag.** Raw KKT up to 0.1 is accepted; the threshold is scale-dependent.
- **Test.** Force a failing pinned refit on each solver and expect
  `_ProfileInnerFailure`.

### F11. Laplace (medium; confirmed as unverifiable)

- **Smooth solvers.** Smooth stopping tests run on the kinked objective.
- **No certificate.** No fit has an applicable certificate. SLSQP reports ✓. auglag
  returns support violations up to 7.3e-2.
- **Decision.** Either add subgradient-aware checks, or state explicitly that the Laplace
  link has no convergence certificate. Coordinate with the mathematics audit.

### F12. Reproducibility and input contracts (low; confirmed)

- **Unseeded restarts.** `OptimizerConfig.random_state` defaults to `None`
  (`optimizer.py:201`, 1056), so any fit that restarts is not reproducible. This
  includes `tests/test_r_parity_auglag.py`, as #178 also found.
- **Weight validation.** Internal `optimize()` accepts negative or all-zero weights on
  auglag and SLSQP: all-zero weights return the start with `converged=True`.
  trust-constr rejects them. `model.fit` validates first, so this is internal only.
- **Contradictory pins.**
  - A pin that conflicts with `lower` yields a different behaviour per solver:
    θ₀ = 0.5 not converged, a raised `InfeasibleParameterError`, or θ₀ = 1.0 not
    converged.
  - `lower > upper` raises `InfeasibleParameterError` instead of a `ValueError`.
- **Unsupported interaction combinations.** All three are rejected on every solver,
  which is correct.

### Not defects in this corpus

- Translation of f up to 1e8 on the KKT exit path.
- The saddle start. It is reported as a KKT point, which is first-order correct. The
  reduced Hessian is −2 and restarts don't perturb β or γ; this is a limitation, not a
  reporting defect.
- Basin multiplicity.
- Pins on shift paths, and the scaled exponential paths of the regression designs
  #161 and #165. All accepted.

## Limitations

The protocol's mandatory corpus is **not** fully covered:

- **Not run.**
  - Truncation.
  - Size and conditioning designs: n = 1,000 / 10,000 and Bernstein order 2 / 8.
  - Dataset seeds 1 and 2.
  - The pairwise manifest.
  - Interaction controlled starts.
  - Memory limits.
  - Inner and outer counters.
- **Starts.** Many radius-1 starts were not run, because no feasible draw was found in
  100 attempts. The protocol permits recording this, and they are listed as n/r.
- **Second-order checks.** Only regular cases whose active rows are linear.
- **Hessian and basis.** Curvature uses the library Hessian, and the Bernstein evaluator
  is shared; the mathematics audit owns both.
- **R and other implementations.** R was compared only on the scaled `Coxph` fixture.
  The comparison across other implementations is solver against solver plus analytic
  problems; no external solver was used.
- **Inconclusive verdicts.** These stay inconclusive and are not converted into passes or
  defects.
- **Outcome counts.** They are deterministic, at `random_state=0`.

## Rerun

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src .venv/bin/python research/solver-correctness-audit/run_audit.py   # ~3 min
PYTHONPATH=src .venv/bin/python research/solver-correctness-audit/analytic_probes.py
PYTHONPATH=src:research/solver-correctness-audit .venv/bin/python research/solver-correctness-audit/scale_sweep.py
PYTHONPATH=src .venv/bin/python research/solver-correctness-audit/contract_probes.py
.venv/bin/python research/solver-correctness-audit/summarise.py
.venv/bin/python research/solver-correctness-audit/analyse.py
```

`run_audit.py --case SUBSTR --no-starts` reruns a subset. Only `run_audit.py` and the
scripts it calls patch `_restart_loop` and `_initial_theta` to observe attempts and
supply starts; they restore both after each fit.
