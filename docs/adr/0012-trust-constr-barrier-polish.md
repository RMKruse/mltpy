# ADR 0012 — trust-constr initial barrier and active-set polish

**Date:** 2026-11-21

**Status:** Accepted

**Contract:** the resolution of [Should trust-constr get the active-set polish and an initial barrier independent of tol?](https://github.com/RMKruse/mltpy/issues/237), on the evidence of `research/trust-constr-support-polish/`

**Implementation:** [trust-constr barrier and active-set polish on support-row fits](https://github.com/RMKruse/mltpy/issues/238), [#256](https://github.com/RMKruse/mltpy/issues/256) (Decision 5), [#263](https://github.com/RMKruse/mltpy/issues/263) (Decision 6), [#280](https://github.com/RMKruse/mltpy/issues/280) (Decision 10)

## Context

[Sparse constraint Jacobians for trust-constr fits with exponential support rows](https://github.com/RMKruse/mltpy/issues/210)
needs trust-constr to return accepted points on the 36 frozen n = 10,000
exponential support-row cells. At `69b5901` it does so on 22. The other 14 have
two causes.

- **Barrier.** The exact-Hessian shift path set
  `initial_barrier_parameter = config.tol` (#166). SciPy's global `gtol` test
  measures the Lagrangian gradient with the barrier multipliers μ/sᵢ, not
  complementarity, so exact curvature can meet `gtol` at a barrier-biased
  point. The small barrier guarded against that. When `tol` was 1e-8, so was
  the barrier. The mean-weight acceptance fixes (`a7ef698`, #201) lowered `tol`
  to 1e-12, and the barrier followed unnoticed. SciPy starts every slack at
  `max(−1.5·c(x₀), 1)` rather than at the row's value, and its interior point
  keeps the slacks positive, not x feasible. With a negligible barrier nothing
  centres the slacks. From a strictly feasible start (smallest slack 0.25),
  trust-constr ends with status 4: θ₀ exceeds θ₁ by 0.053, outside the region
  where F is defined. With no restarts, `optimize` raises (3 cells).
- **No refinement.** Interaction trust-constr runs on BFGS with SciPy's
  default barrier (#204). It stops on `xtol` with support rows just off their
  boundary, with stationarity at τ = 1e-8 from 1.0e-5 to 0.33 (11 cells).
  trust-constr's SLSQP refinement is dense and is skipped above 1000 rows, and
  ADR 0008's active-set polish runs on auglag only.

No initial barrier certifies all 21 shift cells: small barriers lose
feasibility, and from 1e-2 up trust-constr stops on `gtol` at biased points.
An exact Hessian on interaction trust-constr, the rule planned for P3 (#118),
makes all 15 interaction cells raise at every barrier from 1e-12 to 0.1: the
Newton iterates leave the support.

## Decision

1. **Initial barrier.** Every trust-constr attempt that uses the exact
   objective Hessian starts with `initial_barrier_parameter = 1e-6` on F's
   scale, whatever `tol`. BFGS attempts keep SciPy's default: exponential
   interval censoring, interaction, and a start where the NLL is undefined.
   The value is empirical. It is the smallest tested barrier at which no
   frozen start loses feasibility. With the polish, 1e-6, 1e-4 and 1e-2 all
   certify the 21 shift cells, and 1e-6 is the most accurate of them.
   *Amended 2026-12-06: interaction designs without support rows, other than
   Laplace, use the exact Hessian and this barrier (Decision 5).*
2. **Polish scope.** trust-constr fits with observation-wise exponential
   support rows get ADR 0008's active-set polish. That covers shift linear
   rows, scaled nonlinear rows and interaction rows: the routes that use CSR
   Jacobians (#210). There the polish replaces the SLSQP refinement. Every
   other trust-constr fit keeps the SLSQP refinement. *Amended
   2026-12-01: the polish runs first, and the SLSQP refinement remains its
   fallback (see the amendment below). Amended 2026-12-07 (Decision 6):
   fits without support rows get the polish on the attempts the SLSQP
   refinement does not refine. Decided 2026-12-07 (Decision 8): SLSQP-solver
   fits get no polish.*
3. **Placement and trigger.** The polish runs inside each attempt, before the
   restart stop test, on every attempt whose returned point is a usable
   candidate, whatever its raw status. Only a converged polish proposes a
   candidate. It competes under the restart ranking with ADR 0008's allowance
   `W·(price + 1e-12)` (Decision 3 there).
4. **Interaction Hessian.** On designs with exponential support rows,
   interaction trust-constr keeps BFGS, also after P3. The analytic Hessian
   serves the polish and `vcov()`. For interaction fits without support rows,
   P3 decides from its own measurement. *Decided 2026-12-06 in Decision 5:
   the exact Hessian, except on Laplace.*

## Consequences

- `tol` no longer moves trust-constr's initial barrier. An exact-Hessian fit
  can stop at a slightly different point. On support-row fits the polish
  then moves θ, by at most 1.4e-6 on the interaction cells.
- ADR 0008 Decision 2 is amended: on trust-constr fits with exponential
  support rows the active-set polish runs first, and the SLSQP refinement
  runs only as its fallback (as amended below).
- The [#185 resource contract](https://github.com/RMKruse/mltpy/issues/185#issuecomment-6616292601)
  no longer holds for the initial barrier ("every other trust-constr fit keeps
  today's options"). Routing and constraint representation are unchanged.
- An attempt that ends infeasible is still not a usable candidate, and the
  polish cannot evaluate F there. The barrier, not the polish, prevents that
  outcome.
- The interaction polish uses the finite-difference Hessian until P3. *(Since
  #118 it uses the closed form.)*
- **Limitations.**
  - The evidence covers the 36 frozen cells and the suite. The polish was
    not measured on trust-constr fits without support rows, and widening it
    is a separate question. *(Settled by Decision 6, #258.)*
  - The barrier value has no derivation behind it. A design whose feasible
    starts still lose feasibility at 1e-6 would need a new measurement.
  - R has no trust-constr path, so there is no R reference for either
    rule.

## Evidence

`research/trust-constr-support-polish/` at base `69b5901`, using Python
3.13.13, NumPy 2.5.4 and SciPy 1.18.1. "Polish" applies `active_set_polish` to
the returned point. Counts are of `accept` in `tests/_solver_checker.py`
(accepted / not accepted / raising).

| Shift initial barrier | trust-constr alone | then polish |
|---|---|---|
| 1e-12 (today's `tol`) | 18 / 0 / 3 | 18 / 0 / 3 |
| 1e-10 | 18 / 0 / 3 | 18 / 0 / 3 |
| 1e-8 | 18 / 3 / 0 | 20 / 1 / 0 |
| 1e-6 | 20 / 1 / 0 | 21 / 0 / 0 |
| 1e-4 | 20 / 1 / 0 | 21 / 0 / 0 |
| 1e-2 | 15 / 6 / 0 | 21 / 0 / 0 |
| 1e-1 (SciPy default) | 3 / 18 / 0 | 20 / 1 / 0 |

| Interaction | Result |
|---|---|
| BFGS, default barrier | 4 / 11 / 0 |
| BFGS, default barrier, then polish | 15 / 0 / 0; 2–6 iterations, \|Δθ\| ≤ 1.4e-6, F lower every time |
| Exact Hessian, barrier 1e-12, 1e-8, 1e-4 or 1e-1 | 0 / 0 / 15, all status 4 |

Full suite at `69b5901` with only the initial barrier fixed at 1e-6, no
polish: 5,747 passed, 36 skipped, and 16 failed. The failures are exactly the
`test_constraint_routing` cases that assert `barrier = tol`. At 1e-4 one
search-budget test fails as well.

## Amendment (2026-12-01, [#238](https://github.com/RMKruse/mltpy/issues/238))

Decided with RMKruse while implementing this ADR. Decision 2's "the polish
replaces the SLSQP refinement" was measured only on the frozen cells, which
have at least 10,000 rows, and the SLSQP refinement never runs above 1000
rows. On smaller support-row fits it did run, and replacing it regressed them.
trust-constr can stop on `xtol` with every support row 1e-4 to 1e-3 off its
boundary. No row is then within the polish's 1e-6 working-set distance, and
the local Newton polish stalls on its line search or iteration cap. On the
#174 finding-5 interaction case its working set is inconsistent, as it is for
auglag there. A fresh SLSQP solve converges in both situations.

- **Decision 2, amended.** On trust-constr fits with observation-wise
  exponential support rows the active-set polish runs first. When it proposes
  no accepted candidate (it is not run, does not converge, fails numerically
  or loses the ranking), the attempt gets the unchanged SLSQP refinement: on
  a raw success, within the remaining `max_iter` budget, up to 1000 rows. Every
  other trust-constr fit keeps the SLSQP refinement alone, as before.
- Decisions 1, 3 and 4 are unchanged. Above 1000 rows, the case the evidence
  above covers, the rule is the polish alone, as first decided.

Evidence in `research/trust-constr-barrier-polish/` (`probe.py`,
`results.json`): Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1. The four rules
were emulated on the committed code; `base` is the parent commit `697f08f`.
The 96 exponential interaction designs have n = 200, 500 and 1000, y-order 3
and 4, four offsets and four data seeds. Counts are of `accept` in
`tests/_solver_checker.py`, accepted out of 32 at n = 200 / 500 / 1000.

| Rule | 1 attempt | default retries | #174 case: ll vs SLSQP (rel.) | #238 witness raises (8 seeds) |
|---|---|---|---|---|
| base (barrier = `tol`, refinement only) | 32 / 32 / 12 | 32 / 32 / 23 | −2.6e-13 | 2, 3, 8 |
| polish replaces refinement | 29 / 25 / 27 | 32 / 31 / 32 | −1.4e-9 | 0, 0, 0 |
| **polish, refinement as fallback** | **32 / 32 / 27** | **32 / 32 / 32** | **−2.6e-13** | **0, 0, 0** |
| refinement, then polish | 32 / 32 / 27 | 32 / 32 / 32 | −2.6e-13 | 0, 0, 0 |
| refinement ≤ 1000 rows, polish above | 32 / 32 / 27 | 32 / 32 / 32 | −2.6e-13 | 0, 0, 0 |

The last three rules tie on this evidence. The fallback was chosen as the
smallest change to the decision: the polish stays primary on every usable
attempt, whatever its raw status (Decision 3), and a small fit is never left
worse than the refinement alone would leave it. On the #238 comment's
all-active shift witnesses (n = 50, 200 and 1000; unscaled and scaled, offset
0.2 or 0), every rule but the base fits from one attempt, with a
log-likelihood within 1e-15 per observation of auglag's. The base raises on
all of them. Which individual interaction design is accepted is
sensitive to last-bit changes in its data, so only the counts carry weight.

On the final code, `research/convex-kkt-certificate/replay.py` accepts all
36 frozen cells (`replay.json`: 36 convex-certified, strict verdict
`inconclusive` on rank), against 22 certified, 11 not certified and 3 raising
before. The full suite passes with no tolerance changed.

## Amendment (2026-12-06, [#255](https://github.com/RMKruse/mltpy/issues/255)) — the closed-form Hessian on interaction fits without support rows

Decided with RMKruse on 2026-12-06. Decision 4 left this call to P3's "own
measurement". [#118](https://github.com/RMKruse/mltpy/issues/118) landed the
closed-form `_hessian_interaction` (`bc04384`) but did not measure the route,
so every interaction trust-constr fit still ran on BFGS with SciPy's default
barrier.

5. **Interaction fits without support rows use the exact Hessian, except on
   Laplace.** A trust-constr attempt on an interaction design with no
   exponential support rows and a base other than Laplace passes the
   closed-form Hessian on F's mean-weight scale (the callable the polish
   uses) and starts at `initial_barrier_parameter = 1e-6` (Decision 1). As
   on the shift path, an attempt whose start NLL is undefined keeps BFGS.
   Laplace interaction fits keep BFGS and SciPy's default barrier.
   Support-row designs keep BFGS (Decision 4, unchanged). Decision 1's list
   of BFGS attempts becomes: exponential interval censoring, interaction
   designs with support rows, Laplace interaction designs, and a start where
   the NLL is undefined. Decisions 2 and 3 are unchanged: these fits keep the
   SLSQP refinement and get no active-set polish.

**Evidence** (`research/interaction-trust-constr-hessian/`, at `bc04384`).
The measurement covers 192 configurations: the #139 and #148 interaction cells
(3×1 to 6×3 Bernstein, n = 250 to 10,000), every base the path accepts without
support rows, unscaled and scaled, unweighted and weighted. Each was fitted by
trust-constr on BFGS, by trust-constr on the exact Hessian, and by auglag, and
each fit was judged by the library gate and by `accept` in
`tests/_solver_checker.py`.

| | BFGS | Hessian |
|---|---|---|
| Smooth bases (160): verified, checker-accepted | 158 | 159 |
| Worst verified F above the best of the three routes | 1.8e-10 | 1.7e-10 |
| Status-4 exits, raises | 0, 0 | 0, 0 |
| Median time, 6×3 at n = 2000 / 10,000 (s) | 0.21 / 0.52 | 0.055 / 0.34 |
| Laplace (32): F more than 1e-6 above the lowest of the three routes | 13 | 27 |
| Laplace: median, worst F gap | 2.1e-8, 3.7e-3 | 1.9e-3, 2.1e-2 |

- On the smooth bases (normal, logistic, min- and max-extreme-value, Cauchy)
  the routes agree on every verdict but one. On the 6×3, n = 10,000
  max-extreme-value fit, BFGS hits `maxiter` on all four attempts and is
  rejected; the Hessian route verifies at auglag's F on its first attempt.
  Where both verify, F differs by at most 1.4e-10. Both routes are rejected
  on the 4×2, n = 1000 max-extreme-value fit, where auglag verifies.
- The Hessian route is faster in every smooth cell, by a median factor of
  1.9 to 3.5.
- Above 1000 rows, where the SLSQP refinement does not run, the active-set
  polish from the returned point lowers F by at most 1.7e-10 (BFGS: 4.3e-10).
  Neither route ends materially barrier-biased.
- Laplace: no route verifies, auglag included, because the MLE lies on h = 0
  kinks (#205). The closed form takes ψ' = 0 there (ADR 0003, #118). That is
  right for inference at a smooth point, but it leaves Newton's model with no
  curvature in h, and the route lands at a clearly worse F.
- R parity: on all 9 interaction fixtures both routes pass the fixture tests'
  tolerances, and their θ differ by at most 9.1e-7. The Hessian route needs
  29–64 trust-constr iterations against BFGS's 79–134.
- Suite with the change: only the four `test_constraint_routing` cases that
  assert `hess is None` on normal-link interaction fail. Every other library
  and checker verdict is unchanged.

**Consequences.** Smooth-base interaction trust-constr fits can stop at a
slightly different point, within 1.4e-10 in F on the evidence. The routing
test's interaction expectation changes for non-exponential links. The shift
path still passes its exact Hessian to Laplace fits. Whether that route has
the same weakness was not measured here.

**Implementation:** [Interaction trust-constr fits without support rows use the closed-form Hessian (Laplace keeps BFGS)](https://github.com/RMKruse/mltpy/issues/256).

**Implementation record (2026-12-07, [#256](https://github.com/RMKruse/mltpy/issues/256)).**
Decision 5 is implemented in `_interaction_scipy` (`4222c23`), as measured in
`candidate.patch`. `_optimize_interaction` passes `exact_hessian = dist.name
!= "laplace"`. With it, a trust-constr fit without support rows passes
`polish_problem.hess` and `_TRUST_CONSTR_BARRIER`. An attempt whose start NLL
raises `InfeasibleParameterError` gets `hess=None` and fresh
`_scipy_options`, as on the shift path.

- **Rerun** (`research/interaction-trust-constr-hessian/`,
  `measure.py --routes library`, `compare_library.py`). All 192
  configurations are bit-identical to the measurement: smooth bases to the
  Hessian route and Laplace to BFGS. Every smooth trust-constr attempt
  received the Hessian and no Laplace attempt did. 159 of 160 smooth fits
  verify, the worst verified F is 1.7e-10 above the best of all routes, and
  nothing raises or ends with status 4.
- **Tests.** `test_constraint_routing` checks the interaction Hessian against
  a central difference of the objective's gradient. Two new routing cases keep
  Laplace and an undefined start (minimum extreme value, offset 800) on BFGS
  with SciPy's default options. `test_optimizer_interaction_trust_constr.py`
  verifies all five smooth bases, unscaled and scaled, unweighted and weighted
  with zero weights, at auglag's log-likelihood to `rtol=1e-10`. The
  interaction R-parity tests on all nine fixtures now also run on
  trust-constr, with no tolerance changed.
- **Suite verdicts.** Checker verdicts are unchanged. Library verdicts move
  only in the four routing stubs and in one intermediate gate call of the new
  `test_fitted_vcov_matches_r[normal-trust-constr]` case. That call, on the
  raw trust-constr point before the SLSQP refinement, was `inconclusive` on
  BFGS and is `verified` on the Hessian route. The fit's final verdict is
  `verified` on both.

## Amendment (2026-12-07, [#258](https://github.com/RMKruse/mltpy/issues/258)) — the polish where the SLSQP refinement does not run

Decided with RMKruse on 2026-12-07. Decision 2 left trust-constr fits without
support rows with the SLSQP refinement alone. The refinement runs only on a raw
success with `max_iter` budget left and at most 1000 constraint rows. An
attempt that stops on `maxiter` is never refined. On #255's 4×2, n = 1000
max-extreme-value interaction fit, all four attempts stopped that way and the
fit was reported `rejected`, while a converged polish from the same point
verified at auglag's F.

6. **Fits without support rows get the polish where the refinement does not
   run.** On a trust-constr fit without observation-wise exponential support
   rows, shift or interaction, the active-set polish runs on an attempt
   exactly when the SLSQP refinement would not refine it: a raw failure, no
   `max_iter` budget left, or more than 1000 constraint rows. Placement,
   trigger on usable points and candidate rule are Decision 3's. When the
   polish proposes no accepted candidate, the attempt's raw point stands, as
   before. An attempt the refinement does refine is not polished. Laplace fits
   follow the same rule. Support-row fits keep Decision 2 as amended on
   2026-12-01: polish first, refinement as fallback.

**Evidence** (`research/trust-constr-polish-widening/`, at `43862f2`).

- **Criteria.** The adoption criteria were pre-registered with RMKruse:
  - no fit leaves `verified` or `accept`;
  - no verified F worse by more than 1e-4 per unit weight;
  - R parity;
  - a median cost of at most 1.5× per cell.
- **Corpora.** #180's 302 shift designs, #255's 192 interaction
  configurations, the witness under 8 data seeds, and the full test suite
  with verdict logging.
- **Rule (a)** extends Decision 2 as amended to every trust-constr fit:
  polish first everywhere.
  - It moves no verdict but the witness's.
  - It improves F by at most 6.9e-10.
  - It fails the cost criterion on shift fits at n = 10⁴: median ×1.80 to
    ×2.07 on logistic, exponential, max-extreme-value and Laplace.
  - Cause: without support rows the refinement runs on every successful
    attempt, whatever n, and already finishes the point. The polish there is
    pure overhead.
- **Rule (c)**, this decision, passes every criterion.
  - The witness moves from `rejected` (F 1.4071466779539) to `verified` and
    checker-accepted at auglag's F (1.4071466772616), in 0.67 s instead of
    2.64 s, because the failure retries end.
  - Every other fit of the 302 + 192 + 8 is bit-identical to the base, in θ,
    F and both verdicts.
  - The suite passes (7,071 tests) with every library and checker verdict
    unchanged.
  - No cell is slower than ×1.06.

**Consequences.**

- A trust-constr attempt without support rows that ends on a raw failure can
  now return a polished point, with `converged=True` where the gate verifies
  it.
- Successful attempts are unaffected, so the change is invisible on every
  fit that verified before.
- ADR 0008 Decision 2's list of polished trust-constr fits widens
  accordingly.
- SLSQP-solver attempts the refinement skips have the same gap. Whether they
  get the polish is [Should SLSQP attempts the refinement skips get the
  active-set polish?](https://github.com/RMKruse/mltpy/issues/264).

**Implementation:** [trust-constr fits without support rows get the active-set polish where the SLSQP refinement does not run](https://github.com/RMKruse/mltpy/issues/263).

**Implementation record (2026-12-07, [#263](https://github.com/RMKruse/mltpy/issues/263)).**
Decision 6 is implemented as measured in `rule_c.patch`.

- **Code.**
  - `_refinement_skips(result, constraints, config)` is the SLSQP
    refinement's skip rule: `polish` off, a raw failure, no `max_iter`
    budget left, or more than 1000 constraint rows. `_scipy_polish` and
    both polish triggers use it, so they cannot drift apart.
  - `_optimize_scipy` builds the polish problem for every trust-constr fit.
    `_run` polishes an attempt when it has support rows (`sparse_jacobian`)
    or when `_refinement_skips` holds. `run` in `_interaction_scipy` follows
    the same rule.
  - Everything else is unchanged: SLSQP-solver fits, auglag, support-row
    fits, the barrier and Hessian routing, restarts, the gate and the
    ranking.
- **Rerun** (`research/trust-constr-polish-widening/`, at `c2b711d` plus
  this change, `rerun_compare.py`).
  - The corpus (302 designs), the grid (192 configurations) and the witness
    (8 seeds) reproduce `results/*_rule_c.jsonl` in every recorded field but
    wall-clock time: θ, F, the library verdict, per-attempt events and the
    checker record.
  - For the 6 contract probes, the traceback is compared from its innermost
    library frame, because each tree sat in a different directory.
  - `results/rerun_*_impl.txt`.
- **Tests.**
  - The witness (seed 20261031) verifies on trust-constr at `random_state=0`,
    checker-accepted, at auglag's log-likelihood to `rtol=1e-10`
    (`test_maxiter_attempts_are_polished_to_auglag_likelihood`). On the
    parent commit it is `rejected`.
  - `test_polish_runs_where_the_refinement_does_not` covers every SciPy
    routing design: normal, Laplace and exponential; both solvers; a
    successful, `maxiter` or budget-exhausted attempt; and an accepted or
    declined polish. 92 of its 360 cases fail on the parent, exactly the
    trust-constr cases without support rows on a skipped attempt.
  - `test_refinement_skips_above_1000_rows` pins the row cap.
- **Suite verdicts** (`suite_verdicts.py`, parent against change):
  - 7,511 passed and 36 skipped, with no R-parity tolerance changed. On the
    parent, exactly the 94 new tests fail.
  - Apart from the new witness test, no library or checker verdict moves.
    The two Hypothesis tests whose example counts differ stay all
    `verified`.
  - `results/suite_*_impl*.txt`.

## Amendment (2026-12-07, [#259](https://github.com/RMKruse/mltpy/issues/259)) — Laplace shift fits keep the exact Hessian

Decided with RMKruse on 2026-12-07. Decision 5 put Laplace interaction fits on
BFGS, because the closed form's ψ' = 0 leaves Newton's model with no curvature
in h. The shift path also takes ψ' = 0 for Laplace and still passed its exact
Hessian, unmeasured.

7. **Laplace shift fits keep the exact Hessian and the 1e-6 barrier.** No
   code changes. Decision 1's list of BFGS attempts is unchanged.

**Evidence** (`research/laplace-shift-trust-constr-hessian/`, at `19bea8e`).

- **Pre-registration** (on the ticket, before any measurement):
  - Routes: the exact Hessian at 1e-6 against BFGS at SciPy's default barrier
    (Decision 5's rule), with auglag and SLSQP as F references.
  - One rule for every Laplace shift fit, with the burden on the change.
  - Criteria:
    1. no fit leaves `verified` or `accept`;
    2. on fits with exact rows, BFGS is more than 1e-6 above the best route in
       fewer designs than the Hessian, with a median gap no larger;
    3. no F worse than the Hessian's by more than 1e-4 per unit weight;
    4. a median cost of at most 1.5× per cell;
    5. R parity.
- **Corpus.** 183 designs: 156 well-specified grid designs (five censoring
  types, n up to 10⁴, orders 2–8, scaled, weighted, truncated, 3 seeds) and
  the 27 Laplace shift designs of #180.
- **BFGS fails criteria 1, 3 and 4.** It passes 2 and 5.
  - Criterion 1: 4 designs. On 2, the Hessian verifies a point 0.07–0.08 above
    the best F while BFGS ends lower on the kink. On the other 2 (#180's
    `features_11`), BFGS ends 0.008 and 0.02 above the best F.
  - Criterion 3: 6 designs. They are those 2, `features_10_s0` (5.6e-4) and 3
    truncated designs where the Hessian stops, unverified, in a separate basin
    0.026–0.036 below the point BFGS verifies.
  - Criterion 4: 18 of 61 cells. 13 are censored-only cells where the Hessian
    takes 0.01–0.11 s.
- **The strata split starkly.**
  - On the 63 censored-only designs the routes are equivalent: no design ends
    more than 1e-6 above the best route, and 62 against 63 verify.
  - On the 120 Laplace kink fits the Hessian is the weakest route:
    - it ends more than 1e-6 above the best route on 88 (median 3e-3, worst
      2.2 per unit weight), against 19 for BFGS (median 1.7e-9, worst 0.04);
    - it stops on `maxiter` in 359 of 510 attempts;
    - on the 15 R cells it is up to 0.155 worse than mlt 1.8.4, while BFGS is
      within 3e-6 of R.
- **Pre-registered consequence.** Under the pre-registration such a split is
  not an outcome of this decision but a follow-up.

**Consequences.** Laplace kink fits on shift-path trust-constr keep a route
that often stops far above the best reachable F. Laplace kink fits cannot
verify on the kink, so nothing in the library flags this. Whether they move
to BFGS is [Should Laplace kink fits on shift-path trust-constr use
BFGS?](https://github.com/RMKruse/mltpy/issues/265). auglag, the default
solver, is not affected.

## Amendment (2026-12-07, [#264](https://github.com/RMKruse/mltpy/issues/264)) — SLSQP attempts the refinement skips stay unpolished

Decided with RMKruse on 2026-12-07. Decision 6 left the same gap on the SLSQP
solver: an SLSQP attempt the SLSQP refinement skips (a raw failure, no
`max_iter` budget left, more than 1000 constraint rows) is neither refined nor
polished.

8. **SLSQP keeps the SLSQP refinement alone.** No code changes. The measured
   rule, Decision 6's `_refinement_skips` trigger on every SLSQP fit (shift
   and interaction, Laplace and support rows included), passed every
   pre-registered criterion. It has no witness, though: no fit outside tests
   that starve SLSQP on purpose changes verdict, so nothing is built. An SLSQP
   fit left unverified because of an attempt the refinement skipped would
   reopen the question.

**Evidence** (`research/slsqp-polish-gap/`, at `bcd638b`).

- **Criteria.** The same four as Decision 6, pre-registered with RMKruse. The
  corpora: #180's 302 shift designs, #255's 192 interaction configurations,
  #255's witness design under 8 data seeds, and the full suite with verdict
  logging.
- **No losses, no gains.**
  - No fit leaves `verified` or `accept` anywhere, and checker verdicts in the
    suite are identical.
  - 287 corpus fits, all 192 grid fits and all 8 witness seeds are
    bit-identical. The 15 support-row fits with n ≥ 1000 are better by at most
    2.1e-13 per unit weight: there the polish ran on 39 attempts and was
    accepted on 36.
  - SLSQP verifies the witness on all 8 seeds already: it has no `maxiter`
    gap there.
  - At `bcd638b`, SLSQP has 5 raw-failure attempts in 669 on the corpus, and
    every one of those fits verifies through another attempt. The 16 raw-failure rejected
    fits the ticket cited came from the #180 campaign on older code.
- **Cost.** The worst cell is ×1.25 (shift exponential support rows,
  n = 1000), and no fit is over 1.5×.
- **Suite.** R parity holds. 126 tests fail, all by design: 120 `slsqp`
  cases of `test_polish_runs_where_the_refinement_does_not`, which assert
  today's routing, and 6 tests that pin SLSQP with `max_iter=1` or `2` so a
  fit stays unconverged. The polish does not count against `max_iter`, so it
  rescued those attempts to `verified`.

**Consequences.** trust-constr and SLSQP differ on skipped attempts: only
trust-constr polishes them. On SLSQP, `max_iter` still starves a fit, which
the suite's non-convergence tests rely on. The SLSQP refinement's skip rule
stays `_refinement_skips`, shared with trust-constr's polish trigger.

## Amendment (2026-12-07, [#265](https://github.com/RMKruse/mltpy/issues/265)) — Laplace kink fits keep the exact Hessian

Decided with RMKruse on 2026-12-07. Decision 7's measurement split by stratum.
The censored-only fits were equivalent on both routes. On the *Laplace kink
fits* (`GLOSSARY.md`), the Hessian route was the weakest of four. This
follow-up asked whether kink fits alone should move to BFGS.

9. **Laplace kink fits keep the exact Hessian and the 1e-6 barrier.** No code
   changes. Decision 1's list of BFGS attempts is unchanged. The rule that
   would move every kink fit to BFGS with SciPy's default barrier failed its
   pre-registered criteria on a fresh holdout.

**Evidence** (`research/laplace-kink-trust-constr-bfgs/`, at `bc5d2dd`).

- **Discovery.** In Decision 7's records, BFGS was never more than 1e-4 worse
  than the Hessian on the 105 untruncated kink designs, and moved no verdict.
  All eight designs behind Decision 7's failed criteria 1 and 3 are truncated:
  truncation makes F nonconvex, so the route mostly decided which basin a fit
  landed in. The split was found by looking at the data, so the criteria were
  pre-registered and judged on new data.
- **Pre-registration** (on the ticket, before the holdout ran):
  - Untruncated kink fits keep Decision 7's per-design criteria 1–3.
  - Truncated kink fits are judged in aggregate. BFGS must have:
    - no more designs above the best route;
    - a median gap and a worst gap no larger;
    - no more designs where it is more than 1e-4 worse than the Hessian than
      the other way;
    - a net `verified` count no lower.
  - Cost is judged in aggregate: a median per-cell ratio of at most 1.5, and a
    total time no larger.
  - R parity.
  - Outcomes: a failure on untruncated fits keeps the Hessian.
- **Holdout.** 154 kink designs:
  - 90 untruncated grid designs on new seeds;
  - 40 left-truncated designs on new seeds;
  - #180's 24 Laplace kink designs.

  The library refuses scaling together with truncation. Before any result was
  examined, the 20 scaled truncated designs were replaced by unscaled seeds.
- **Untruncated (105) fails criterion 3.**
  - BFGS is more than 1e-4 worse than the Hessian on 3 designs, all n = 100
    and censored, by 3.1e-4 to 3e-3. Every route is `rejected` there.
  - Criteria 1 and 2 pass. BFGS ends above the best route on 15 designs,
    against 81 for the Hessian (median gap 1.8e-9 against 4.6e-3, worst 3e-3
    against 1.7). The Hessian is more than 1e-4 worse on 76.
- **Truncated (49) fails the `verified` count.**
  - `verified` falls from 18 to 13: 13 designs leave it and 8 gain it.
  - On 10 of the 13 losses, the Hessian's verified point is 0.053–0.14 above
    the best route, and BFGS ends lower, on the kink. Only `features_11` seeds
    0 and 1 are clean losses, at 0.0076 and 0.02.
  - The four F criteria pass. BFGS ends above the best route on 16 designs
    against 29, with a median gap of 8e-11 against 1.2e-3 and a worst gap of
    0.065 against 0.14. It is more than 1e-4 worse on 10 designs, the Hessian
    on 21.
- **Cost and R parity pass.**
  - The median per-cell ratio is 0.59, and the totals are 204 s against 334 s.
  - All 13 `SingularHessianFollowsR` tests pass.
  - On the 15 R cells, BFGS is within 4.1e-7 of mlt 1.8.4, and the Hessian up
    to 0.12 worse.

**Consequences.**
- Laplace kink fits on shift-path trust-constr keep a route that often stops
  above the best reachable F: by more than 1e-6 on 110 of the 154 holdout
  designs, and by up to 1.7 per unit weight.
- Kink fits can't verify on the kink, so the library flags none of this.
  auglag, the default solver, is not affected.
- Most of the `verified` count that decided the truncated stratum belongs to
  points above the best route, while the better optimum sits on the kink. The
  restart ranking prefers such points in the same way. That is
  [Should restart ranking on Laplace kink fits compare F before
  verification?](https://github.com/RMKruse/mltpy/issues/267), which this
  decision does not settle.

## Amendment (2026-12-10, [#280](https://github.com/RMKruse/mltpy/issues/280)) — a caller's warm start competes

SciPy starts trust-constr's slacks at `max(−1.5·c, 1)`. At a start with active
rows (`c = 0`) the barrier problem is infeasible by 1 per active row, and the
iterate travels several units to restore it. On a likelihood with several
maxima it can then converge in another one. Profile refits start from θ̂, which
usually has tied rows; pinned at θ̂ itself they ended up to 11.8 nats below ℓ̂
on truncated Laplace fits.

10. **The caller's start competes with attempt 0's point.** With a caller's
    `theta_start` (profile refits only), the start is polished on its active
    set as Decision 3 and ADR 0008 do, kink-aware on a Laplace kink fit. It
    replaces trust-constr's point when it is in a better certificate class, or
    in the same class with an original NLL lower by more than 1e-8 per unit
    weight. The raw status stays trust-constr's. With `polish=False` the
    unpolished start competes. Package starts, exploration starts and failure
    retries are unchanged, and so are auglag and SLSQP.

The margin keeps refits that stay in their basin bit for bit: on untruncated
fits trust-constr agrees with the start's basin to 5e-11 nats at n = 100, and
the losses start at 5e-3. Within the search, a verified warm start also ends
the failure retries.

Changing SciPy's slack start was rejected: it is a line in a private function.
So were a smaller trust radius, which does not stop the loss, and running
every refit on auglag, which overrides the user's solver.

Evidence: `research/profile-basin-jump/` (`mechanism.py`, `scope.py`) and
ADR 0019.
