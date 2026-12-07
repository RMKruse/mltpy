# ADR 0008 — auglag active-set polish

**Date:** 2026-11-18

**Status:** Accepted

**Contract:** the [#177 decisions](https://github.com/RMKruse/mltpy/issues/177), as revised after the start-sensitivity measurement (#178), with acceptance replaced by the [remediation-plan amendment](https://github.com/RMKruse/mltpy/issues/177#issuecomment-6618235038) (package P9 of [the remediation plan](https://github.com/RMKruse/mltpy/issues/176#issuecomment-6618225674))

**Implementation:** [auglag: polish fits with active inequality or equality rows](https://github.com/RMKruse/mltpy/issues/177)

## Context

auglag stops at a KKT residual near its stall floor. Along weakly identified
directions, its θ can lie about 1e-5 (relative) from the constrained
minimiser, and where it lies depends on the start (#165, #178). The previous
polish ran trust-ncg after restart selection, and only on interior fits: no
equality row, and every inequality multiplier below 1e-6. So it skipped every
fit with an active monotonicity or support row, every `lower` / `upper` pin,
every `fixed_params` fit and every profile refit. Where it did run, trust-ncg
stopped at SciPy's default `gtol = 1e-4`. Two R-parity cases therefore matched
R only from some starts:

- the exponential shift/scale fit with β pinned (worst ratio 2.2 × CLAUDE.md's
  `rtol=1e-6, atol=1e-10`);
- the interior one-hot BoxCox interacting-scaling fit (worst ratio 1.06).

The prototype (`research/active-set-polish/`) measured the #177 method on the
whole suite and changed five of its rules on evidence.

## Decision

1. **Method.** Null-space Newton on the active set (Nocedal & Wright,
   *Numerical Optimization*, 2nd ed., §§15.3, 16.5, 18.1), in the private
   module `mltpy._polish`. Its docstring holds the full statement.
   - **Working set.** Every equality row, plus every inequality row within
     distance `s_i/‖∇s_i‖₂ ≤ 1e-6` of its boundary, violated rows included.
   - **Restoration.** Gauss-Newton corrections `θ ← θ − M_W⁺ r_W` until each
     working row holds to 4 ulps of its magnitude. Pins then hold exactly.
     If the rows cannot all be tight, the working set is inconsistent and the
     polish declines.
   - **Step.** `p = −Z H_r⁻¹ Zᵀ∇F`. `Z` is a basis of `null(M_W)` from an SVD
     with a rank cut, so dependent working rows are harmless (LICQ may fail).
     `H_r = Zᵀ(∇²F − Σ λ_i ∇²g_i)Z` adds curvature only from nonlinear rows,
     with bounded-least-squares multipliers. Its eigenvalues are replaced by
     `max(|w|, 1e-12·max|w|)`.
   - **Line search.** A first-order ratio test cuts the step at the first
     inactive row it would cross, and that row joins the working set.
     Backtracking requires the Armijo decrease. Below `F`'s round-off it
     requires instead a decrease of `‖Zᵀ∇F‖∞` (prototype finding 3).
   - **Stopping.** The loop settles when the next full Newton step is at most
     `1e-10·(1 + ‖θ‖∞)`, or when that step's whole predicted decrease is below
     `F`'s round-off and no backtrack reduces `‖Zᵀ∇F‖∞`. It does not stop on
     a gradient tolerance.
   - **Release.** Once settled, if the residual `∇F − M_Wᵀλ` with `λ ≥ 0`
     keeps a row-space part above `1e-8·‖∇F‖∞`, then `−r` is a feasible
     descent direction (Moreau decomposition). The working row that `−r`
     enters fastest is released, and each row at most once. This replaces
     "drop the most negative NNLS multiplier": an NNLS multiplier is never
     negative, and the minimum-norm multipliers the prototype used are not
     unique when LICQ fails.
2. **Scope.** Every auglag fit with `polish=True`, the default: shift fits,
   including the nonlinear scaled support rows and the increment-coordinate
   solves; interaction fits; pins; and profile refits. It replaces the
   trust-ncg polish. SLSQP and trust-constr keep their SLSQP refinement.
3. **Candidate.** Only a converged polish proposes a point. Converged means
   it settled and the multiplier signs hold. The point then competes under
   the restart ranking (P8): a better gate class wins and a worse one never
   does. Within one class, its original NLL may exceed auglag's by
   `W·(price + 1e-12)`, where `W` is the total weight. The price,
   `Σ_{i∈W₀∩W}|λ_i||c_i(θ₀)|`, is the first-order cost of moving auglag's
   working rows exactly onto their boundaries (prototype finding 1). Both
   terms are differences, so the rule does not depend on an objective
   constant (ADR 0006).
4. **No gradient tolerance (prototype finding 6, #177's open measurement).**
   The settle rule measures the distance to the minimiser through the
   curvature, so `1e-10` relative is the polish's stopping constant. It
   replaces the trust-ncg `gtol` the issue asked to measure. A start near the
   optimum is still stepped, and a gently sloping valley is not mistaken for
   a minimiser.
5. **Diagnostics.** On acceptance, the polish's multipliers are put in force
   and `auglag_reevaluate` scores the polished θ (#204's contract). The
   reported `kkt_residual`, `mu_ineq` and `lambda_eq` therefore describe the
   polished point. The raw status is kept, and the message names both stages.
6. **Errors.** A trial point outside the likelihood's domain
   (`InfeasibleParameterError`) halves the step. `InfeasibleParameterError`
   or `LinAlgError` from the polish itself keeps auglag's point. Nothing else
   is caught.

## Consequences

- **R parity independent of the start.** All six cases of
  `tests/test_optimizer_start_sensitivity.py` match R from every one of 11
  starts, and its strict xfails are removed. The worst ratio is 0.035, where
  before it was 2.2 (β pinned) and 1.06 (BoxCox).
  `test_fixed_beta_at_optimum_reproduces_fit` is back at `rtol=1e-6` on θ,
  with the pin exact. No R-parity tolerance was loosened.
- **Exact pins.** `fixed_params`, `lower` and `upper` hold to rounding,
  instead of to auglag's feasibility tolerance.
- **Status changes, both directions intended.**
  - A fit auglag left unverified can become verified. The default scaled
    Coxph fit goes from stationarity 2.4e-2 (rejected) to 7e-17 (verified).
    Its log-likelihood rises by 2.9e-4 and matches SLSQP and trust-constr to
    1e-10, 4.3e-7 above R's reference, which stopped short.
  - An auglag run whose inner solver failed can be verified after the polish;
    `raw_success` still reports the failure.
- **θ moves** by up to about 1e-5 along flat directions. The likelihood
  changes by no more than the feasibility price.
- **Search diagnostics** keep recording the pre-polish objective of each
  start.
- **Limitations.**
  - An inconsistent working set, where violated or near-active rows cannot
    all be tight (prototype finding 7), makes the polish decline rather than
    solve the inequality restoration. This happened once in 2,387 suite
    polishes. Restart selection no longer returns infeasible attempts, which
    were the motivating case.
  - Laplace kinks stop the line search, so no candidate is offered.
  - No second-order check is made.
  - Interaction fits use the finite-difference Hessian until P3 (#118); the
    polish still converges, but more slowly.
- **The truncated witness stays truthful.** Its only usable start lies in a
  valley with reduced curvature 8e-12 and gradient 7e-8. A gradient test at
  the gate's 1e-6 would accept points there. The Newton step never becomes
  negligible, so the polish reaches its iteration cap, offers nothing, and the
  fit stays unverified (ADR 0007).

## Evidence

Measured on `v0.6.0` with this change, using Python 3.13.13, NumPy 2.5.4 and
SciPy 1.18.1.

| Check | Result |
|---|---|
| Start sensitivity, 6 cases × 11 starts (worst ratio to R tolerance) | 0.003, 0.030, 0.000, 0.000, 0.000 (β pinned, was 2.2), 0.035 (BoxCox, was 1.06) |
| Suite: auglag polishes | 2,387; 2,377 converged; 0 errors; 2,171 accepted, which is every converged polish that moved θ; 206 left θ unchanged |
| Suite: reported KKT on accepted fits (median) | interior 5.3e-10 → 1.9e-16; constrained 1.5e-7 → 1.7e-16 |
| Suite: cost | 2.3 s in total; median 0.6 ms; max 136 ms (interaction FD Hessian, n = 1,000); median 2 iterations |
| #174 finding-6 fits (10) | all pass the 1e-8 primal gate; 8 verified, 2 inconclusive (204 active rows of rank 7) |
| Exponential shift fit, n = 10,000, all 10,000 support rows in the working set | 9 ms polish in a 1.1 s fit |
| ADR 0007 truncated cost designs, auglag default (K = 5), 6 designs | verdict and F unchanged on all six (2 verified, 3 unverified, 1 raises); no false pass |

Not converged in the suite: 4 Laplace-kink profile refits (line search),
1 inconsistent interaction working set, and the truncated witness (iteration
cap).

## Amendment (2026-11-21, [#237](https://github.com/RMKruse/mltpy/issues/237))

[ADR 0012](0012-trust-constr-barrier-polish.md) extends this polish to
trust-constr fits with observation-wise exponential support rows. There it
replaces the SLSQP refinement and runs inside each attempt. Decision 2's "SLSQP
and trust-constr keep their SLSQP refinement" no longer covers those fits.
The method, the candidate rule and its allowance are unchanged. As amended on
2026-12-01 (#238, ADR 0012's amendment), the polish runs first there and the
SLSQP refinement remains its fallback when the polish proposes no accepted
candidate. The candidate rule is one function, `_polish_competes`, for both
solvers. Since ADR 0012's Decision 6 (2026-12-07, #258), trust-constr fits
without support rows also get the polish, on the attempts the SLSQP
refinement does not refine.

## Amendment (2026-11-22, [#228](https://github.com/RMKruse/mltpy/issues/228))

Decided in question 4 of [Which test ends the restart loop, and what happens
when no attempt is usable?](https://github.com/RMKruse/mltpy/issues/217).

- **Per-attempt scope.** The polish runs inside every auglag attempt, as the
  SLSQP refinement already did, on every route Decision 2 lists. It no longer
  runs once after restart selection. Each attempt's candidate is its raw
  point or its accepted polish, under Decision 3 unchanged. The failure-retry
  stop test, the restart ranking, `CompetingSolutionsWarning` and the search
  records judge that candidate. An attempt that only its polish verifies
  therefore ends the failure retries. `raw_success`, `raw_status` and the
  message keep reporting the selected attempt's raw auglag status, and an
  accepted polish's message names both stages.
- **Search records hold the post-polish objective.** This replaces the
  consequence "Search diagnostics keep recording the pre-polish objective of
  each start".
- **Unusable raw points.** Polishing every attempt reaches raw points the
  gate cannot score, because their original NLL raises. Such a point ranks
  as unusable, as `_restart_loop` ranks it, so a usable converged polish
  replaces it under Decision 3. Before, `_accept_auglag_polish` kept the raw
  point in this case, which was unreachable while only the selected, usable
  point was polished. A nonfinite raw θ is not polished.

Budgets, gate thresholds, the polish method and the ranking are unchanged.
Evidence in `research/auglag-per-attempt-polish/`, `de56abe` against the
change:

- **Scaled Coxph default fit.** Verified at attempt 1 with no failure retry,
  where all three retries ran before. θ and the log-likelihood are unchanged
  (θ to 2e-15; −184.19616713373057).
- **Suite.** 2,636 auglag fits: 380 more polishes (2,767), costing 0.7 s in
  total, and 236 failure retries instead of 259. Of the 2,577 fits that do
  not vary from run to run, none gets a worse gate class or newly raises.
  Two improve, both on the ADR 0007 witness: at K = 1 it no longer raises,
  and at the K = 5 default it no longer returns unverified. Both now verify
  the shallow basin, F = −0.3026636776, the point SLSQP verifies from the
  package start. The other 60 changed selected points move by at most 2.3e-9.
- **ADR 0007 cost designs** (K = 5). The witness design and
  `truncated_shift_100` (which raised before) now verify without retries and
  run 24–33% faster. Designs whose candidates all stay unverified run 8–21%
  slower, because each of their 8 attempts is polished. The verified
  n = 10,000 designs run 2–5% slower. The n = 10,000 exponential shift fit
  pays 0.04 s more polish. No case gets a worse verdict.
- **R parity** holds at unchanged tolerances: all six start-sensitivity cases
  from all 11 starts, the β-pinned test at `rtol=1e-6`, and exact pins.

The truncated witness of the Consequences section, whose usable start lies in
a nearly flat valley, still offers no polish from that start. At the K = 5
default, other starts now verify the shallow basin.

## Amendment (2026-12-07, [#267](https://github.com/RMKruse/mltpy/issues/267)) — the ranking on Laplace kink fits

Decided with RMKruse. The restart ranking and the candidate rule
(`_candidate_rank`, `_polish_competes`) stay as they are on *Laplace kink
fits* (`GLOSSARY.md`): every `verified` candidate ranks above every finite,
feasible, unverified one, and F decides within a class. No code changes.

**Evidence** (`research/laplace-kink-ranking/`, at `16beb92`; #265's 154 kink
designs, all three solvers at library defaults, every ranked candidate logged).
This run is discovery evidence only.

- On 32 truncated kink fits (auglag 6, SLSQP 10, trust-constr 16), the
  returned point is `verified` while the same search held a feasible point
  5.7e-4 to 0.14 per unit weight lower. It never happens on the 105
  untruncated designs, scaled or not.
- Of the 30 lower points captured, 25 lie on the kink: 1–3 positive-weight
  exact rows within 1e-8 of `h = 0`. Every returned point is at least 0.32
  from it.
- The library calls 29 of the 32 lower points `rejected`:
  `laplace_differentiable` sees a kink only within summation roundoff, so a
  point at `|h| ≈ 1e-11` fails the smooth gate.

**Why not rank by F first.** On those 32 fits the ranking would return a point
the library calls `rejected` instead of a verified one. A kink point never ends
the failure retries, so the stop test would still run them all. The defect is
that a kink point has no first-order certificate. A nonsmooth (Clarke
stationarity) certificate would let such a point verify, and the unchanged
ranking would then compare it by F against the smooth verified point. That
certificate starts test-side, as ADR 0009 and 0011 did: [Can a
Clarke-stationarity certificate accept Laplace kink
points?](https://github.com/RMKruse/mltpy/issues/268). It also settles the
`rejected` label on near-kink points.

**Consequence.** Until then, a truncated kink fit can return a verified point
above a lower kink point it already found, on every solver, with no warning.
