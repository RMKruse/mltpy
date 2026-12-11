# ADR 0008 — auglag active-set polish

**Date:** 2026-11-18

**Status:** Accepted

**Contract:** the [#177 decisions](https://github.com/RMKruse/mltpy/issues/177), as revised after the start-sensitivity measurement (#178), with acceptance replaced by the [remediation-plan amendment](https://github.com/RMKruse/mltpy/issues/177#issuecomment-6618235038) (package P9 of [the remediation plan](https://github.com/RMKruse/mltpy/issues/176#issuecomment-6618225674))

**Implementation:** [auglag: polish fits with active inequality or equality rows](https://github.com/RMKruse/mltpy/issues/177), [#228](https://github.com/RMKruse/mltpy/issues/228) (polish inside each attempt), [#274](https://github.com/RMKruse/mltpy/issues/274) (kink rows on Laplace fits)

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
  start. *(Superseded by the #228 amendment: they record the attempt's
  candidate, after the polish.)*
- **Limitations.**
  - An inconsistent working set, where violated or near-active rows cannot
    all be tight (prototype finding 7), makes the polish decline rather than
    solve the inequality restoration. This happened once in 2,387 suite
    polishes. Restart selection no longer returns infeasible attempts, which
    were the motivating case.
  - Laplace kinks stop the line search, so no candidate is offered.
    *(Superseded by the #273 amendment: kink rows enter the working set.)*
  - No second-order check is made.
  - Interaction fits use the finite-difference Hessian until P3 (#118); the
    polish still converges, but more slowly. *(Since #118 they use the closed
    form.)*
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
(Resolved on 2026-12-10: the library gate issues the kink certificate, [ADR
0018](0018-kink-certificate-library-gate.md), and the ranking is unchanged.)

## Amendment (2026-12-08, [#273](https://github.com/RMKruse/mltpy/issues/273)) — kink rows in the active-set polish

Decided with RMKruse; adoption waits on the pre-registered holdout below. On a
*Laplace kink fit* (`GLOSSARY.md`), the active-set polish also holds *kink
rows* at `h = 0`, so a point that stops short of the kink is moved onto it.

**Evidence** (`research/kink-certificate/results/holdout_*.jsonl`, #271's 118
designs × 3 solvers at `fa10eee` plus #271). This run is discovery evidence
only. The gap is per unit weight, against the lowest F any solver reached on
the design.

- Most kink fits verify nothing, so the ranking returns the lowest unverified
  candidate. 113 such returns lie 1e-9 to 1e-4 above the best (auglag 92,
  SLSQP 8, trust-constr 13), and 41 more than 1e-4 (SLSQP 2, trust-constr 39).
- The kink certificate's power is low for the same reason. The points stop
  short of the vertex: a further row sits at `|h|` from 1.1e-6 to 1.1e-5 on
  convex points that tie the best F, and at 7.6e-6 to 1.2e-4 on trust-constr
  (#267).
- Today's polish sees F with its `|h|` terms, and at a kink the KKT test
  rarely passes, so it mostly proposes nothing.
- All 41 verified returns of truncated kink fits lie more than 1e-4 above the
  best. No polish changes them: a kink point is never `verified`, and the
  ranking puts verified first (amendment of 2026-12-07). That question is
  library adoption of the kink certificate, which stays in the umbrella's fog
  until the power is re-measured after this polish.

**Decision.**

1. **Kink rows.** On a Laplace kink fit, the working set `W` may hold kink
   rows, movable positive-weight exact rows held at `hᵢ(θ) = 0`. On that
   manifold the `|h|` terms of `W`'s kink rows vanish, so the Newton model is
   the smooth part `F_smooth` (ADR 0017, Decision 5). Each kink row's
   multiplier is boxed, `|λᵢ| ≤ wᵢ/W` on F's mean-weight scale, in place of
   `λ ≥ 0`. A row whose fitted multiplier leaves its box is released by the
   existing Moreau step. A settled point then meets the kink certificate's
   condition, `∇F_smooth = Σ sᵢ (wᵢ/W) ∇hᵢ + Mᵀλ` with `|sᵢ| ≤ 1`.
2. **Entry.** The starting `W` holds the kink rows within the polish's
   normalised distance, `|hᵢ| / ‖∇hᵢ‖ ≤ 1e-6`. The ratio test treats a kink
   as a boundary: a step that would cross `hᵢ = 0` on any exact row is cut
   there, and that row joins `W`. Pinned-constant rows are not kink rows.
3. **Designs.** Shift, interaction and scaled shift. On scaled designs the
   kink rows are nonlinear in γ, so restoration and `∇²L` use
   `Σ λᵢ ∇²hᵢ`, as for the nonlinear support rows.
4. **Where it runs.** On a Laplace kink fit, the kink-aware polish replaces
   the active-set polish, on every usable attempt of every solver. On SLSQP
   and trust-constr it runs after any SLSQP refinement, from the refined
   point. This widens ADR 0012 Decisions 6 and 8 for kink fits only. Every
   other fit, censored-only Laplace included, is unchanged bit for bit.
5. **Candidate.** Only a converged polish proposes a candidate. Converged
   means settled by the Newton-step test, on a consistent working set, with
   `λ ≥ 0` on inequality rows and kink multipliers in their boxes, fitted by
   bounded least squares against `∇F_smooth`, and a residual of at most
   `1e-8·‖∇F_smooth‖∞`. The candidate competes with the attempt's point
   under `_candidate_rank`. It keeps the library's own verdict (near-kink
   `inconclusive`), so it wins only within the unverified class, by NLL.
6. **C¹ terms.** Truncation and censored Laplace terms, whose Hessian jumps
   at `h = 0`, get no special handling. They are not kink rows, and the step
   test and line search tolerate a curvature jump. Results are reported per
   stratum, so a failure there is visible.

**Pre-registration.**

- *Corpus.* Development on #271's holdout. Judgement on a fresh holdout from
  the same generator and strata (convex, interaction, scaled, truncated,
  truncated-weighted), with seeds from 28 on: #259 used 0–2, #265 3–12, and
  #271 6–8, 6–11 and 13–27. Before the run, one design per stratum is
  smoke-fitted with no results examined. mlt 1.8.4 references come for the
  exact cells (#259's `r_reference.R`). Bit-identity is checked on the test
  suite, #180's 302 shift designs and #255's 192 interaction configurations.
- *Gates* (gap per unit weight against the best F of any route, either tree
  or mlt 1.8.4):
  - **P1, precision.** Per solver, the number of returned points more than
    1e-9 above the best falls, and on auglag and on the truncated strata it
    at least halves.
  - **P2, never worse.** No returned F rises by more than 1e-12 against the
    base tree.
  - **P3, soundness.** No `verified` verdict moves. Non-kink fits are
    bit-identical in θ and the full candidate sequence. No strict, convex or
    MFCQ checker verdict moves.
  - **P4, R.** No exact cell's returned F lies more than 1e-9 above mlt
    1.8.4's, unless the base tree's already did.
  - **Cost.** The median wall-time ratio (change / base) is at most 1.5 in
    every solver × stratum cell, and at most 3 in the worst.
- *Demotion rules.* SLSQP drops out of Decision 4, and keeps the SLSQP
  refinement alone, if it fails the cost gate, or if no SLSQP return improves
  by more than 1e-9 and its kink-certified count does not rise. The scaled
  stratum drops out of Decision 3 if it fails P1 or the cost gate while the
  others pass. A demotion is a rule outcome, not a new decision.
- *Recorded, not gated.* Kink-certified counts of returned and lowest held
  points per solver × stratum, which are the input to library adoption. The
  polish convergence rate and its reasons, split truncated versus
  untruncated. trust-constr's returns more than 1e-4 above the best,
  classified as reached by the polish or in another basin. The count of
  verified returns above a held lower point, which should not move.

**Development record (2026-12-08, [#274](https://github.com/RMKruse/mltpy/issues/274)).**
Decided with RMKruse after the development run on #271's holdout and before
the fresh holdout ran.

- *No-kink-row candidates.* When the kink-aware polish settles with no kink
  row in `W`, it is the plain polish. On the attempts where the plain polish
  would not run (SciPy attempts the SLSQP refinement finishes, ADR 0012
  Decision 6), such a candidate is not offered. In development it
  re-polished all 35 verified truncated SLSQP and trust-constr returns to
  within |ΔF| ≤ 5e-13. On one fit, SLSQP on `trunc_right` n = 1000 seed 23,
  it slid 0.05 along a flat direction to another verified point, where the
  strict checker's acceptance and MFCQ certificate were lost. auglag
  polishes every attempt and keeps the rule of Decision 5.
- *P1's truncated clause.* auglag halves on its own; the truncated strata
  halve on the count pooled over the three solvers. Per solver, SLSQP and
  trust-constr cannot halve. Their misses there include the verified returns
  above a held lower point, which no polish moves (Evidence above), and these
  alone are half the base count in development (SLSQP 11 of 22,
  trust-constr 24 of 48).
- *P3's checker clause.* No certification is lost: no strict `accepted`,
  convex `certified` or MFCQ `certified` verdict of the base becomes anything
  else on the same fit. Points the polish moves onto the kink change class
  by design (MFCQ `not certified` → `out of class`, 24 trust-constr returns in
  development); every move is reported.
- The cost gate is judged on its stricter reading, every cell's median ≤ 1.5.
- The polish's iteration limit stays 30 for kink rows. Development with 100
  changed P1 by 3 trust-constr returns (44 → 41). The rest are raw `maxiter`
  failures in other basins, from which a local Newton polish does not
  arrive.

**Considered options.**

- **A separate kink-only module.** Rejected: the polish already has the
  working set, restoration, ratio test, release and stop test. A kink row
  differs only in its multiplier box.
- **A wide fixed band (1e-4) for the starting set.** Rejected: it would pin
  rows that belong off the kink, and they would then need releasing. The
  ratio test reaches rows from 1e-5 to 1e-4 because the step towards the
  vertex crosses them.
- **A second pass after today's polish.** Rejected: today's polish cannot
  converge at a kink, so the pass would only add cost.
- **auglag only, or auglag and trust-constr only.** Deferred to the SLSQP
  demotion rule: a polished point only competes, so on SLSQP the cost is
  runtime, not verdicts.
- **Treat the C¹ truncation and censored kinks as kink rows.** Rejected:
  their gradient is continuous, so they need no bounded weight.

**Consequences.** If the holdout passes, unverified returns of kink fits move
lower and onto the vertex, and returned values change on those fits. Verified
returns do not move, so #267's flaw remains until the library adopts the kink
certificate *(adopted on 2026-12-10, [ADR 0018](0018-kink-certificate-library-gate.md))*. `docs/dev/implementation-notes.md` and `CLAUDE.md` change with
the implementation, not with this decision.

## Implementation record (2026-12-08, [#274](https://github.com/RMKruse/mltpy/issues/274))

The amendment of 2026-12-08 is implemented as decided, with its development
record's rule.

- `mltpy._kink.laplace_kink_rows` builds the kink candidates, and
  `_polish.KinkRows` is the block the polish takes.
- `likelihood._LAPLACE_SMOOTH_OPS` evaluates `F_s` through the library's own
  kernels. They drop every positive-weight exact row's `w|h|`, so the sign
  of `h` is never recomputed outside them.
- `_polish` holds kink rows in `W`. Candidates off `W` enter as linear
  pieces on a fixed side. The ratio test cuts a step at `hᵢ = 0`, and a row
  whose multiplier reaches its box is released to the side the release
  direction gives.
- `_optimize`, `_optimize_auglag`, `_optimize_scipy` and
  `_optimize_interaction` route kink fits as Decision 4 says.
  `require_kink_rows` keeps a no-kink-row candidate off the attempts the plain
  polish skips.

The fresh holdout passes P1–P4 and the cost gate under the development
record's readings, and no demotion rule applies.

| Gate | Fresh holdout |
|---|---|
| P1 | auglag 98 → 7, SLSQP 24 → 12, trust-constr 88 → 48; truncated pooled 122 → 58 |
| P2 | no rise above 1e-12 |
| P3 | no `verified` verdict moves, no certification lost |
| P4 | only the base's own +0.51 trust-constr cell |
| Cost | worst cell median 1.30 |

Non-kink fits are bit-identical in θ and the full candidate sequence on #180's
302 shift designs and #255's 192 interaction configurations. In the test
suite, no shared (test, θ) key changes its library verdict.

Kink-certified returned points rise from 15 to 105 of 118 on auglag, 74 to
103 on SLSQP, and 20 to 70 on trust-constr. Counting the points the checker's
sign rule misses at |h| ~ 1e-16, they are 112, 110 and 76 (below). These
counts are the input to library adoption of the kink certificate, which stays
in the umbrella's fog. Verified returns above a held lower point are
unchanged (trust-constr 24, SLSQP 6, auglag 3).

The checker's kink certificate subtracts `Σ sign(hᵢ) wᵢ∇hᵢ` with the
oracle's sign. On a row the polish holds at `|h| ~ 1e-16`, the library's and
the oracle's `h` can round to opposite signs, and the certificate then
reports a smooth-gradient disagreement. This happens at 20 returned interaction
points. It is a test-side artefact, recorded and not changed here.

Evidence: `research/kink-polish/`.
