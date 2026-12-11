# ADR 0017 — Kink certificate for test-side acceptance of Laplace kink points

**Date:** 2026-12-07

**Status:** Accepted; Decisions 6 and 9 superseded by [ADR 0018](0018-kink-certificate-library-gate.md) on 2026-12-10

**Contract:** the resolution of [Can a Clarke-stationarity certificate accept Laplace kink points?](https://github.com/RMKruse/mltpy/issues/268), on the discovery evidence of [Should restart ranking on Laplace kink fits compare F before verification?](https://github.com/RMKruse/mltpy/issues/267) (`research/laplace-kink-ranking/`)

**Implementation:** [Oracle smooth part and complex-step Jacobian of h on Laplace kink rows](https://github.com/RMKruse/mltpy/issues/270), [Kink certificate in the test checker, with the near-kink library label and a pre-registered holdout](https://github.com/RMKruse/mltpy/issues/271), [#275](https://github.com/RMKruse/mltpy/issues/275) (sign at roundoff), [#277](https://github.com/RMKruse/mltpy/issues/277) (complex-step gradient)

## Context

A *Laplace kink fit* (`GLOSSARY.md`) has exact rows whose `|h|` terms are
nonsmooth at `h = 0`. Its best point can lie there, and no first-order check
applies: the strict checker and the MFCQ certificate put such a point
`out of class` (ADR 0011, Decision 3). The library calls it `unverified` only
when `laplace_differentiable` finds a row within summation roundoff of 0.

#267 found the cost. On 32 truncated kink fits (auglag 6, SLSQP 10,
trust-constr 16), the returned point is `verified` while the same search held
a feasible point lower by 5.7e-4 to 0.14 per unit weight. Of the 30 lower
points captured, 25 lie on the kink: 1–3 rows, with `|h|` from 1.5e-14 to
1.6e-9. Every returned point is far from it. The library calls 29 of the 32
lower points `rejected`, because at `|h| ≈ 1e-11` the smooth gate applies and
fails. Ranking by F first was rejected (ADR 0008, amendment of 2026-12-07);
the missing piece is a nonsmooth first-order certificate.

The objective has the form `F = g + Σ wᵢ|hᵢ(θ)|`, with `g` and the `hᵢ`
continuously differentiable and `wᵢ > 0`. `|·|∘hᵢ` is Clarke regular (Clarke
1983, Theorem 2.3.10), and a positive sum of regular functions is regular,
with the sum rule holding as an equality. So
`∂F = ∇g + Σ wᵢ [−1, 1] ∇hᵢ` at a row on the kink, and `0 ∈ ∂F + N(θ)` is
equivalent to `F′(θ; d) ≥ 0` for every feasible direction `d`. Here Clarke
stationarity is directional stationarity, the strongest first-order condition.
Laplace fits have no support rows: their constraints are linear monotonicity
rows and pins.

## Decision

1. **A separate certificate.** A test-side *kink certificate*
   (`GLOSSARY.md`) returns `certified`, `not certified` or `out of class`. The
   verdicts of the strict checker, the convex KKT certificate and the MFCQ
   certificate never change. A point is accepted when the strict verdict is
   `accepted` or any of the three certificates says `certified`.
2. **Class.** Any Laplace likelihood the oracle covers (censoring,
   truncation, scaling, shift, interaction, weights), and an analytic
   calibration objective of the form quadratic plus `Σ wᵢ|aᵢᵀθ − cᵢ|`.
   Membership is read from the problem definition. A point with no *kink row*
   at any threshold is `out of class`, and the smooth certificates judge it.
   The class is mathematical, not the truncated designs where #267 saw the
   problem (ADR 0009).
3. **Kink rows.** At each activity threshold τ ∈ {1e-8, 1e-7, 1e-6}: the
   positive-weight exact rows with `|hᵢ| ≤ τ`, in absolute h (already on the
   standardised scale), whose `∇hᵢ` is non-zero on a free coefficient. A row
   the pins make constant is a constant, not a kink. A row with `|h|` between
   two thresholds is a smooth row, with gradient `wᵢ sign(hᵢ) ∇hᵢ`, at the
   tighter one. `_smooth_class` keeps its own 1e-8 cut for the MFCQ
   certificate's class.
4. **Gates.** At every threshold, ADR 0011's gates with one change. The BVLS
   multiplier refit gains kink columns `wᵢ ∇hᵢ / W` bounded in `[−1, 1]`, and
   it is fitted against `∇F_smooth / W`, the gradient with the kink rows'
   `|h|` terms removed. Stationarity ≤ 1e-6, dual ≤ 1e-8, complementarity ≤
   1e-6 and primal ≤ 1e-8 are unchanged. There is no kink complementarity
   gate: its natural form, `Σ wᵢ|hᵢ| / W`, is at most τ ≤ 1e-6.
   - **Constraint qualification:** on the constraint rows only. LICQ on the
     equality, pin and active inequality rows, otherwise MFCQ with
     t* ≥ 1e-3. Kink rows need none. s is box-bounded, so dependent or
     duplicate kink rows make s non-unique but keep its set compact, and MFCQ
     on the constraint rows bounds μ.
   - **Failure:** a failure at any threshold means `not certified`.
   - **Diagnostics:** the s values and how many lie strictly inside (−1, 1),
     rank and t*.
5. **Oracle.** The oracle evaluates `F_smooth` for a kink set the caller
   passes in, dropping those rows' `|h|` terms and keeping their `−log h′`.
   It differentiates `F_smooth` with `grad_richardson`, valid because the
   function is smooth near the point, and `∇hᵢ` by complex step, since h is
   analytic in θ. The gradient-agreement gate compares the oracle's smooth
   part with the library gradient less the kink rows' `wᵢ sign(hᵢ) ∇hᵢ`. As in
   ADR 0011, Decision 1, nothing here depends on library code.
6. **The library's near-kink label.** *(Superseded by ADR 0018.)* Today's
   roundoff override stays. In addition, a smooth-gate `rejected` at a point
   with a movable,
   positive-weight exact Laplace row at `|h| ≤ 1e-6` becomes
   `unverified: Laplace exact-row kink`. `verified` and `inconclusive` never
   move, and neither does the restart ranking. A smooth pass in the band is
   sound: s = ±1 lies in `[−1, 1]`. `rejected` claimed a demonstrated failure
   the evidence does not support. The change ships with the checker, so
   verdicts move once.
7. **First-order evidence only.** No second-order or uniqueness gate, as ADR
   0011, Decision 5 ruled for smooth fits. The smooth checkers accept saddle
   points too, and a certified kink point competes with a smooth verified
   point by F under the unchanged ranking.
8. **Validation.** The calibration adversaries, holdout corpus and criteria
   K1–K3 are pre-registered in the
   [resolution of #268](https://github.com/RMKruse/mltpy/issues/268). They
   are validity gates; the certificate's power is recorded but is not a gate.
   If K1–K3 pass, the certificate is adopted test-side whatever its power.
9. *(Superseded by ADR 0018.)* **Library reporting is unchanged** beyond
   Decision 6. The library gate issues no kink certificate; whether it
   should is a later decision, as the
   MFCQ certificate's was (ADR 0015).

## Considered options

- **Rank kink fits by F first.** Rejected in #267: it would return points the
  library calls `rejected`, and failure retries would still run.
- **Extend the MFCQ certificate's class.** Rejected. Its gates assume a
  gradient. A separate verdict keeps ADR 0011's evidence and calibration
  intact, as ADR 0011 did for ADR 0009.
- **A single band of 1e-8.** Rejected for the threshold sweep that every
  other activity decision uses. All 25 on-kink points of #267 lie within
  1.6e-9, so the tightest cut excludes none of them.
- **A constraint qualification on the kink rows.** Rejected: bounded
  weights need none, and requiring one would reject vertex optima, where
  p + 1 rows pass through `h = 0`.
- **A second-order gate on the kink manifold.** Rejected: it would hold kink
  points to a higher standard than smooth ones, and it needs oracle Hessians
  the checker lacks.
- **Library label: apply the wider band unconditionally.** Rejected: it would
  demote smooth-verified points with a row near 1e-7. **Leave the label to
  library adoption.** Rejected: it would move verdicts twice.
- **Power as a gate.** Rejected. A sound certificate that rarely fires is
  still correct; low power is evidence about the solvers, not about the
  certificate.

## Consequences

- Once #270 and #271 land, a kink point can be accepted test-side. The
  holdout's power decides which of two fog patches on the umbrella comes next:
  library adoption of the certificate, or a kink-aware polish for trust-constr
  points that stop short of the kink.
- Library verdicts change only from `rejected` to `unverified`, on near-kink
  Laplace points.
- `docs/dev/implementation-notes.md` and `CLAUDE.md` change with the
  implementation, not with this decision.

## Implementation record (2026-12-07, [#271](https://github.com/RMKruse/mltpy/issues/271))

The decision is implemented as written: `certify_kink` and `QuadraticKink` in
`tests/_solver_checker.py`, `accept` returning four verdicts, and the near-kink
label (`laplace_near_kink`, `_verify_point(near_kink=...)`). One evaluation
detail follows Decision 5 exactly but not literally. The oracle's `∇F_smooth`
over τ's kink set is Richardson of `F_smooth` over every positive-weight exact
row, plus each non-kink row's `sign(hᵢ) wᵢ∇hᵢ/W` by complex step. The two are
equal wherever those rows have h ≠ 0, and the first form keeps the stencil off
the other rows' kinks.

K1, K2 and K3 pass, so the certificate is adopted test-side (Decision 8).
On the holdout, K2's 36 certified convex points all lie within 1e-6 of the
best F (mlt 1.8.4 included). K3: the fits are bit-identical across the two trees, and
every moved label is `rejected` → `inconclusive` near the kink (3,523 candidate
labels and 216 returned labels on the holdout, and 91 gate calls in two suite
tests). Power: 14 of the 41 lower held kink candidates of #267's kind certify
(auglag 0/6, SLSQP 5/11, trust-constr 9/24). The rest stop short of the kink
(9 trust-constr candidates have no row within 1e-6, and others have a row just
outside the band or between thresholds), or fail the gradient gate by the
oracle's Richardson step error near C¹ Laplace truncation and censoring terms.
Evidence: `research/kink-certificate/`.

On that power, RMKruse decided on 2026-12-08 that the kink-aware polish comes
first (ADR 0008, amendment of 2026-12-08, [#273](https://github.com/RMKruse/mltpy/issues/273)),
and library adoption of the certificate waits for the power re-measured after it.

## Amendment (2026-12-09, [#275](https://github.com/RMKruse/mltpy/issues/275)) — the library's sign at roundoff

Decisions 1–4 and 6–9 are unchanged. Decision 5's gradient-agreement gate
gains a fallback for rows whose sign is unresolved. Decided with RMKruse.

**The defect.** The kink-aware polish (ADR 0008, amendment of 2026-12-08)
holds rows at `|h| ~ 1e-16`. There the library's `h` and the oracle's can
round to opposite sides of 0 (for example −2.8e-18 against +4.4e-16). The
library's gradient then carries `σᵢ wᵢ∇hᵢ/W` with `σᵢ = np.sign(h_lib)`,
while the gate subtracts `sign(h_or) wᵢ∇hᵢ/W`. The gap of one or two
`wᵢ∇hᵢ/W` failed the gate, so 20 returned points of #274's fresh holdout
were reported "smooth gradient disagrees with oracle". All of them were
interaction points.

**Decision 5, amended.** A *roundoff row* is a positive-weight exact row with
`|hᵢ| ≤ 2γ_m (|∇hᵢ|·|θ| + |cᵢ|)`, where `m = 2·len(θ) + 10` and `cᵢ` is the
row's constant (the offset). γ_m bounds a length-m sum of products,
`|∇hᵢ|·|θ| + |cᵢ|` bounds its absolute terms, and the factor 2 adds the
library's error to the oracle's. Within it, `h` can round to either sign
on either side. The gate first runs as before, with the oracle's sign. Only
if that fails, and roundoff rows exist, one HiGHS MILP chooses the
library's signs `σᵢ ∈ {−1, 0, 1}` on those rows that minimise the scaled
gap. The gate then reruns with those signs. The signs are recorded. The
multiplier solve is unchanged: it never used the library's gradient. Movable
or not, the rule is the same. A row that pins make constant has `∇hᵢ` in
the span of the equality rows, so its sign does not change stationarity.
The checker still takes nothing from library code.

**Considered options.**

- **The library's own `h`** (the ticket's first framing, and #274's
  diagnostic, which used the gate's `_laplace_exact_rows`). Rejected. The
  score computes `h` separately from the gate, so its sign can differ from
  the gate's too, and the checker would depend on library internals.
- **σ boxed in `[−1, 1]`** (the Clarke-subdifferential reading, an LP).
  Chosen first, then rejected once the calibration adversary showed its
  cost. A library gradient error of 1e-5 along `∇h` at `h = 0` certified,
  with σ = 1e-5. A box forgives any error along a roundoff row of up to
  `wᵢ|∇hᵢ|/W`. Integer σ forgives only another rounding of the sign.
- **Project out the roundoff rows' span.** Rejected: looser still, and
  blind along those directions.

**Behaviour change.** A library that takes sign +1 at exactly `h = 0`,
where the oracle takes `np.sign(0) = 0`, was a gate adversary
("a library sign of +1 at h = 0"). It now certifies, with σ = 1: at `h = 0`
that sign is a valid rounding. Three adversaries replace it. A wrong sign at
`h = 1e-9`, off roundoff, still fails. So does a library term of
`2 wᵢ∇hᵢ/W` on roundoff, which is no sign. The wrong smooth gradient
(1e-5 along `∇h` at `h = 0`) also still fails.

**Implementation record.** `_roundoff_agreement` and the fallback in
`_kink_verdict` (`tests/_solver_checker.py`). On #274's fresh holdout,
rejudged on the unchanged library (all 354 fits replay bit for bit), the
moved checker verdicts are exactly the 20 returned and 20 lowest-held points
that #274's `sign_aligned` diagnostic predicted. Each moves
`kink: not certified → certified` and `accepted: False → True`, all in the
interaction stratum. No strict, convex or MFCQ verdict moves.
Kink-certified returns go from 105 / 103 / 70 to 112 / 110 / 76 (auglag,
SLSQP, trust-constr), with interaction 12/12 on every solver, and
lowest-held points from 107 / 109 / 93 to 114 / 116 / 99. In the suite,
no shared checker verdict moves (618 strict and 435 `accept` keys); the keys in one run only are the reparametrised agreement-gate test and the new tests, and the scaled and interaction tests' six points are certified The scaled and interaction
tests of `test_optimizer_kink_polish.py` now assert certification. The
library is unchanged. Evidence: `research/kink-roundoff/`.

## Amendment (2026-12-10, [#276](https://github.com/RMKruse/mltpy/issues/276)) — library adoption

Decided with RMKruse. The library gate will issue the kink certificate, so a
kink point that passes is `verified`: [ADR 0018](0018-kink-certificate-library-gate.md).
Its implementation ([#279](https://github.com/RMKruse/mltpy/issues/279),
2026-12-10) supersedes Decision 6 (the near-kink label) and Decision 9 (no
library certificate). The test-side certificate stays the independent check.

**Decision 5's step.** At the 545 distinct kink-verified points of #276's
development run, the oracle's Richardson step of 1e-3 can cross the C¹
truncation and censoring kinks of nearby rows. Its largest gap to the
library's smooth gradient is 2.6e-6, and 112 points exceed 1e-7. With a step of
1e-4 the largest gap is 2.6e-8. This is the checker's error, and it makes the
certificate refuse 14 of the 340 verified returns. The step is corrected
test-side before adoption, in [Kink certificate checker: a gradient step that
stays off nearby kinks](https://github.com/RMKruse/mltpy/issues/277).

**Decision 5's evaluation, corrected (2026-12-10,
[#277](https://github.com/RMKruse/mltpy/issues/277)).** The oracle now takes
`∇F_smooth` by complex step (`grad_nll_smooth`), not by a smaller Richardson
step. Once every `|h|` term is dropped, what remains is `−log h′`, which is
analytic, and the censored and truncated Laplace terms, which are C¹ in h and
analytic on either side of h = 0. The oracle evaluates them on the side h lies
on; at h = 0 both sides have the same derivative. The derivative therefore has
no truncation error (O(step²) = 1e-60), no subtractive cancellation and no
stencil to cross a kink. A central difference always has one: its error beside
such a kink is proportional to the step, and shrinking the step trades it for
roundoff of order ε/step. Nothing is taken from library code, and every gate
and tolerance is unchanged. The oracle refuses the complex step
(`ValueError`) if a positive-weight exact row's `|h|` is still in the function,
since its derivative would be lost silently.

- **Considered: Richardson at 1e-4.** Rejected. It passes all 545 points at
  2.6e-8, a quarter of the 1e-7 gate, but the margin depends on the design: the
  error grows with a row's weight share and `|∇h|²`.
- **Holdouts.** On #274's development and fresh holdouts (2 × 354 fits, each
  replayed bit for bit), the largest gap falls from 1.1e-6 to 1.9e-15, outside
  the sign flips of the roundoff rule. The only moves are 13 + 6 returned and
  14 + 7 lowest-held points, all truncated, each `not certified → certified`.
  No strict, convex or MFCQ verdict moves and no certification is lost. Kink-certified
  returns go from 108 / 102 / 76 to 112 / 107 / 80 on development and from
  112 / 110 / 76 to 115 / 112 / 77 on fresh (auglag, SLSQP, trust-constr). No
  judged point now fails the gradient-agreement gate.
- **Library adoption.** On #276's prototype run, the checker accepts all 340
  verified returns, where it refused 14.
- **Suite.** No shared checker verdict moves (634 strict and 441 `accept`
  keys).

Evidence: `research/kink-gradient-step/`.
