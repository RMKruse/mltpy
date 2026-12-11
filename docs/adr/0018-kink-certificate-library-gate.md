# ADR 0018 — Kink certificate in the library gate

**Date:** 2026-12-10

**Status:** Accepted and adopted; the pre-registered holdout passed on 2026-12-10

**Contract:** the resolution of [Should the library gate issue the kink certificate?](https://github.com/RMKruse/mltpy/issues/276), decided with RMKruse on 2026-12-10, on the discovery evidence of `research/kink-library-gate/`

**Implementation:** [Library gate issues the kink certificate, with a pre-registered holdout](https://github.com/RMKruse/mltpy/issues/279), blocked by [Kink certificate checker: a gradient step that stays off nearby kinks](https://github.com/RMKruse/mltpy/issues/277) and [Warn that vcov() is not valid on Laplace fits with exact rows](https://github.com/RMKruse/mltpy/issues/278)

## Context

On a *Laplace kink fit* (`GLOSSARY.md`) the best point usually lies on the
kink `h = 0`, where the library gate has no first-order check. Such a point is
reported `inconclusive`, however good it is. Three things follow:

- The restart ranking puts `verified` first, so a smooth verified point beats
  a lower kink point that the same search found (#267's flaw, ADR 0008,
  amendment of 2026-12-07).
- Every failure retry runs, because no start ever verifies.
- Every profile refit that lands on the kink is an inner-fit failure, so
  profile intervals are `nan`.

ADR 0017 adopted the *kink certificate* test-side only. ADR 0008's kink-aware
polish then moved most returns onto the vertex, and ADR 0017's amendment of
2026-12-09 aligned the checker's sign rule. The certificate's power is now
high: 112 / 110 / 76 of 118 returned points on #274's holdout.

A prototype gate was run on #274's development holdout (118 designs × 3
solvers). This is discovery evidence only:

| | Today | Prototype |
|---|---|---|
| Verified returns, of 354 | 41 | 340 |
| Verified returns above a lower held point | 41 | 0 |
| Returns more than 1e-4 above the best (auglag / SLSQP / trust-constr) | 6 / 13 / 41 | 3 / 3 / 18 |
| Failure retries | 951 | 46 |
| Profile intervals all finite (auglag, n = 100, 16 designs) | 0 | 16 |

Eight returns rise, by 8.5e-9 to 1.6e-3 per unit weight. On all eight, a
failure retry used to find a lower point and no longer runs.

## Decision

1. **The library issues the kink certificate, with the same verdict.** A point
   that passes is `verified` and `converged=True`, and ranks with smooth
   `verified` points by F. `verification` records that the kink certificate
   applied, the kink rows and their weights per threshold, and the constraint
   qualification. No consumer changes.
2. **The certificate is ADR 0017's** (Decisions 2–4 and 7), on every Laplace
   kink fit: shift, scaled and interaction, with weights, censoring,
   truncation and pins. At each activity threshold the movable
   positive-weight exact rows with `|h| ≤ τ` are kink rows, whose multipliers
   are bounded in `[−1, 1]`. The residual gates and the constraint
   qualification (LICQ, else MFCQ, on the constraint rows only) are those of
   ADR 0015. It is first-order only.
3. **The library's own evaluation.** The smooth gradient is the library's
   smooth part (`_LAPLACE_SMOOTH_OPS`) plus `sign(hᵢ) wᵢ∇hᵢ/W` on the exact
   rows that are not kink rows at τ. Those have `|h| > 1e-8`, so a kink row's
   sign is never used, and ADR 0017's integer-σ rule has no library
   counterpart. Nothing is shared with `tests/_solver_checker.py`. The
   certificate runs whatever `config.polish` is.
4. **Order.** A point that passes the smooth gate stays `verified` as today,
   unless a movable row's sign is unresolved at roundoff, where the smooth
   gate does not apply. Every other feasible point with a kink row at
   τ = 1e-6 is judged by the certificate.
5. **Verdicts at a kink point** follow the smooth gate's rules. The point is
   `rejected` if the first-order gates fail at every threshold. It is
   `inconclusive` if they fail at some, if the constraint qualification fails,
   or if a solve fails. This replaces ADR 0017, Decision 6. That label was
   soft because the smooth gate's failure showed nothing there; the
   certificate's failure does. A movable row whose sign is unresolved at
   roundoff but whose `|h|` exceeds 1e-8 keeps the `inconclusive` override.
6. **The stop rule is unchanged.** A kink-verified exploration start means no
   failure retry runs, and a kink-verified retry ends them.
7. **`CompetingSolutionsWarning` is unchanged.** It will fire on many
   truncated kink fits: 96 of 210 in the prototype run, none today. The
   nearest competitor is a median 0.87 nats away in total log-likelihood
   (smallest 0.011).
8. **Profile refits** on the kink count when they are verified, by the
   existing rule.
9. **The covariance is not certified by this.** On a Laplace kink fit the
   Hessian omits the exact rows' `|h|` terms, verified or not. ADR 0014,
   Decision 13 adds a warning, which lands first, so that no version returns
   those standard errors silently once the unverified-fit warning is gone.

## Pre-registration

- *Corpus.* #271's generator and strata with fresh seeds from 43 on:
  truncated {exact, right} × n {100, 1000} × seeds 43–57 (60), weighted
  truncated n = 1000 {exact, right} × seeds 43–47 (10), scaled and convex
  {exact, right, left} × n {100, 1000} × seeds 43–45 (18 + 18), interaction
  n {100, 1000} × seeds 43–48 (12). 118 designs × 3 solvers, library defaults,
  `random_state=0`, against the library before the change. Both are judged by
  the checker with its corrected gradient step. Before the run, one design per
  stratum is smoke-fitted with no results examined. Development uses #274's
  development holdout.
- *Gates* (F per unit weight; the best is the lowest return of any solver on
  either tree):
  - **L1, soundness.** The test checker accepts every library-verified
    returned point and every library-verified lowest held point.
  - **L2, the flaw.** No verified return lies more than 1e-6 above a held
    point that the checker certifies.
  - **L3, no harm.** A returned F rises by more than 1e-9 only on fits that
    ran fewer failure retries. On each solver, the number of returns more than
    1e-4 above the best does not rise.
  - **L4, nothing else moves.** Non-kink fits are bit-identical in θ, verdict
    and full candidate sequence (the test suite, #180's 302 shift designs and
    #255's 192 interaction configurations). No point `verified` before the
    change loses it.
  - **Cost.** The median wall-time ratio (change / base) is at most 1.0 in
    every solver × stratum cell.
- *Outcome.* If L1 or L4 fails, the certificate is not adopted. If L2, L3 or
  the cost gate fails, the result goes back to RMKruse.
- *Recorded, not gated.* Verified counts per solver × stratum, the rate of
  `CompetingSolutionsWarning`, how many profile intervals complete, and every
  rise under L3 with its size.

## Considered options

- **Keep today's reporting.** Rejected: only adoption fixes #267's flaw, and
  the fits are stationary at the same evidential standard as verified ones.
- **A separate verdict or rank class.** Rejected, as in ADR 0015. Ranked below
  smooth `verified` points, it would keep the flaw. Ranked equally, it only
  makes every consumer decide again whether it counts.
- **Keep the retries running on kink fits.** Rejected. It would avoid the eight
  rises, but nearly every kink fit would run three retries for a point already
  verified. Smooth truncated fits accept the same trade, and `search_budget`
  is the documented way to search more widely.
- **Keep `inconclusive` for every failed certificate.** Rejected: the failure
  is now evidence. The returned point does not depend on it, since the ranking
  separates only `verified` from the rest.
- **Raise the competing-solutions threshold.** Rejected here: it would change
  every smooth fit and needs its own evidence.
- **A second-order gate.** Rejected, as in ADR 0017, Decision 7. On the
  development run's shift designs none was needed. All 545 distinct
  kink-verified points had a Lagrangian Hessian with no eigenvalue below
  −1e-9 on the kink and active-row null space.

## Consequences

- Most Laplace kink fits report `converged=True` and no longer warn. Many
  truncated ones warn of competing solutions instead.
- A few truncated fits return a higher F than before, because a retry no
  longer runs.
- ADR 0017's Decisions 6 and 9 are superseded once the implementation lands
  *(landed with #279)*.
- `CLAUDE.md`'s invariants, `docs/dev/implementation-notes.md` and
  `CHANGELOG.md` change with the implementation, not with this decision.

## Implementation record (2026-12-10, [#279](https://github.com/RMKruse/mltpy/issues/279))

Implemented as decided: `_convergence.verify_kink`, with `KinkGate` (the fit's
kink candidates and `∇F_s`) handed to `optimizer._verify_point` on the shift and
interaction paths, whatever `config.polish` is. The near-kink label
(`laplace_near_kink`) and the old roundoff override are gone.

Evaluation details, none of which changes a verdict the decisions name:

- *Rows that pins make constant.* Decision 3's gradient includes their
  `sign(hᵢ) wᵢ∇hᵢ/W`. The gate leaves it out. It lies in the span of the pin
  rows, whose multipliers are free, so every residual is the same and only the
  recorded `lambda_eq` differs.
- *Failure under MFCQ.* Decision 5 says both that the verdicts follow the
  smooth gate's rules and that a failure at every threshold is `rejected`. They
  differ at a rank-deficient point where MFCQ holds, which the smooth gate calls
  `inconclusive`. The explicit sentence is followed: such a point is `rejected`.
  Without a constraint qualification it is `inconclusive`, whatever the
  residuals say. The choice affects no ranking, since both verdicts rank alike.
  Every point returned on either holdout qualifies under LICQ, and no held
  point lacked a constraint qualification.
- *The constraint qualification is read per threshold*, LICQ or else MFCQ, as
  in ADR 0017, Decision 4.

**Gates**, on the fresh holdout (118 designs × 3 solvers, seeds from 43 on). The
smoke fit ran on every stratum on both trees first, the development run raised
no question of reading, and the library did not change after the fresh run.

| Gate | Result |
|---|---|
| L1 | 336 verified returns and 334 verified lowest held points; the test checker accepts all of them. **Pass** |
| L2 | Verified returns more than 1e-6 above a checker-certified held point: 40 → 0. **Pass** |
| L3 | 6 returns rise, by 1.7e-8 to 8.1e-3, each on a fit whose 3 failure retries no longer run. Returns more than 1e-4 above the best: auglag 12 → 4, SLSQP 12 → 3, trust-constr 43 → 25. **Pass** |
| L4 | No point leaves `verified` (2,859 shared holdout candidates, 12,199 shared suite points). All 1,278 non-kink fits of the two corpora are bit-identical. **Pass** |
| Cost | Median ratio per solver × stratum 0.27–0.89. **Pass** |

**Recorded.**

- Verified returns go from 42 to 336 of 354: auglag 8 → 118 and SLSQP 11 → 118
  of 118, trust-constr 23 → 100. Of the other 18 trust-constr returns, 17 have
  no kink row within 1e-6 and one is rejected by the certificate; the checker
  accepts none of them.
- Failure retries go from 952 to 56.
- On the two corpora, 5 of 204 kink fits move by more than 6.3e-9 nats, all
  upwards (by 3.6e-6 to 10.9 nats: `results/identity.txt`).
- `CompetingSolutionsWarning` would fire on 96 of 210 truncated fits, none
  before.
- Profile intervals (16 shift designs, n = 100): every side was `nan`, or the
  call raised. Now every side is finite on 15 designs with auglag and 12 with
  trust-constr, the two agreeing to 1.1e-13 on the 12 designs both complete.
  The other 5 calls, all on truncated fits, raise: 2 "better solution found"
  (the fit is not the best point of its likelihood) and 3 the bare
  `ValueError` of [#280](https://github.com/RMKruse/mltpy/issues/280), which 2
  raised before. A profile call takes about three times as long (median 35 s
  against 11 s on auglag, 23 s against 7 s on trust-constr, on a shared
  machine), because it no longer stops at the first failed refit.
- The largest rise under L3, 8.1e-3 (SLSQP), is five times the development
  run's largest. The search ends on a verified vertex, and a retry used to find
  a lower one.

**Limitation.** On two fresh trust-constr fits the verified return still lies
0.047–0.050 and 0.032–0.035 above held points. Both fits return the same point
on the base tree. The polish of those starts stopped early (iteration limit or
line search), the lowest about 1e-4 short of the kink, so nothing certifies
them, and L2 does not count them.

Evidence: `research/kink-library-gate/`.
