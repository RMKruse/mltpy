# ADR 0019 — Profile intervals where the pinned likelihood has several maxima

**Date:** 2026-12-10

**Status:** Accepted and implemented; amended 2026-12-11 (continuation rejected,
limits re-measured) and again 2026-12-11 (the bracket search retreats from a
failed point; implemented in
[Profile search retreats from a failed bracket point](https://github.com/RMKruse/mltpy/issues/286))

**Contract:** [Profile confint() raises a bare ValueError when a pinned refit lands in another basin](https://github.com/RMKruse/mltpy/issues/280). Decision 3 was taken with RMKruse on 2026-12-10, on the evidence of `research/profile-basin-jump/`

## Context

A profile refit starts from θ̂ with entry j pinned, so its endpoints are meant
to be local to the fitted basin (#207). On truncated fits the likelihood is
nonconvex, and two things broke that.

**trust-constr left θ̂'s basin at θ̂ itself.** Pinned at θ̂_j, θ̂ is feasible and
verified, so ℓ_p(θ̂_j) ≥ ℓ̂. trust-constr returned verified points up to 11.8
nats below ℓ̂. The cause is SciPy's slack start `max(−1.5·c, 1)`: at θ̂'s tied
rows `c = 0`, so the barrier problem starts infeasible by 1 per active row, and
restoring it moves θ by 3 to 6 units. With that line alone changed, all 28
refits of the four truncated designs stay within 1e-13 nats of ℓ̂; with the
initial trust radius alone cut to 1e-3, they do not. SciPy has no option for
the slack start, and `keep_feasible` needs a strictly interior start. auglag
has no slacks and SLSQP starts at the point it is given: neither falls short.
Untruncated fits have one basin to return to, and trust-constr does, within
5e-11 nats.

`brentq` then got a bracket without a sign change and raised a bare
`ValueError`, or a bracket collapsed onto θ̂_j and gave an endpoint there.

**On every solver, auglag included, a refit can change basin inside the
bracket.** `f(v) = 2(ℓ̂ − ℓ_p(v)) − χ²₁` then jumps, and `brentq` converges onto
the jump as if it were a crossing. The endpoint is too close to θ̂. On
`trunc_right_n100_o4_s0_w0_t1_seed44`, auglag's upper end of θ₀ was 0.54, where
a search with more starts gives 2.64.

## Decision

1. **The polished warm start competes.** On a trust-constr refit, the caller's
   start, polished on its active set (ADR 0008), competes with attempt 0's
   point. This is ADR 0012, Decision 10.
2. **A refit that falls short at θ̂_j is an inner-fit failure**, if
   `2(ℓ̂ − ℓ_p(θ̂_j))` exceeds twice the better-solution tolerance (1e-4 nats per
   unit weight), and whenever `f(θ̂_j) > 0`. `brentq` never gets a bracket
   without a sign change.
3. **A jump over zero is an inner-fit failure**, under the existing `parm`
   rules: `RuntimeError` with an explicit `parm`, `nan` and a
   `ConvergenceWarning` with `parm=None`. The test is `f` just inside the root:
   below −0.1 it is a jump. That value says how far the better maximum still is
   from its own crossing. `|f|` at the root is not enough, because `brentq`
   returns the end of its last bracket with the smaller `|f|`, and a jump from
   −3 to 0.05 would pass.
4. **A steep profile is not a jump.** `brentq` stops at an absolute width of
   1e-6, where a continuous but steep `f` also leaves a large residual. The
   bracket is shrunk about a thousandfold before the verdict, and a profile
   that passes there keeps its endpoint bit for bit. This covers intervals with
   a half-width down to about 1e-7; below that, `brentq`'s tolerance already
   leaves no meaningful endpoint.

## What stays silent

The check sees only a jump at the root, by more than 0.1. Two cases remain:

- A jump of at most 0.1 at the root.
- A jump before the root, after which the worse maximum's own profile crosses
  zero. `f` is 0 there, so nothing shows. Witness:
  `trunc_exact_n100_o4_s0_w0_t1_seed43` on auglag, θ₂'s lower end, is 6.620,
  where the search with more starts gives 6.551.

The endpoint is too close to θ̂. On the four truncated designs the silent
errors are at most 4.6 % of the interval's half-width, but that is not a bound:
they are larger on smaller samples and other bases (amendment below). Intervals
on truncated fits are therefore local, and can be narrow.

## Alternatives

- **Continuation.** Each refit also starts from the nearest refit already
  solved. A prototype leaves 2 of 54 auglag sides and 3 of 40 trust-constr
  sides with a jump above 0.1, and it repairs the silent witness above. It
  costs 1.6 to 1.8 times the refits on these designs and is a new algorithm on
  every profile. Rejected on 2026-12-11 (amendment below).
- **Warn and keep the endpoint.** Rejected: it returns a number known to be
  wrong.
- **Document only.** Rejected: the default solver would keep returning wrong
  endpoints without a signal.
- **Refits on auglag for every solver.** Rejected: it overrides the user's
  solver, and it does not remove the jumps.
- **A smaller initial trust radius.** Rejected: it does not fix the cause.

## Consequences

- Profile intervals on truncated Laplace fits have more `nan` sides under
  `parm=None`, and raise more often with an explicit `parm`. The sides that
  became `nan` had a wrong endpoint.
- On small, heavily truncated samples this is common: 7 of 12 fits with n = 40
  have at least one such side on auglag.
- `brentq` reuses the refit at its bracket's end, so a profile needs one refit
  fewer per side.

## Evidence

`research/profile-basin-jump/`, code `f79c9f1` against this change, numpy
2.5.4, SciPy 1.18.1, `OMP_NUM_THREADS=1`, `random_state=0`. The designs are the 16
shift designs at n = 100 of #279's holdout: 4 truncated, 12 not.

| Interval sides | auglag | SLSQP | trust-constr |
|---|---|---|---|
| Untruncated, identical | 180 of 180 | 180 of 180 | 179 of 180 |
| Truncated, identical | 50 of 54 | 49 of 56 | 13 of 44 |
| Truncated, finite → `nan` (jump) | 4 | 7 | 8 |
| Truncated, no result → finite | 0 | 0 | 9 |
| Truncated, finite → other finite | 0 | 0 | 14 |

- The one untruncated side that moves does so by 4e-15.
- No call raises `ValueError`; 9 trust-constr calls did. Two of them now raise
  "better solution found".
- Of the 14 trust-constr sides that move, the search with more starts completes
  on 13. The new endpoint is closer to it on 12 (9.99 → 14.45 against 14.45, for
  one). The other moves 9.4e-4 away, inside a jump too small to report.
- The healthy roots of the test suite have `|f| ≤ 3.7e-4` (490 roots).
- The suite's 160 profile calls (358 rows) are bit-identical, on all three
  solvers.

## Amendment of 2026-12-11: no continuation, and the limits re-measured

**Contract:** [Should profile refits also start from the nearest solved refit?](https://github.com/RMKruse/mltpy/issues/281),
decided with RMKruse on 2026-12-11. No code changes.

**Decision.** A profile refit keeps its one start, θ̂ with entry j pinned.
Neither form of continuation is adopted: not on every refit, and not only on a
side that ends at a jump.

The prototype behind the alternative above had the jump check off and compared
endpoints only with its own. The new measurement has the check on, adds n = 40
fits, other bases and scaled fits, and judges each finite endpoint by an auglag
search from at least 10 starts. An endpoint *agrees* if the likelihood ratio
there is within 0.1 of its critical value, and is *short* if the search finds a
better maximum by more than that.

| Truncated Laplace, 128 sides per solver | auglag | SLSQP | trust-constr |
|---|---|---|---|
| Sides that end at a jump today | 8 | 10 | 19 |
| … finite with continuation (agree) | 5 (3) | 6 (5) | 9 (9) |
| Short sides today | 13 | 11 | 7 |
| … that agree with continuation on every refit | 3 | 6 | 4 |
| Finite sides lost with continuation on every refit | 1 | 0 | 6 |
| Refits, only on a jump | ×1.20 | ×1.17 | ×1.41 |
| Refits, on every refit | ×1.84 | ×1.70 | ×1.69 |

- **Other truncated fits** (normal, logistic, minimum and maximum extreme
  value): continuation completes none of the 7 to 8 jump sides per solver. On
  every refit it repairs 1 or 2 short sides and doubles the refits.
- **Untruncated scaled fits:** no side jumps or is short, with or without it.

On auglag, the default, continuation on a jump gains 3 correct sides of 128 and
turns 2 honest `nan` sides into short endpoints. Continuation on every refit
leaves 10 of the 13 short sides, because it does not reach those maxima. The
case is better on trust-constr, but not good enough for a second algorithm.

**Limits, corrected.** Where continuation shows the size of a silent error, it
is up to 7.7 % of the half-width on auglag (minimum extreme value), 26 % on
SLSQP (Laplace, n = 40) and 2.2 half-widths on trust-constr (logistic: 5.97
where the search agrees with 9.57). Most short sides are not repaired, so their
error is not known. In all, the search finds 21 of 221 finite sides short on
auglag, 17 of 213 on SLSQP and 10 of 170 on trust-constr. Most of these fits are
small and heavily truncated, chosen to be hard. Jumps are not special to the
Laplace base: all four other bases showed them on at least one solver.

Evidence: `research/profile-continuation/`, code `40c9a57`. The measurement also
found a SciPy `ValueError` that leaves profile `confint()` on trust-constr
([#282](https://github.com/RMKruse/mltpy/issues/282)).

## Second amendment of 2026-12-11: the bracket search retreats from a failed point

**Contract:** [Should the profile search retreat when a far bracket refit fails?](https://github.com/RMKruse/mltpy/issues/285),
decided with RMKruse on 2026-12-11. Implementation:
[Profile search retreats from a failed bracket point](https://github.com/RMKruse/mltpy/issues/286).

**Problem.** The search starts at θ̂_j ± 3·se_j. Where the standard error is
large against the profile, the log-likelihood there is thousands below ℓ̂ and
the pinned refit fails. The side was then given up, although its endpoint
exists. Only a failed refit at the end of the feasible range made the search
bisect inward (ADR 0010, implementation record of #262).

**Decision.**

5. **A failed bracket point is retreated from.** The next point bisects between
   the failed point and the last one with `f ≤ 0`, at first θ̂_j. The search
   bisects for the rest of its budget: a later failure moves the outer point in,
   and `f ≤ 0` moves the inner point out. This is one rule with the retreat from
   the end of the feasible range, and it replaces ADR 0010's "a failure at a
   bisection point is an inner-fit failure".
6. **Every inner-fit failure is eligible, but only in the bracket search:** no
   usable candidate, unverified, and an infeasible pin. The refit at θ̂_j must
   succeed first (Decision 2); otherwise the side fails as before. A failure
   inside the root search, a jump (Decision 3) and "better solution found" stay
   as they are.
7. **An endpoint needs a verified point with `f > 0` closer to θ̂_j than every
   failed point.** The root search runs between θ̂_j and that point, so no failed
   refit lies between θ̂_j and an endpoint that is returned. That is the evidence
   that the failures lay beyond the endpoint. It needs no concavity. The jump
   check runs unchanged.
8. **A retreat that finds no such point is an inner-fit failure, never `±inf`.**
   The side is `nan` with a `ConvergenceWarning`, or raises for an explicit
   `parm`, and the message names a failed refit. `±inf` would claim that the
   search saw no sign change, and hide the failure. This includes the retreat
   from the end of the range, whose exhausted budget gave `±inf` until now.
   `±inf` remains for a search without any failed refit.
9. **The budget stays** at `_PROFILE_BRACKET_MAX_DOUBLINGS = 24` points (a constant of
   `mltpy._profile` since #324), shared by
   doublings and bisections. A successful retreat does not warn: its endpoint
   comes from verified refits, like any other.

**Alternatives.**

- *A closer first point,* by a smaller multiple of the SE or a capped step. It
  avoids failures instead of recovering from them, but moves the last digits of
  every interval, and a fixed multiple is still wrong somewhere: recovered
  endpoints lie from 0.02 SE outward.
- *Keep the rule.* Rejected: it loses endpoints that exist.
- *A lower cap on failed points.* It would save time only on flat sides, for a
  new constant. Recovered sides had up to 8 failed points.

**Evidence.** `research/profile-bracket-retreat/`, code `b9cfbb2`: a prototype
against that code on 410 designs per solver. 80 are the ticket's
interval-censored extreme-value fits; 330 cover all six bases on interval,
right-censored, exact, scaled and truncated data at n = 40.

| Interval sides, three solvers | count |
|---|---|
| Finite today; bit-identical with the retreat | 15,387; 15,387 |
| Lost today to a failed bracket point | 1,647 |
| … recovered | 1,468 |
| … flat: every point that solves has `f ≤ 0` (Decision 8) | 165 |
| … lost later, 11 to a failed root-search refit and 3 to a jump | 14 |

- On untruncated fits every recovered side is finite on at least two solvers.
  They agree within 4.1e-7 of the distance to θ̂_j.
- On truncated fits a 12-start search agrees with 158 of 162 recovered
  endpoints. The other 4 are short (2.5 %), against 132 of 1,361 endpoints
  returned today (9.7 %): the known limit above.
- All 165 flat sides are on truncated fits. The prototype returned `±inf`
  there, which Decision 8 rules out.
- Recovered sides needed 1 to 8 failed points and at most 14 bracket points.

**Cost.** Refit time rises by 39 % on the 80 designs and 17 % on the 330 with
auglag. Flat sides take 2.3 to 2.8 times as long; the worst went from 3.4 s to
48 s. A refit that cannot succeed is itself expensive on auglag, up to 350 s for
one pin, because every failure retry runs its full budget. Today's code already
pays for the first such refit. This is a known limit, not changed here.

### Implementation record (2026-12-11, #286)

Decisions 5–9 are in `_profile_root`, in `mltpy._profile` since #324. The retreat from the end of the feasible
range is a case of the same rule. Choices the decisions left open:

- The first failed bracket point evaluates `f(θ̂_j)`. If that refit fails or
  falls short, the side fails with the bracket point's message, as before.
- An exhausted retreat names the failed refit closest to `θ̂_j` and is chained
  from its optimiser error, if it has one.

The implementation was replayed on the 410 designs and three solvers against
the recorded runs (`research/profile-bracket-retreat/replay.py`, output in
`results/replay.txt`). All 17,580 sides are as expected:

| Interval sides | count |
|---|---|
| Finite before; bit-identical | 15,387 |
| Recovered; equal to the prototype | 1,468 |
| Flat; `nan` | 165 |
| `±inf` after a failed refit at the range end; now `nan` (Decision 8) | 9 |
| `±inf` without a failed refit; unchanged | 130 |
| `nan` before and not recovered; unchanged | 421 |

The evidence above does not list the 9 range-end sides. They are three designs,
all scaled exponential fits, on each solver.
