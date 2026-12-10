# ADR 0019 — Profile intervals where the pinned likelihood has several maxima

**Date:** 2026-12-10

**Status:** Accepted and implemented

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

On the four truncated designs, the silent errors are at most 4.6 % of the
interval's half-width, and the endpoint is always too close to θ̂. Intervals on
truncated Laplace fits are therefore local, and can be slightly narrow.

## Alternatives

- **Continuation.** Each refit also starts from the nearest refit already
  solved. A prototype leaves 2 of 54 auglag sides and 3 of 40 trust-constr
  sides with a jump above 0.1, and it repairs the silent witness above. It
  costs 1.6 to 1.8 times the refits on these designs and is a new algorithm on
  every profile, so it needs its own decision and holdout. Left to the map.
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
