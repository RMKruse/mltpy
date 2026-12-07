# Restart ranking on Laplace kink fits (#267)

Evidence for [Should restart ranking on Laplace kink fits compare F before
verification?](https://github.com/RMKruse/mltpy/issues/267) on map #176.
Decided with RMKruse: **no ranking change** (ADR 0008, amendment of
2026-12-07). The flaw is the missing nonsmooth first-order certificate at kink
points, not the order of the ranking. This run is **discovery evidence only**:
its designs are #265's holdout, already used for a decision, so any rule that
follows is judged on a fresh, pre-registered holdout.

No library code changed. Measured on `v0.6.0` at `16beb92` (src clean), Apple
M5 Pro, macOS 26.6.2 arm64, Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1,
`VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`, four shards in parallel,
`random_state=0`.

## Question

`_candidate_rank` (`src/mltpy/optimizer.py`) puts every `verified` candidate
above every finite, feasible, unverified one. A *Laplace kink fit*'s best point
can lie on `h = 0`, where it cannot verify. #265 compared routes; this run asks
whether, **within one search**, the ranking returns a verified point above a
lower usable candidate the search already held.

## Method

- `candidates.py`: #265's 154 kink designs (`research/laplace-kink-trust-constr-bfgs/`),
  fitted with auglag, SLSQP and trust-constr (`hess`, the library as it
  stands) at library defaults through #259's fit loop. Every call of
  `_candidate_rank` is logged: restart-loop attempts and every polish and
  SLSQP-refinement comparison. The lowest class < 2 entry is the lowest usable
  point the search held.
- `kink_status.py`: refits each fit returned more than 1e-6 per unit weight
  above that lowest candidate, and records how many positive-weight exact rows
  of the lowest candidate and of the returned point lie within the test
  checker's kink band (`|h| ≤ 1e-8`), and the smallest `|h|`.
- `summarise.py` prints the tables below. The committed scripts were rerun
  and reproduce both result files exactly (apart from timings).

## Results

| stratum | solver | fits | verified | returned > 1e-6 above a held candidate |
|---|---|---|---|---|
| truncated | auglag | 49 | 9 | 6 (all verified) |
| truncated | trust-constr | 49 | 18 | 16 (all verified) |
| truncated | SLSQP | 49 | 10 | 10 (all verified) |
| untruncated, scaled | each solver | 45 | 3 | 0 |
| untruncated, unscaled | each solver | 60 | 3 | 0 |

- **Only truncated kink fits, but every solver.** On 32 fits the returned
  point is `verified` while the same search held a feasible point lower by
  5.7e-4 to 0.14 per unit weight; every gap but one (SLSQP, `features_11_s1`)
  is above 0.015. auglag, the default, returns such a point on 6 of its 9
  verified truncated fits. It never happens on the 105 untruncated designs.
  An unscaled, untruncated Laplace fit is a convex problem (`|h|`, `−log h′`
  and log-concave censored terms, with `h` linear in θ), so a verified point
  there is a global minimum.
- **The lower point sits on the kink.** Of the 30 lowest candidates whose
  point was captured, 25 have 1–3 exact rows within 1e-8 of `h = 0` (smallest
  `|h|` 1.5e-14 to 1.6e-9). The other 5 are trust-constr points with smallest
  `|h|` 7.6e-6 to 1.2e-4, approaching the kink. Every returned verified point
  is far from it (smallest `|h|` ≥ 0.32): a smooth stationary point in a worse
  basin.
- **The library calls most of those lower points `rejected`.** 29 of the 32
  lowest candidates fail the first-order gates at every activity threshold;
  only 3 carry the `unverified: Laplace exact-row kink` reason.
  `laplace_differentiable` treats a row as on the kink only when `|h|` is
  within summation roundoff of 0, so a point at `|h| ≈ 1e-11` goes through the
  smooth gate and fails it, which reports a demonstrated failure.

## Decision

- **A. Rank kink fits by F first** was rejected. On these 32 fits it would
  return a point the library calls `rejected` in place of a verified one, and
  every failure retry would still run, because a kink point never ends them.
- **B. A nonsmooth first-order certificate** was adopted as the direction.
  Exact rows inside the gate's activity thresholds are treated as kink rows,
  like active inequality rows, and Clarke stationarity, `0 ∈ ∇F_smooth +
  Σ wᵢ [−1, 1] ∇hᵢ − Aᵀμ`, is checked as an LP. A kink point that passes would
  be `verified`, so the unchanged ranking compares it by F against the smooth
  verified point. Whether these kink points are Clarke stationary is open. As
  with ADR 0009 and 0011, it starts test-side:
  [Can a Clarke-stationarity certificate accept Laplace kink points?](https://github.com/RMKruse/mltpy/issues/268)
  The `rejected` label on near-kink points is part of that ticket, not an
  interim fix, so verdicts move once.
- **C. Document only** was not chosen.

The 5 trust-constr candidates off the band are not helped by a kink
certificate. They stay in the map's fog, to revisit after the certificate
ticket.
