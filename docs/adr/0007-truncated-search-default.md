# ADR 0007 — Truncated fits default to a five-start search

**Date:** 2026-11-18

**Status:** Accepted

**Contract:** decisions 1–3, 5–9 and 11 of [Choose the initialization and multistart policy for truncated fits](https://github.com/RMKruse/mltpy/issues/184#issuecomment-6614842941), amended by the [witness and warning decisions](https://github.com/RMKruse/mltpy/issues/209#issuecomment-6989926583)

**Implementation:** [Truncated fits default to a five-start best-known search](https://github.com/RMKruse/mltpy/issues/209)

## Context

An untruncated fit with a log-concave base distribution has an objective that
is convex in θ. Truncation adds the normaliser `−log(F(h(b)) − F(h(a)))` to each
truncated row. That term is not convex, and truncated fits have certified
competing local minima. In the audit witness `features_27_s1`, two regular
constrained local minima lie 0.032 nats per observation apart (F = −0.335037
and −0.302664). From the same package start, SLSQP reaches the upper one and
trust-constr the lower. Failure retries cannot help: they run only after a
failure, and in 57 of 60 corpus runs that ended at least 1e-3 worse than the
best accepted value, attempt 0 had succeeded.

## Decision

1. **Scope.** A fit is *truncated* when some row with positive weight has a
   finite truncation bound. Infinite bounds and zero-weight rows add nothing to
   the objective. Truncation combined with scaling or an interaction basis is
   rejected before this point, so the covered fits are truncated shift-only or
   covariate-free fits.
2. **Default.** `OptimizerConfig.search_budget` and `random_state` default to
   `"auto"`. A truncated fit runs K = 5 exploration starts with the fixed seed
   `0`. Every other fit runs K = 1 and draws a fresh, recorded seed, so its
   results and cost are unchanged. An explicit integer K or seed overrides the
   default; `random_state=None` draws and records a fresh seed on any fit.
   The seed `0` was fixed before any witness result was consulted and was
   not tuned.
3. **Starts and retries.** The starts are the package start plus four
   perturbations at radii 0.1, 0.1, 1 and 1, which is the audit's calibrated
   set (#208). They draw from a child generator spawned
   from the fit's RNG. Failure retries keep the fit's own stream, so they are
   exactly the K = 1 retries, and a search never loses a retry that the
   single-start fit would make. With a shared stream, the starts consumed the
   retries' draws: auglag on corpus case `features_28_s0` stalled unverified
   at all five starts, and the shifted retries no longer verified the basin
   that the K = 1 retries had verified.
4. **Warning.** `fit()` emits `CompetingSolutionsWarning` when the search finds
   two or more distinct verified objective values, meaning some verified
   candidate lies more than 1e-4 nats per unit weight above the best-known
   solution. The test is not the runner-up gap `v₍₂₎ − v₍₁₎`, which is `0`
   whenever two starts reach the best basin. On the witness that gap silences
   the warning for trust-constr on 82 of 100 seeds, although 99 of 100 find two
   basins. The message says "competing local minima or weakly identified
   directions" and does not claim which. The 1e-4 threshold separates
   same-basin differences, about ‖∇F‖²/(2λ_min) ≤ 5e-5 at the 1e-6 stationarity
   gate, from the smallest certified basin gap, 0.032.
5. **R parity.** Parity is judged on equivalent problems. A strictly lower
   verified NLL than R's is a documented divergence; a higher one is an mltpy
   search failure.

## Consequences

- **Intentional default change, no deprecation period.** Existing truncated fits
  may return a different, better verified θ, take about five times as long, and
  warn. A deprecation period would keep returning silently worse
  distributions.
- **SLSQP limitation.** Around the package start, SLSQP's five starts reach the
  witness's lower basin for only some seeds: 11 of 100 on the final
  implementation, 6 of 100 with the shared stream. It reaches the lower basin
  only from the radius-1 starts. With the default seed it returns the best
  basin it found, which is no worse than the single start. Wider radii raise
  the hit rate to about one half, but changing them would rest on one case and
  is not adopted. The witness criterion for SLSQP is therefore "no worse than
  K = 1, with correct diagnostics"; trust-constr keeps the full criterion.
- **auglag.** On the witness, auglag raises at K = 1 and, under the default,
  raises or returns an unverified point for most seeds (28 of 100 raise). These
  failures come from likelihood-domain defects
  ([#182](https://github.com/RMKruse/mltpy/issues/182)) and are reported, never
  counted as a pass. *(Superseded on the cause: the failures come from the
  package start, not the likelihood domain. See the #224 amendment.)*
- **No global claim.** The best-known solution is the lowest verified NLL of a
  finite search. `converged=True` still means verified local first-order
  convergence.
- **Profile refits** stay local warm starts with K = 1 (#184 decision 10).

## Evidence

Corpus: the 62 truncated cases of the mandatory solver corpus with a spread
of accepted objectives, K = 1 (seed 0) before and the default after, each
point checked by the independent oracle. A *miss* is a point that is not
independently accepted, or more than 0.01 worse than the best accepted value
of the case. No case regressed to a worse verified objective, and none
newly raised.

| Solver | Misses | Verified | Accepted | Raises | Improved by > 1e-4 | Warns |
|---|---|---|---|---|---|---|
| SLSQP | 19 → 10 | 55 → 56 | 54 → 59 | 0 → 0 | 13 | 22 |
| trust-constr | 15 → 9 | 53 → 54 | 52 → 53 | 6 → 6 | 21 | 34 |
| auglag | 35 → 28 | 27 → 35 | 31 → 37 | 12 → 5 | 2 | 3 |

The R left-truncated, right-censored reference fit (`reference/ll_trunc_*`)
matches R's log-likelihood or exceeds it on every solver.

Cost: wall time of one fit and its tracemalloc peak, on two-sided truncated
designs (`intercept`: the witness generator at size n; `shift`: the same with
two covariates). This is a measurement, not a budget. Time grows 1.7–8.3×,
about 5× typically, and peak memory does not change, because the search keeps
only the start vectors. F is NLL/n; "raises" means no finite, feasible
candidate.

| Design | n | Solver | Time K=1 → K=5 (s) | Ratio | Peak MiB K=1 → K=5 | F K=1 → K=5 |
|---|---|---|---|---|---|---|
| intercept | 100 | auglag | 2.85 → 6.57 | 2.3× | 0.1 → 0.1 | raises → −0.301862 (unverified) |
| intercept | 100 | slsqp | 0.03 → 0.17 | 5.1× | 0.1 → 0.1 | −0.302664 → −0.306275 |
| intercept | 100 | trust-constr | 0.06 → 0.40 | 6.4× | 0.1 → 0.1 | −0.335037 → −0.335037 |
| intercept | 1,000 | auglag | 4.01 → 9.99 | 2.5× | 0.8 → 0.9 | raises → −0.323367 (unverified) |
| intercept | 1,000 | slsqp | 0.03 → 0.17 | 5.7× | 0.9 → 0.9 | −0.323614 → −0.325294 |
| intercept | 1,000 | trust-constr | 0.06 → 0.53 | 8.3× | 0.9 → 0.9 | −0.330838 → −0.330838 |
| intercept | 10,000 | auglag | 2.25 → 15.25 | 6.8× | 8.2 → 8.2 | −0.343979 → −0.343979 |
| intercept | 10,000 | slsqp | 0.08 → 0.42 | 5.3× | 8.2 → 8.2 | −0.343979 → −0.345645 |
| intercept | 10,000 | trust-constr | 0.14 → 0.93 | 6.9× | 8.2 → 8.2 | −0.343056 → −0.345645 |
| shift | 100 | auglag | 2.80 → 6.43 | 2.3× | 0.2 → 0.2 | raises → raises |
| shift | 100 | slsqp | 0.04 → 0.22 | 5.0× | 0.1 → 0.1 | −0.351756 → −0.357260 |
| shift | 100 | trust-constr | 0.08 → 0.48 | 6.4× | 0.1 → 0.1 | −0.362451 → −0.399224 |
| shift | 1,000 | auglag | 10.67 → 18.48 | 1.7× | 1.0 → 1.0 | −0.346777 (unverified) → same |
| shift | 1,000 | slsqp | 0.05 → 0.24 | 4.8× | 1.0 → 1.0 | −0.363347 → −0.363347 |
| shift | 1,000 | trust-constr | 0.10 → 0.49 | 4.7× | 1.0 → 1.0 | −0.364332 → −0.369938 |
| shift | 10,000 | auglag | 2.83 → 14.47 | 5.1× | 9.4 → 9.4 | −0.380780 → −0.380780 |
| shift | 10,000 | slsqp | 0.13 → 0.63 | 4.8× | 9.4 → 9.4 | −0.380780 → −0.380780 |
| shift | 10,000 | trust-constr | 0.32 → 1.31 | 4.1× | 9.4 → 9.4 | −0.380780 → −0.383117 |

auglag's raises and unverified points on these designs are the
likelihood-domain failures noted above; the search does not cure them.
*(Superseded on the cause; see the #224 amendment.)*

Scripts and raw results: `research/truncated-search-default/`.

## Amendment (2026-11-20, [#224](https://github.com/RMKruse/mltpy/issues/224)) — auglag's failures come from the package start

The decision above is unchanged, and so is the default solver: truncated fits
keep auglag, with no switch to trust-constr and no solver fallback. What
changes is the recorded cause of auglag's failures.

- **Not the likelihood domain.** On the witness, every auglag attempt stops at
  its cap of 50 outer iterations, 4–7e-6 infeasible. The restart loop discards
  it as unusable, so no polish runs, and the fit raises. R's own cap
  (`itmax = 1000`) cures none of the six raising corpus cases at K = 5.
- **The package start.** The package start ignores the responses. R's
  `alabama::auglag` fails from it too: it reports convergence at F = −0.2579, a
  nearly flat h. R `mlt` reaches the lower basin, −0.335037, because it starts
  from `.mlt_start`, a constrained least-squares fit to the empirical
  distribution. From that start, auglag, trust-constr and SLSQP each verify the
  lower basin in a single attempt. SLSQP's witness limitation above is therefore
  also a property of the package start.
- **Corpus.** These counts come from a throwaway port of R's start for exact
  responses. On the 62 cases at K = 5, R's start takes misses from 27 to 2 for
  auglag, from 22 to 2 for SLSQP and from 22 to 12 for trust-constr; auglag's
  raises fall from 5 to 0. R's start is not better everywhere: on
  `features_29_s0` every solver settles 0.0147 worse from it than from the
  package start.

The tables above remain the `0dcab8d` record. After the active-set polish
(ADR 0008, `faa6edf`), auglag's corpus misses fall from 28 to 20, and the
witness is unchanged. Evidence: `research/truncated-search-default/` (section
"#224"). Whether the package start becomes R's start is open:
[Should the package start be R's data-driven .mlt_start?](https://github.com/RMKruse/mltpy/issues/234)

## Amendment (2026-11-23, [#234](https://github.com/RMKruse/mltpy/issues/234)) — the data-driven start and a re-centred set

[ADR 0013](0013-truncated-data-driven-start.md) makes R's data-driven start the
package start of truncated fits whose positive-weight responses are all exact.
For those fits, decision 3's start set becomes:

- the data-driven start;
- the linear start (the package start above);
- perturbations of the data-driven start, taking the radius cycle from its
  beginning (0.1, 0.1, 1 at K = 5).

Failure retries perturb the data-driven start. K = 5, the seed, the warning,
the scope rule and profile refits are unchanged. So is every other fit,
including censored truncated fits.

- **SLSQP limitation retired.** From the data-driven start, SLSQP verifies the
  witness's lower basin in one attempt. Once ADR 0013 is implemented, SLSQP
  takes the full witness criterion *(implemented with #239)*.
- **Two corrections to the #224 evidence.**
  - Its R-start "K = 1" runs were K = 5: `search_budget="auto"` resolves to 5
    on a truncated fit even with an explicit seed.
  - Its port divided the weighted ECDF by `w.sum()` instead of R's sum of
    per-value sums. On the 14 weighted cases the largest response then got
    1 − 3e-16 instead of exactly 1, and its huge finite quantile dominated the
    least squares.

  The amendment table above stands only as the #224 record. The #234
  re-measurement on `f337eb0` gives, at K = 5 from the corrected data-driven
  start, misses 26 → 1 for auglag, 22 → 3 for SLSQP and 22 → 12 for
  trust-constr, with auglag raising on none of the 62 cases.
