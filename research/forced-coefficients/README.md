# Forced coefficients and profiles at the feasible range (#262)

Implementation evidence for ADR 0010 Decisions 10 and 11
([#262](https://github.com/RMKruse/mltpy/issues/262), decided in
[#257](https://github.com/RMKruse/mltpy/issues/257)). Base tree `415f049`
(`v0.6.0`); Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, arm64 macOS; R 4.6.1,
`mlt` 1.8.4.

## Implementation decisions taken with RMKruse on 2026-12-07

Decision 10 leaves two cases open; both were decided in the session.

1. **A forced β has no pin value.** A basis coefficient is bounded above only
   by monotonicity, so its range ends at its nearest fixed basis neighbour
   `c_r`, and it is pinned to exactly that value. A β forced by support rows
   (θ0 = 0 with rows `θ0 + β ≥ 1` and `θ0 − β ≥ −1` force β = 1) gets the
   LP midpoint `(lo + hi)/2`. A constant row with a non-zero on a forced pin
   is then checked against the gate's normalised tolerance,
   `(aᵀθ − b)/max(1, |b|, ‖a‖₁) ≥ −1e-8`, not exactly (`forced=` of the
   constraint builders). Rows constant under the user's pins keep the exact
   check.
2. **A failed refit at a range end.** On the support-floor witness the ridge
   SE of 500 clips θ3's first lower bracket point to the end 0. Pinning θ3 = 0
   forces every coefficient to 0, where h′ ≡ 0 and ℓ = −∞, so the refit
   raises. The end is then not an endpoint: the remaining bracket steps bisect
   between the last point with f ≤ 0 and the end until f > 0, and `brentq`
   runs on that bracket. A failure at a bisection point stays an inner-fit
   failure.

## Witnesses (all three solvers)

| | auglag | slsqp | trust-constr |
|---|---|---|---|
| `fixed_params={1: 0.0}` verdict (was `inconclusive`) | verified | verified | verified |
| its log-likelihood (R written-out: −69.396699568283, df 2) | −69.396699568280 | −69.396699568282 | −69.396699568280 |
| θ0 profile interval, χ²₁/(2W) = 0.0480182353 | [0, 0.0480182] | [0, 0.0480182] | [0, 0.0480182] |
| θ3 lower side (was `nan` on slsqp/trust-constr) | 2.886557 | 2.886557 | 2.886557 |

The binary-x witness (both support rows active at θ̂0 = β̂ = 0) gives finite
intervals for every coefficient on every solver. With one covariate of both
signs, offset 0 and `lower=0.0`, β is forced to 0 and every solver verifies
(df 3).

## Bit-for-bit replay (`replay.py`)

24 seeded fits (`random_state=0`), 8 designs × 3 solvers: no linear support
rows with pins (normal interior pin, normal `lower`/`upper`, normal squeezed,
logistic shift pin, scaled exponential with a nonlinear block and a pin), and
linear support rows without pins (unconditional exponential, shift + offset,
scaled collapse). Profiles are replayed on the three designs whose bounds
Decision 11 leaves alone.

    PYTHONPATH=<base src> python replay.py replay_base.json
    PYTHONPATH=src python replay.py replay_change.json
    python replay.py --compare replay_base.json replay_change.json

Result: every fit (θ bytes, log-likelihood, verdict, iterations, message,
fixed indices, df) is identical. One profile differs: on
`normal_interior_pin/slsqp`, θ̂1 = 0.3000000000000001 is one ulp past its fixed
neighbour θ2 = 0.3. The base tree evaluated a refit pinned at θ̂1 itself,
whose pins break monotonicity, and `confint()` raised that `ValueError`. The
change starts the search from the end (Decision 11's rounding rule), and the
interval equals auglag's and trust-constr's to about 1e-12.

## Checker-verdict diff (`suite_verdicts.txt`)

`research/mfcq-library-gate/verdict_log.py` over the whole suite on both
trees, compared per test with
`research/interaction-trust-constr-hessian/suite_verdicts.py` and by θ with
`research/mfcq-library-gate/verdict_diff.py`.

- Test-checker verdicts: identical (345 accepted, 228 inconclusive, 104
  rejected).
- Library verdicts keyed by θ: 0 points moved, 0 left `verified`. Eight LICQ
  records changed fields at the same θ, all in a new test: they are refits
  judged on the row set a forced pin reduces.
- 38 tests differ in their verdict multiset. All are new or rewritten #262
  tests except `test_cdf_is_monotone_hypothesis` (hypothesis draws) and
  `test_infeasible_draws_are_reported_as_not_run`. In the forced-fit tests,
  13 `inconclusive` gate calls (the fit and its failure retries) become 4
  `verified`. The other three pre-existing tests with points in one run only
  (`test_trust_constr_objective_hessian`,
  `test_rank_deficient_exponential_polr_fit_stays_inconclusive`,
  `test_verbose_warns_on_non_convergence`) differ just as much between two
  runs of the same tree: they are unseeded.

## LP cost (`lp_cost.py`)

Exponential, order 6, two normal covariates, offset 0.2, θ6 pinned at 8.0:
6 free basis and 2 shift coefficients, 16 LPs. Median of 5.

| n | build rows | forced set (16 LPs) | one profile range (2 LPs) |
|---|---|---|---|
| 10⁴ | < 1 ms | 0.20 s | 0.036 s |
| 10⁵ | 1 ms | 2.15 s | 0.39 s |

A pinned support-row fit derives the forced set twice, in `optimize()` and in
`fit()` for the fixed indices, so about 0.4 s at 10⁴ and 4.3 s at 10⁵. Fits
without a pin run no LP. A profile adds one range per coefficient.
