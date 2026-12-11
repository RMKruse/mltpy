# ADR 0013 — Truncated fits start from the data-driven start

**Date:** 2026-11-23

**Status:** Accepted

**Contract:** the resolution of [Should the package start be R's data-driven .mlt_start?](https://github.com/RMKruse/mltpy/issues/234), on the evidence of `research/truncated-search-default/` (section "#234"). Amends [ADR 0007](0007-truncated-search-default.md).

**Implementation:** [Truncated fits start from the data-driven start](https://github.com/RMKruse/mltpy/issues/239)

## Context

Every mltpy fit starts from the *linear start*: increasing, equally spaced
basis coefficients with zero shift and scale coefficients, chosen without
looking at the responses. R `mlt` starts every fit from `.mlt_start`. That is a
least-squares fit of the model matrix to the base quantiles of the weighted
empirical CDF, minus the offset. It is subject to the monotone rows tightened by
√eps and has a ridge of 1e-8.

For a convex fit the start changes the path, not the optimum. Truncated fits
are not convex (ADR 0007), and there the start decides the basin. On `f337eb0`
the 62 truncated spread cases of the solver corpus were run from both starts
with every solver. The data-driven start was a throwaway port, checked against
R to ≤ 1.5e-11. A miss is a point that is not independently accepted, or more
than 0.01 above the best accepted F of the case:

| Solver | Linear K = 1 | Data-driven K = 1 | Linear K = 5 (today) | Data-driven K = 5 |
|---|---|---|---|---|
| auglag: misses / raises | 34 / 4 | 1 / 0 | 26 / 0 | 1 / 0 |
| SLSQP | 32 / 0 | 1 / 0 | 22 / 0 | 3 / 0 |
| trust-constr | 28 / 6 | 12 / 7 | 22 / 6 | 12 / 5 |

- **The witness `features_27_s1`.** From the data-driven start, all three
  solvers verify the lower basin (−0.335037) in one attempt. From the linear
  start, auglag and SLSQP verify the shallow one (−0.302664).
- **Perturbations add nothing measurable.** Four perturbations of the
  data-driven start gain nothing over the start alone. Their extra misses are
  the same basin graded inconclusive instead of accepted.
- **One counterexample, `features_29_s0`.** The data-driven start settles 0.0147
  worse there for every solver, while the linear start alone reaches the better
  basin for auglag and trust-constr.
- **Both starts together.** Picking per case the better of the two K = 1 runs
  leaves 0, 1 and 10 misses.
- **trust-constr.** Its remaining failures are exponential designs with
  covariates and many support rows, and six of its seven raises also occur from
  the linear start. They belong to ADR 0012, not to the start.
- **Untruncated fits.** On the 9 untruncated exact unscaled corpus cases, both
  starts give the same F within 3e-13.

## Decision

1. **Scope.** The package start of a truncated fit (ADR 0007's rule) whose
   positive-weight responses are all exact is the *data-driven start*. Every
   other fit keeps the linear start, bit for bit. That covers censored
   truncated fits, all untruncated fits (scaled ones included) and the
   interaction path. Truncation with scaling or an interaction basis is
   already rejected, so the covered fits are shift-only or covariate-free.
2. **The data-driven start.** It reproduces R's `.mlt_start` before any lift:
   - the weighted ECDF of the exact responses, ignoring truncation bounds as R
     does, normalised so the largest response gets exactly 1;
   - the log-space base quantile minus the offset, with nonfinite rows dropped;
   - the least squares under the monotone rows, solved exactly as bounded least
     squares in increments `θ_b = cumsum(δ)`, `δ_k ≥ √eps`.

   R's quadprog retry loop and `coneproj` fallback are not ported.
3. **Pins and support rows.** The pins are then set, and the start is projected
   with the existing exploration-start projection, which also lifts it onto
   exponential support rows. R moves fixed coefficients into the offset and
   fits the free ones; this projection is a documented divergence for
   `fixed_params`. If no row has a finite quantile, or the projected start is
   infeasible, the package start is the linear start.
4. **Search set.** The default K = 5 and its seed stay. When the package start
   is the data-driven start, the exploration starts are, in order:
   - the data-driven start;
   - the linear start;
   - perturbations of the data-driven start, taking the radius cycle from its
     beginning (0.1, 0.1, 1).

   Failure retries perturb the data-driven start. A caller-supplied start adds
   no linear start.
5. **Anchor.** Verification stays anchored at the linear start. Only nonlinear
   support rows use the anchor, and no truncated fit has them, so every
   certificate is unchanged.

## Consequences

- **Intentional default change.** Covered truncated fits may return a different
  and usually better verified θ. On the corpus they ran faster (auglag 95 s →
  60 s at K = 5) and may warn differently. No deprecation period, for ADR 0007's
  reason: one would keep returning silently worse distributions.
- **Two start rules.** mltpy follows R's start rule only where the start decides
  the answer. Elsewhere R and mltpy start from different points and reach the
  same optimum. The `ll_trunc_*` R fixtures are right-censored and keep the
  linear start.
- **The SLSQP limitation in ADR 0007 retires.** It was a property of the linear
  start (ADR 0007 amendment, #234).
- **The linear start stays in the set** to catch `features_29_s0`-type cases.
  The cost is one perturbation.
- **Known gaps, left open on the map.** Censored truncated fits need a Turnbull
  NPMLE in R; for right censoring alone that is Kaplan–Meier. Untruncated scaled
  fits are non-convex but have no witness of start dependence. *(Ruled out of
  scope on 2026-12-07; a fresh effort if a witness appears.)*

## Implementation record (2026-12-04, [#239](https://github.com/RMKruse/mltpy/issues/239))

The decision is implemented as written. On the 62 truncated corpus cases at
the default, against `v0.6.0` (`21fc60f`, with ADR 0012), misses fall from 26
to 0 (auglag), 22 to 3 (SLSQP) and 19 to 8 (trust-constr), and nothing newly
raises. Six (case, solver) pairs verify a basin 2e-4 to 1.4e-3 nats per unit
weight worse than before, inside the 0.01 miss threshold. Each better basin
was reached only from a perturbation of the linear start, which Decision 4
no longer draws. Decided with RMKruse: the start set stays as decided, and
these six are recorded rather than retuned on the corpus they are measured
on. The decision evidence without the linear start had 8–10 such pairs per
solver. Evidence: `research/truncated-data-driven-start/`.
