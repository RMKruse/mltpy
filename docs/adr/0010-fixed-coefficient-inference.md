# ADR 0010 — Fixed coefficients: zero covariance, no interval

**Date:** 2026-11-20

**Status:** Accepted

**Contract:** the resolution of [What should a profile interval be for a coefficient fixed by lower/upper?](https://github.com/RMKruse/mltpy/issues/223)

**Implementation:** [Fixed coefficients are not estimated: pin-aware covariance, nan intervals and free-only degrees of freedom](https://github.com/RMKruse/mltpy/issues/231), [Constraint rows that touch only fixed coefficients are validated and dropped](https://github.com/RMKruse/mltpy/issues/232), [Profile intervals respect fixed coefficients](https://github.com/RMKruse/mltpy/issues/233)

## Context

`OptimizerConfig.lower`, `upper` and `fixed_params` set coefficients before
fitting, but inference treated them as estimated. On a BoxCox order-4 fit with
`lower=-3.0` (seed 8917, n = 120, at `01e38b5`), on all three solvers:

- `vcov()` inverted the full Hessian. θ0 got an SE of 0.177, and the free SEs
  were inflated: 0.484 for θ1 against R's 0.383.
- The Wald interval for the fixed θ0 was `[-3.347, -2.653]`.
- The profile on θ0 raised the pin-conflict `ValueError`, and `parm=None`
  aborted the whole call.
- AIC counted the pin: 486.647 against R's 484.647.

The profile refit also replaced a user's `fixed_params` with its own pin, so
it profiled a larger model and reported "better solution found". A user fit with
two equal adjacent fixed coefficients was always `inconclusive`: the
monotonicity row between them is a constant `0 ≥ 0` row, dependent on the pins.

R `mlt` 1.8.4 with `fixed=` returns a `vcov` for the free parameters only,
`NA NA` in `confint` for a fixed row (with or without `parm`), and a `logLik` df
that excludes fixed coefficients. Its free SEs equal `(Pᵀ H P)⁻¹` on the free
coordinates to 6 digits. `profile.tram` (`tram` 1.4.7) fails on any pinned fit,
so R offers no profile reference.

## Decision

1. **Fixed coefficient** (`GLOSSARY.md`): any coefficient set through `lower`,
   `upper` or `fixed_params`. Every rule below applies to all three.
2. **Covariance.** `vcov()` conditions on the fixed coefficients in every
   `regularize` mode: `V = P (Pᵀ H P)⁻¹ Pᵀ`, where `P` selects the free
   coordinates. This equals the top-left block of the bordered KKT inverse
   with the pins as equality rows. The `(p+q, p+q)` shape aligned with
   `theta_` is kept, and fixed rows and columns are exactly zero, so a fixed
   coefficient's SE is 0. The free block equals R's `vcov`.
3. **Intervals.** `confint` returns `[nan, nan]` for a fixed coefficient for
   Wald and profile alike, with an explicit `parm` and with `parm=None`. It
   runs no refit and emits no warning. Under `parm=None` this silent `nan`
   differs from an inner-fit failure, which is `nan` with a
   `ConvergenceWarning`.
4. **Degrees of freedom** count only free coefficients (`n_free_params_`,
   `aic`, `bic`).
5. **`wald_test`** raises `ValueError` for a restriction row whose non-zeros all
   fall on fixed coefficients: a hypothesis about a constant is not testable.
6. **Profiles.** Each refit carries every user pin plus its own. For a free
   coefficient, the interval is the likelihood-ratio set inside the parameter
   space. Where monotonicity with a fixed basis coefficient c bounds the range,
   the bracket stops at c, and c is the endpoint when the likelihood ratio at c
   is still below χ²₁. No warning is given, as for coefficients tied by active
   monotonicity rows.
7. **Constant rows.** A constraint row that touches only fixed coefficients is
   validated, then dropped. This is an exact presolve: the feasible set is
   unchanged.
8. **Every coefficient fixed** (#243, decided with RMKruse on 2026-12-06).
   When the pins cover every coefficient, `optimize()` evaluates the pinned
   point, as R `mlt(fixed=)` does (convergence 0, `logLik` at the pins, df 0).
   This holds on every solver and for every pin source. θ is exactly the pins.
   No iterative solve, exploration start or failure retry runs. The gate
   certifies θ on full θ with the pins as equality rows. The result fields
   are the same on all solvers: `n_iter = 0`, one search record and no
   backend diagnostics. A nonfinite likelihood at the pins raises
   `RuntimeError`, as a fit with no usable candidate does. Before this
   decision, the `fixed_params` reduction on SLSQP and trust-constr gave
   SciPy an empty vector, which aborted the process. That included profile
   refits of the only free coefficient.

## Considered options

- **`NaN` rows and columns in `vcov`** (R's "not estimated"). Rejected: they
  poison `J V Jᵀ` in `confband` (`NaN·0 = NaN`), so every consumer would have to
  slice them out.
- **A free-only `vcov` shape, as in R.** Rejected: it breaks alignment with
  `theta_` for every consumer.
- **A degenerate `[c, c]` interval.** Rejected: it reads as an estimate known
  with certainty, and R reports `NA`.
- **`ValueError` for an explicit `parm` on a fixed index.** Rejected: R returns
  `NA` either way, and `parm=None` must not abort.
- **Stopping the profile bracket an ε inside c.** Rejected: it is an
  approximation, and it leaves user fits with equal adjacent pins
  `inconclusive`.

## Consequences

- **Intentional differences from R.** A fixed coefficient's SE is 0 where R
  has no entry, and `vcov()` keeps the full shape. Intervals and df match R.
- **Pinned fits change.** Their SEs, Wald intervals, `confband`,
  `sandwich_vcov`, `wald_test`, AIC/BIC and profiles change. Fits without fixed
  coefficients are unchanged, and the `tram` classes set no pins.
- **Fits with equal adjacent fixed coefficients become verifiable.**
- **A violated constant row raises.** `optimize()` raises `ValueError`
  (`ConstantRowError`) before solver setup when the pins break a row they fix
  entirely, such as `lower` below the exponential support floor. R's
  `.mlt_setup` drops the row without checking it (#232). A profile refit
  pinned there is an inner-fit failure, as before.
- **Profile intervals near a fixed coefficient** can end exactly at c, a
  boundary where χ²₁ calibration is only nominal, as it already is for
  active monotonicity ties.
- **An all-fixed fit is evaluated, not optimised** (Decision 8). Its
  inference is defined by Decisions 2–4: a zero `vcov()`, `[nan, nan]`
  intervals and df 0. R's `vcov()` and `confint()` instead fail on the
  0 × 0 Hessian.
- **Other single-coefficient bounds remain open.** Profile brackets at bounds
  such as the exponential support floor on θ0 are not decided here.
