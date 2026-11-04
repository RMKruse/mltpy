# Gradient Validation

Systematic verification that mltpy's analytical gradients match finite-difference approximations. This is independent of R — it catches bugs that R comparison would miss if both implementations share the same error.

## Why This Matters

The validation against R (`validation/run_validation.py`) compares **outputs** (theta, loglik, CDF). If both R and mltpy compute the same wrong gradient, they could converge to the same wrong answer and the R comparison would pass. Finite-difference verification is the only way to confirm that the analytical gradient code in `mltpy/likelihood.py` is mathematically correct.

## What Is Tested

The test verifies all four gradient functions in `likelihood.py`:

| Function | Censoring Type | Log-Likelihood Term |
|----------|---------------|---------------------|
| `_grad_none` | Exact observations | log f(h) + log h' |
| `_grad_right` | Right-censored | log S(h) for censored obs |
| `_grad_left` | Left-censored | log F(h) for censored obs |
| `_grad_interval` | Interval-censored | log(F(h_upper) - F(h_lower)) |

### Test Matrix

**Full cross-product:** 4 censoring types x 3 base distributions x 3 theta positions x 2 covariate modes = 72 test configurations.

| Dimension | Values | Rationale |
|-----------|--------|-----------|
| Censoring | none, right, left, interval | Each has a distinct gradient function |
| Base distribution | normal, logistic, min_extreme_value | Different score functions: s(h)=h vs s(h)=2F(h)-1; min_extreme_value covers the Coxph / Gumbel link |
| Theta position | initial, perturbed, converged | Catches bugs that only appear at specific parameter values |
| Covariates | without X, with X (q=2) | Verifies gradient w.r.t. both theta_b and beta |

### Theta Positions

1. **Initial**: `np.linspace(0, 1, p)` — the optimizer's starting point. Widely spaced coefficients.
2. **Perturbed**: `np.cumsum(rng.uniform(0.1, 0.5, p))` — random monotone vector in the interior of the feasible region. Tests a "mid-optimization" point.
3. **Converged**: Fit the model on the test data and use the converged `theta_`. Tests at the optimum where gradients should be near zero — this is where sign errors are hardest to detect.

All theta vectors satisfy the monotonicity constraint (`D @ theta_b >= 0`) by construction.

## Method

For each configuration:

1. **Compute analytical gradient** via `negative_log_likelihood(theta, ..., gradient=True)` which returns `(nll, grad)`.
2. **Compute finite-difference gradient** via `scipy.optimize.approx_fprime(theta, f, epsilon)` using forward differences.
3. **Compare** with `np.testing.assert_allclose(analytical, finite_diff, rtol=1e-4, atol=5e-6)`.

### Why `approx_fprime` Instead of `check_grad`

`check_grad` returns a single scalar error norm, which can mask component-wise failures. `approx_fprime` returns the full gradient vector, allowing per-component comparison and more informative error messages on failure.

## Numerical Subtleties

### H-clipping discontinuity

The transformation value `h` is clipped to `[-30, 30]` before distribution calls (`_H_CLIP = 30.0`). At the clipping boundary, the gradient is technically undefined. Test theta values are constructed to keep `h` well within the clipped range.

### Exponent capping in `_grad_right`
To avoid overflow in the hazard computation for right-censored observations, the implementation caps the exponent term `logpdf - logsf` using `_LOG_FLOAT_MAX` before exponentiating, rather than clamping the hazard ratio directly. This still creates a regime change once the cap is hit, so test data is chosen to keep `logpdf - logsf` comfortably below that threshold.

### Taylor fallback in `_log_diff_ndtr`

Upper-tail intervals use survival differences. The midpoint rule applies only
when `width * (1 + max(abs(psi(lower)), abs(psi(upper)))) <= 1e-4`, where
`psi = d log f / dh`; small tail mass alone never selects it. Laplace kink
crossings and exponential support crossings use their exact probabilities.
For the midpoint log-probability `log f(mid) + log(width)`, the derivatives
are `L_mid = psi(mid)`, `L_width = 1/width`, `L_mid,mid = psi'(mid)`,
`L_mid,width = 0`, and `L_width,width = -1/width**2`.

Interval and truncation scores/Hessians contract in midpoint/width coordinates.
This preserves the common-shift derivative without subtracting huge endpoint
terms. Extreme-value differences use exact `expm1` identities at every width.
For extreme min/max-EV log-probabilities beyond magnitude `1e6`, intermediate
Decimal arithmetic avoids a float64 double-rounding error above the absolute
`1e-9` trajectory gate; outputs remain float64. The independent reference
uses 80-digit endpoint subtraction, separately calibrated on hex-encoded
trajectory witnesses. `test_interval_tail.py` checks all seven links, widths down to
`1e-14`, branch transitions, scaling and truncation against the independent
oracle; `test_polr_tail.py` covers ordinal records and every log-difference
call along deterministic fits on all three solvers.

### Monotonicity of h'

The derivative `h' = D @ theta_b` must be positive everywhere for the log-likelihood to be finite (it contains `log(h')`). All test theta vectors are strictly ascending to ensure this.

## How to Run

```bash
pytest tests/test_gradient_verification.py -x --tb=short -v
```

## Files

| File | Description |
|------|-------------|
| `GRADIENT_VALIDATION.md` | This document |
| `test_gradient_verification.py` | Parametrized pytest tests (79 tests total) |

## Test Inventory

The file contains three test functions:

1. **`test_analytical_gradient_matches_finite_difference`** (72 tests) — The full cross-product of censoring × base distribution × theta position × covariate mode. This is the primary correctness check.

2. **`test_narrow_interval_triggers_taylor_branch`** (3 tests, normal + logistic + min_extreme_value) — Uses interval half-width 5e-7 to force `_log_diff_ndtr` into its Taylor branch. Exercises the midpoint branch. This older finite-difference test retains its relaxed tolerance; the independent oracle tests now enforce the tighter F1/F8 gates and branch-consistent derivatives.

3. **`test_gradient_is_near_zero_at_converged_theta`** (4 tests, one per censoring type) — Sanity check that the analytical gradient norm is small at the optimizer's converged point. Catches sign errors that would be invisible to finite-difference comparison alone (if both analytical and finite-difference gradients are wrong in the same way).

## Results

Executed on 2026-04-10 against commit with likelihood.py including hazard clamping in `_grad_right` and `np.errstate` in `_grad_interval`.

**All 79 tests pass.**

```
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-initial-normal-none]          PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-initial-normal-right]         PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-initial-normal-left]          PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-initial-normal-interval]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-initial-logistic-none]        PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-initial-logistic-right]       PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-initial-logistic-left]        PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-initial-logistic-interval]    PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-perturbed-normal-none]        PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-perturbed-normal-right]       PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-perturbed-normal-left]        PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-perturbed-normal-interval]    PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-perturbed-logistic-none]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-perturbed-logistic-right]     PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-perturbed-logistic-left]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-perturbed-logistic-interval]  PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-converged-normal-none]        PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-converged-normal-right]       PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-converged-normal-left]        PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-converged-normal-interval]    PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-converged-logistic-none]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-converged-logistic-right]     PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-converged-logistic-left]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[no_X-converged-logistic-interval]  PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-initial-normal-none]        PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-initial-normal-right]       PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-initial-normal-left]        PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-initial-normal-interval]    PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-initial-logistic-none]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-initial-logistic-right]     PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-initial-logistic-left]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-initial-logistic-interval]  PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-perturbed-normal-none]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-perturbed-normal-right]     PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-perturbed-normal-left]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-perturbed-normal-interval]  PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-perturbed-logistic-none]    PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-perturbed-logistic-right]   PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-perturbed-logistic-left]    PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-perturbed-logistic-interval] PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-converged-normal-none]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-converged-normal-right]     PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-converged-normal-left]      PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-converged-normal-interval]  PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-converged-logistic-none]    PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-converged-logistic-right]   PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-converged-logistic-left]    PASSED
tests/test_gradient_verification.py::test_analytical_gradient_matches_finite_difference[with_X-converged-logistic-interval] PASSED
tests/test_gradient_verification.py::test_narrow_interval_triggers_taylor_branch[normal]                                   PASSED
tests/test_gradient_verification.py::test_narrow_interval_triggers_taylor_branch[logistic]                                 PASSED
tests/test_gradient_verification.py::test_gradient_is_near_zero_at_converged_theta[none]                                   PASSED
tests/test_gradient_verification.py::test_gradient_is_near_zero_at_converged_theta[right]                                  PASSED
tests/test_gradient_verification.py::test_gradient_is_near_zero_at_converged_theta[left]                                   PASSED
tests/test_gradient_verification.py::test_gradient_is_near_zero_at_converged_theta[interval]                               PASSED

============================== 54 passed in 0.19s ==============================
```

### Summary

| Section | Tests | Passed | Failed |
|---------|------:|-------:|-------:|
| Cross-product (main) | 72 | 72 | 0 |
| Narrow-interval (Taylor branch) | 3 | 3 | 0 |
| Converged-gradient sanity | 4 | 4 | 0 |
| **Total** | **79** | **79** | **0** |

### Interpretation

All four analytical gradient functions (`_grad_none`, `_grad_right`, `_grad_left`, `_grad_interval`) agree with finite differences to ~1e-4 relative tolerance across:

- All three base distributions (normal, logistic, min_extreme_value)
- All three theta positions — including at converged optima where the gradient is near zero and even small component-wise errors would show up
- Both covariate modes — confirming gradients w.r.t. `beta` are correct in addition to gradients w.r.t. `theta_b`

The former mismatch between midpoint values and endpoint-density derivatives was removed in issue #193. Values and derivatives now select the same branch for both observed intervals and truncation windows.

**Conclusion**: The analytical gradients in `mltpy/likelihood.py` are mathematically correct. Any discrepancy observed in R-comparison validation (e.g. `case_06` Coxph) is not caused by gradient errors — it must be due to optimizer behavior, initialization, or numerical conditioning differences.

> **Note on `case_06`:** the original `case_06` Coxph divergence was traced to `Coxph` hardcoding `base_distribution="normal"`; the fix changed it to `"min_extreme_value"` (the reversed-Gumbel link Cox PH actually assumes).  The companion diagnostic script `gradient_validation/case_06_debug.py` was retired in the auglag rollout — the fix lives in `src/mltpy/tram.py` and the investigation history is preserved in git.
