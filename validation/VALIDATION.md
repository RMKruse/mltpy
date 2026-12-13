# mltpy Validation Approach

Systematic comparison of mltpy (Python) against R's `mlt`/`tram` packages to verify correctness of the Python implementation. R is treated as ground truth.

## Pipeline

The validation runs in three steps:

```
  R (mlt/tram)                    Python
  ──────────                      ──────
  generate_all_references.R       convert_references.py        run_validation.py
  ─────────────────────────       ─────────────────────        ─────────────────
  Fit models with mlt/tram   -->  Convert CSV to .npy     -->  Fit mltpy models
  Export theta, loglik,           (lossless, 17 sig. digits)   Compare against R
  CDF, PDF, quantiles, hazard                                 Report PASS/FAIL
  as CSV + metadata.json
```

**Requirements**: R with packages `mlt`, `basefun`, `variables`, `tram`, `survival`, `jsonlite`. Python with `numpy`, `scipy`, and `mltpy`.

## Test Case Coverage

29 cases across 19 scenarios, covering all model types, censoring mechanisms, sample sizes, Bernstein polynomial orders, base distributions, and covariate combinations.

| Case | Model | Censoring | n | Order | Support | Data source | Notes |
|------|-------|-----------|---|-------|---------|-------------|-------|
| case_01 (6 cases) | MLT | None | 200, 1000 | 4, 6, 8 | [0, 1] | Uniform(0.02, 0.98) | Baseline: uncensored, varying complexity |
| case_02 (4 cases) | MLT | Right | 200, 1000 | 4, 6 | [0, 5] | Exp(rate=2), ~58% censored | Right censoring with moderate-to-heavy rates |
| case_03 (2 cases) | MLT | Left | 200 | 4, 6 | [0, 6] | N(3, 1), 30% left-censored | Detection threshold censoring |
| case_04 (2 cases) | MLT | Interval | 200 | 4, 6 | [2, 8] | N(5, 1), width ~0.1 | All observations interval-censored |
| case_05 | BoxCox | None | 200 | 6 | [0.01, 10] | LogNormal | tram::BoxCox (normal base distribution) |
| case_06 | Coxph | Right | 200 | 6 | [0.01, 8] | Exp(rate=1), ~55% censored | tram::Coxph (min_extreme_value base distribution) |
| case_07 | Colr | None | 200 | 6 | [-1, 5] | Logistic(2, 0.5) | tram::Colr (logistic base distribution) |
| case_08 | MLT | None | 200 | 6 | [0, 10] | N(5, 1) + 2 covariates | Regression model with shifting term |
| case_09 | MLT | None | 30 | 4 | [0, 1] | Uniform(0.02, 0.98) | Small sample edge case |
| case_10 | MLT | Right | 30 | 4 | [0, 5] | Exp(rate=2), 40% censored | Small sample + right censoring |
| case_11 | MLT | Right | 200 | 6 | [0, 5] | Exp(rate=2), 88% censored | Heavy censoring stress test |
| case_12 | MLT | None | 200 | 6 | [-1, 5] | Logistic(2, 0.5) | Logistic base distribution (standalone MLT) |
| case_13 | MLT | Right | 200 | 6 | [0, 5] | Exp(rate=2) + 2 covariates, ~30% censored | Covariates + right censoring |
| case_14 | MLT | Interval | 200 | 6 | [2, 8] | N(5, 1) + 2 covariates, width ~0.1 | Covariates + interval censoring |
| case_15 | MLT | None | 500 | 10 | [0, 1] | Beta(2, 5) | High order (10) stress test |
| case_16 | MLT | Right | 500 | 12 | [0, 8] | Weibull(shape=2, scale=3), ~40% censored | High order (12) + right censoring |
| case_17 | MLT | Left | 200 | 6 | [0, 6] | N(3, 1), ~70% left-censored | Heavy left censoring stress test |
| case_18 | MLT | Interval | 200 | 6 | [0, 10] | N(5, 2), width ~1.0 | Wide interval censoring stress test |
| case_19 | MLT | Right | 200 | 4 | [0, 5] | Exp(rate=0.5), ~95% censored | Near-degenerate: almost all censored |

All data is generated with fixed random seeds for reproducibility.

## Metrics Compared

Sixteen metrics are compared for each case, organized into three tiers:

### Primary metrics (always blocking)

These are the core correctness checks. A failure here means the model produces materially different results.

| Metric | Tolerance | Grid/Levels | Description |
|--------|-----------|-------------|-------------|
| Log-likelihood | \|Dll\| <= 0.1 | Scalar | Evaluated at fitted parameters |
| CDF | max\|Dcdf\| <= 0.02 | 100 equidistant points in support interior | F(h(y)) at dense grid |

### Derived metrics (conditionally blocking)

These test outputs derived from the fitted transformation. They are blocking **only when a primary metric also fails**. When loglik and CDF both pass, exceedances in derived metrics indicate non-identifiable parameterizations (see below) and are reported as informational.

| Metric | Tolerance | Grid/Levels | Description |
|--------|-----------|-------------|-------------|
| PDF / density | max\|Dpdf\| <= 0.05 | Same 100-point grid as CDF | f(h(y)) * h'(y) |
| Quantile | max\|Dquant\| <= 0.05 | p = {0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95} | Numerical inversion via vectorised bisection; extreme tails (p < 0.05, p > 0.95) excluded |
| Hazard | max\|Dhaz\| <= 0.10 | Same 100-point grid, restricted to CDF < 0.95 | f(h)/S(h); only for right-censored models; compared only where S(t) > 0.05 |

#### Extended predict-type checks (10 additional derived metrics)

Every case also compares the ten non-primary `predict(what=...)` outputs that
mirror R `mlt`'s `type=` options. All ten share the CDF grid, so no extra grid
files are needed per case. Each metric has a tolerance and a reliability mask
chosen to avoid inflating spurious failures at the distribution tails where
the transform diverges. Like the pdf/quantile/hazard block above, these are
conditionally blocking — informational when loglik+CDF agree, hard failures
when a primary metric also fails.

| Metric | Tolerance | Reliability mask (CDF range) | Rationale for mask |
|--------|-----------|------------------------------|--------------------|
| `trafo` (`h(y)`) | 0.05 | no mask | Defined and finite everywhere on the support. |
| `survivor` (`1−F`) | 0.02 | no mask | Same scale as CDF; no special tail behavior. |
| `cumhazard` (`−log S`) | 0.10 | CDF < 0.95 | Right-tail amplifies tiny CDF mismatch unboundedly as S → 0. |
| `odds` (`F/S`) | 0.10 | CDF < 0.95 | `F/S` → ∞ as S → 0 — right-tail amplification. |
| `logdistribution` (`log F`) | 0.05 | CDF > 0.05 | `log F` → −∞ at the left tail. |
| `logsurvivor` (`log S`) | 0.05 | 0.05 ≤ CDF ≤ 0.95 | `log S` diverges at the right tail; we also mask the left for symmetric treatment with the other log-scale ratios. |
| `logdensity` (`logpdf(h)+log h'`) | 0.05 | no mask | Log-density is generally well-behaved on the interior grid; any tolerance exceedance is informational anyway. |
| `loghazard` | 0.10 | CDF < 0.95 | Same right-tail amplification as hazard itself. |
| `logcumhazard` (`log(−log S)`) | 0.05 | 0.05 ≤ CDF ≤ 0.95 | Double log — diverges at both tails. |
| `logodds` (`log(F/S)`) | 0.05 | 0.05 ≤ CDF ≤ 0.95 | `log(F/S)` ±∞ at both tails. |

NaN/Inf values are filtered element-wise before computing `max |Δ|`, so a boundary blow-up on either side cannot cause a spurious failure.

### Informational metrics (never blocking)

| Metric | Tolerance | Description |
|--------|-----------|-------------|
| Theta | max\|Dtheta\| <= 0.05 | Bernstein coefficients — internal parameterization detail. Reported for diagnostics but never causes failure. |

## Pass/Fail Logic

The validation uses a two-tier pass/fail system that accounts for non-identifiability under censoring:

```
1. If the model did not converge → FAIL

2. Check primary metrics:
   - loglik exceeds tolerance → FAIL
   - CDF exceeds tolerance    → FAIL

3. Check derived metrics (PDF, quantile, hazard):
   - If BOTH loglik AND CDF are within tolerance:
     → derived exceedances are INFORMATIONAL (non-identifiable regime)
   - If loglik OR CDF also exceeds tolerance:
     → derived exceedances are HARD FAILURES

4. Theta exceedances are always informational

5. PASS if zero hard failures
```

### Why this two-tier system?

Under heavy censoring, the upper Bernstein coefficients are **non-identifiable**: the likelihood surface is flat and multiple theta vectors yield the same log-likelihood and CDF. mltpy's SLSQP optimizer and R's augmented Lagrangian (`alabama::auglag`) may converge to different points on this flat ridge.

When this happens:
- **Log-likelihood matches** (same flat ridge)
- **CDF matches** (same distribution function)
- **Theta differs** (different parameterization of the same function)
- **PDF, quantile, and hazard may differ** because the transformation derivative h'(y) depends on the specific theta, even when F(h(y)) is identical

These derived-metric differences are expected behavior under non-identifiability, not bugs. The two-tier system prevents false failures while still catching genuine discrepancies (where primary metrics also fail).

### Hazard and quantile comparison restrictions

- **Hazard** is compared only at grid points where CDF < 0.95 (equivalently, S(t) > 0.05). In the extreme right tail, the survival function approaches zero and the hazard ratio f/S amplifies any tiny CDF difference by orders of magnitude.

- **Quantiles** are compared only for probability levels between 0.05 and 0.95. Extreme tail quantiles (p = 0.01, p = 0.99) amplify small CDF differences through the inverse function, especially near support boundaries.

### Cases whose R reference is not a maximum (`PASS@R`)

R's fit is ground truth for the model's formulas, not for where R's optimizer stopped. A case whose R reference is shown not to be a maximum (same objective, R's point not stationary, mltpy's verified point higher) is listed in `R_NOT_A_MAXIMUM` in `run_validation.py` and compared at R's θ instead of at mltpy's fit:

```
1. mltpy at R's θ reproduces R's logLik:      |ℓ(θ_R) − logLik_R| ≤ 1e-6
2. mltpy at R's θ reproduces every R prediction (CDF, PDF, quantiles,
   hazard and the 10 extended types), on every grid point, without masks:
   |py − r| ≤ 1e-8 + 1e-6·|r|; non-finite values must agree
3. mltpy's own fit reaches at least R's:      ℓ(θ̂) ≥ logLik_R − 1e-6
```

All three are blocking. How far mltpy's fit lands above R is not checked. R's θ is first projected onto the monotone set by a running maximum, because R's auglag can leave neighbouring coefficients out of order by roundoff. That projection moves case_16 by 1.7e-9, and it sets the 1e-8 absolute tolerance. The projected θ is then pinned in full (`fixed_params`), so mltpy runs no solver. The table's deltas for such a case describe mltpy at R's θ, its status reads `PASS@R` or `FAIL@R`, and the log-likelihood gap of mltpy's own fit is printed under the table. Only plain `mlt` cases without covariates can be listed: the tram models negate β relative to R.

## Reference Data Structure

Each case directory (`validation/references/case_*`) contains:

| File | Format | Description |
|------|--------|-------------|
| `metadata.json` | JSON | Model type, censoring, n, order, support, seed |
| `y.npy` | float64 | Observed response values |
| `theta.npy` | float64 | R's fitted Bernstein coefficients |
| `loglik.npy` | float64 (scalar) | R's log-likelihood at fitted theta |
| `cdf_grid.npy` | float64 (100,) | Grid points for CDF/PDF/hazard evaluation |
| `cdf_values.npy` | float64 (100,) | R's CDF at grid points |
| `pdf_grid.npy` | float64 (100,) | Grid points for PDF (same as cdf_grid) |
| `pdf_values.npy` | float64 (100,) | R's PDF at grid points |
| `quantile_probs.npy` | float64 (9,) | Probability levels for quantile comparison |
| `quantile_values.npy` | float64 (9,) | R's quantile values |
| `status.npy` | bool | Event indicator (right/left censored cases only) |
| `y_lower.npy`, `y_upper.npy` | float64 | Interval bounds (interval censored cases only) |
| `X.npy` | float64 (n, q) | Covariate matrix (regression cases only) |
| `hazard_grid.npy` | float64 (100,) | Grid for hazard (right-censored cases only) |
| `hazard_values.npy` | float64 (100,) | R's hazard at grid points |
| `trafo_values.npy` | float64 (100,) | R's `h(y)` on `cdf_grid` |
| `survivor_values.npy` | float64 (100,) | R's survivor `1 − F` on `cdf_grid` |
| `cumhazard_values.npy` | float64 (100,) | R's cumulative hazard `−log S` on `cdf_grid` |
| `odds_values.npy` | float64 (100,) | R's odds `F / S` on `cdf_grid` |
| `logdistribution_values.npy` | float64 (100,) | R's `log F` on `cdf_grid` |
| `logsurvivor_values.npy` | float64 (100,) | R's `log S` on `cdf_grid` |
| `logdensity_values.npy` | float64 (100,) | R's `log f = logpdf(h) + log h'` on `cdf_grid` |
| `loghazard_values.npy` | float64 (100,) | R's `log hazard` on `cdf_grid` |
| `logcumhazard_values.npy` | float64 (100,) | R's `log(−log S)` on `cdf_grid` |
| `logodds_values.npy` | float64 (100,) | R's `log(F/S)` on `cdf_grid` |

All numeric values are stored with 17 significant digits to preserve full double precision.

## How to Run

```bash
# Step 1: Generate R reference values (requires R + mlt/tram)
Rscript validation/generate_all_references.R

# Step 2: Convert CSV to NumPy format
python validation/convert_references.py

# Step 3: Run validation
python validation/run_validation.py           # summary table
python validation/run_validation.py --verbose  # detailed per-component output for failures
python validation/run_validation.py --case case_01  # filter by case prefix
python validation/run_validation.py --case case_01 --out-dir /tmp/val  # keep partial runs out of validation/results

# Run unit tests for the validation logic itself
pytest tests/test_validation_script.py -x --tb=short
```

Exit codes: `0` = all pass, `1` = one or more failures, `2` = no reference data found.

Reports are saved to `validation/results/validation_report.md` and `validation/results/validation_report.json` (override with `--out-dir`). The committed copies are the full 29-case run: regenerate them with a plain `python validation/run_validation.py` and write filtered (`--case`) runs elsewhere via `--out-dir`, as the integration test in `tests/test_validation_script.py` does.

## R Package Versions

Reference values were generated with:
- R 4.5.3
- mlt 1.7.4
- tram 1.4.1
- basefun 1.2.6

## Known Limitations

1. **case_06 (Coxph)**: Resolved. The original failure (Δll = 10.2) was caused by mltpy using `base_distribution="normal"` for Coxph, while R's `tram::Coxph` uses the minimum extreme value (reversed Gumbel) distribution. The Cox PH model requires `log[-log S(t)] = h(t)`, which corresponds to `base_distribution="min_extreme_value"`. After the fix, Δll = 0.0001.

2. **case_16 (order=12 + right censoring)**: Compared at R's θ (`PASS@R`) since the auglag active-set polish (#177, ADR 0008). mltpy now reaches a verified KKT point whose log-likelihood is 0.052 *higher* than R's, and R's reference point is not stationary, so mltpy's fitted values no longer match R's on the flat upper-tail ridge. At R's θ, mltpy reproduces R's logLik and every R prediction to about 1e-9. See the stress-case analysis below.

3. **Hazard sensitivity**: Even within the CDF < 0.95 restriction, hazard rate comparisons can show large absolute differences under non-identifiable theta. The two-tier system handles this by downgrading to informational when primary metrics pass.

4. **case_19 (near-degenerate)**: With ~95% censoring, this extreme stress test may show large derived-metric differences or convergence issues due to the very flat likelihood surface. Currently passes cleanly.


## Results of Validation (2026-05-25 — 16-metric pipeline, 29 cases)

Terminal summary (first 6 Δ-columns only; full 16-metric table in
`validation/results/validation_report.md`):

```
mltpy validation — R reference comparison
==============================================================================================================
Case                        │ Model  │     n │ Ord │ Status│     Δθ │    Δll │   Δcdf│   Δpdf │   Δqnt │   Δhaz
──────────────────────────────────────────────────────────────────────────────────────────────────────────────
case_01_mlt_1000_4          │ mlt    │  1000 │   4 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0000 │    —
case_01_mlt_1000_6          │ mlt    │  1000 │   6 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0000 │    —
case_01_mlt_1000_8          │ mlt    │  1000 │   8 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0000 │    —
case_01_mlt_200_4           │ mlt    │   200 │   4 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0001 │    —
case_01_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0001 │    —
case_01_mlt_200_8           │ mlt    │   200 │   8 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0001 │    —
case_02_mlt_1000_4          │ mlt    │  1000 │   4 │ PASS  │ 0.0013 │ 0.0000 │ 0.0001│ 0.0004 │ 0.0005 │ 0.0028
case_02_mlt_1000_6          │ mlt    │  1000 │   6 │ PASS  │ 0.0781 │ 0.0000 │ 0.0002│ 0.0004 │ 0.0005 │ 0.0016
case_02_mlt_200_4           │ mlt    │   200 │   4 │ PASS  │ 0.0001 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0005 │ 0.0002
case_02_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.2004 │ 0.0000 │ 0.0005│ 0.0004 │ 0.0004 │ 0.0003
case_03_mlt_200_4           │ mlt    │   200 │   4 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0017 │    —
case_03_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.0001 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0688 │    —
case_04_mlt_200_4           │ mlt    │   200 │   4 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0002 │    —
case_04_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.0006 │ 0.0000 │ 0.0001│ 0.0001 │ 0.0004 │    —
case_05_boxcox_200_6        │ boxcox │   200 │   6 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0007 │    —
case_06_coxph_200_6         │ coxph  │   200 │   6 │ PASS  │ 1.9542 │ 0.0001 │ 0.0000│ 0.0000 │ 0.0007 │ 0.0002
case_07_colr_200_6          │ colr   │   200 │   6 │ PASS  │ 0.0002 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0003 │    —
case_08_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.0057 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0007 │    —
case_09_mlt_30_4            │ mlt    │    30 │   4 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0001 │    —
case_10_mlt_30_4            │ mlt    │    30 │   4 │ PASS  │ 0.7009 │ 0.0003 │ 0.0004│ 0.0017 │ 0.0006 │ 0.0149
case_11_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.3863 │ 0.0000 │ 0.0000│ 0.0001 │ 0.0005 │ 0.0004
case_12_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.0007 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0004 │    —
case_13_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │72.6470 │ 0.0068 │ 0.0019│ 0.0015 │ 0.0018 │ 0.0582
case_14_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.0009 │ 0.0000 │ 0.0001│ 0.0001 │ 0.0006 │    —
case_15_mlt_500_10          │ mlt    │   500 │  10 │ PASS  │ 0.0018 │ 0.0000 │ 0.0000│ 0.0001 │ 0.0001 │    —
case_16_mlt_500_12          │ mlt    │   500 │  12 │ PASS  │835.1894│ 0.0411 │ 0.0155│ 0.0790 │ 0.0451 │ 1.4432
case_17_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.1460 │ 0.0000 │ 0.0003│ 0.0010 │ 0.0013 │    —
case_18_mlt_200_6           │ mlt    │   200 │   6 │ PASS  │ 0.0000 │ 0.0000 │ 0.0000│ 0.0000 │ 0.0004 │    —
case_19_mlt_200_4           │ mlt    │   200 │   4 │ PASS  │ 3.9635 │ 0.0000 │ 0.0000│ 0.0004 │ 0.1808 │    —
──────────────────────────────────────────────────────────────────────────────────────────────────────────────
Total: 29/29 passed (100.0%)
```

### Extended per-type Δ columns (from `validation_report.md`)

Selected rows — the 10 new prediction-type deltas for the cases where
the non-identifiability of censored fits makes them non-zero. All
remaining cases (case_01/03/04/05/07/09/12/14/15/18) had every new
metric at ≤ 1e-4. `—` marks entries masked out by the reliability
filter (the full-tail mask yielded no usable points; these are the
small-n censored cases like case_19 where the interior grid leaves
almost nothing after masking the upper and/or lower tails).

| Case | Δtrafo | Δsurv | Δcumhaz | Δodds | ΔlogF | ΔlogS | Δlogdens | Δloghaz | ΔlogcumH | Δlogodds |
|------|--------|-------|---------|-------|-------|-------|----------|---------|----------|----------|
| case_02_mlt_1000_4 | 0.0013 | 0.0001 | 0.0011 | 0.0170 | 0.0002 | 0.0011 | 0.0059 | 0.0005 | 0.0004 | 0.0012 |
| case_02_mlt_1000_6 | 0.0582 | 0.0002 | 0.0010 | 0.0200 | 0.0002 | 0.0010 | 10.44 | 0.0004 | 0.0003 | 0.0011 |
| case_02_mlt_200_6  | 0.1546 | 0.0005 | 0.0002 | 0.0030 | 0.0005 | 0.0002 | 10.96 | 0.0001 | 0.0001 | 0.0002 |
| case_06_coxph_200_6| 1.4359 | 0.0000 | 0.0001 | 0.0011 | 0.0000 | 0.0001 | 48.97 | 0.0000 | 0.0000 | 0.0001 |
| case_08_mlt_200_6  | 0.0037 | 0.0000 | 0.0001 | 0.0018 | 0.0001 | 0.0001 | 0.0215 | 0.0215 | 0.0002 | 0.0002 |
| case_10_mlt_30_4   | 0.5720 | 0.0004 | 0.0041 | 0.0604 | 0.0005 | 0.0041 | 3.30 | 0.0021 | 0.0015 | 0.0043 |
| case_11_mlt_200_6  | 0.3315 | 0.0000 | 0.0001 | 0.0021 | 0.0000 | 0.0001 | 1.4606 | 0.0001 | 0.0001 | 0.0001 |
| case_13_mlt_200_6  | 53.40 | 0.0019 | 0.0082 | 0.1635 | 0.0019 | 0.0082 | 1567.80 | 0.0140 | 0.0027 | 0.0086 |
| case_16_mlt_500_12 | 732.57 | 0.0155 | 0.1225 | 1.4800 | 0.0161 | 0.1225 | 394.14 | 0.2856 | 0.0492 | 0.1336 |
| case_17_mlt_200_6  | 0.1068 | 0.0003 | 0.0013 | 0.0246 | 0.0036 | 0.0013 | 3114.47 | 3114.47 | 0.0037 | 0.0038 |
| case_19_mlt_200_4  | 3.2187 | 0.0000 | — | — | 0.0000 | — | 37.18 | — | — | — |

Large `Δlogdensity` and `Δtrafo` values on censored cases are exactly
the non-identifiability signature the two-tier pass/fail logic is
designed for: Δcdf and Δll are tiny (both far below tolerance), so the
underlying distribution function matches between R and mltpy — only
the internal parameterisation `h(y)` differs, which makes `log f(y)`
differ in a predictable way wherever pdf → 0. All such rows PASS.

### Stress-case Analysis

All 29 cases pass; case_16 is compared at R's θ. The two historically hardest cases — both right-censored survival data where the upper tail is poorly identified — are worth recording: case_06 exercised a failure mode that has since been closed, and case_16 is a reference R fit that stops short of the maximum.

**case_06 (Coxph) — RESOLVED (was: wrong base distribution)**

Root cause: mltpy's `Coxph` class was hardcoded to `base_distribution="normal"`, but R's `tram::Coxph` uses the minimum extreme value (reversed Gumbel) distribution. The Cox proportional hazards model requires `log[-log S(t)] = h(t) + x'β`, which corresponds to `h(T) ~ MinExtrVal`, not `h(T) ~ Normal`. After changing `Coxph` to use `base_distribution="min_extreme_value"`, case_06 passes with Δll = 0.0001. The Δθ = 1.95 reflects a different local optimum (the optimizers converge to slightly different points on the correct likelihood surface), but all functional metrics (CDF, PDF) match to machine precision.

**case_16 (order=12 + right censoring) — COMPARED AT R'S θ (R's reference is not a maximum)**

With order=12 there are 13 Bernstein coefficients on support [0, 8], but the data end at y ≈ 2.97 (~40% right-censored), so the upper coefficients are informed only through the survival terms of the largest observations, and the likelihood is a near-flat ridge along them.

History: the case was first an expected failure (Δcdf = 0.0219), then passed at v0.5.0 (Δll = 0.0411, Δcdf = 0.0155, Δθ = 835). At v0.5.0 mltpy's log-likelihood (−267.3808) was already *above* R's. The auglag active-set polish (#177, ADR 0008, commit `2cecbac`) carries mltpy further along the ridge to θ₁₂ ≈ 1.78e4 (R: 31.4). There the log-likelihood is −267.3698 against R's −267.4219 (Δll = 0.052), and Δcdf = 0.046, Δpdf = 0.157 and Δquantile = 0.131 exceed their tolerances.

Evidence that this is R falling short, not mltpy erring (2026-12-13):

- **Same objective.** R's θ scores −267.42187288383 under mltpy's likelihood, R's `logLik` to 1e-13.
- **R's point is not stationary.** θ₁₀ and θ₁₁ lie strictly inside their monotonicity bounds, yet their NLL gradients are 3.7e-3 and 7.2e-4.
- **mltpy's point is a maximum.** It is verified by the library gate (LICQ, stationarity 9e-18, complementarity 6e-19). With the other coefficients held at mltpy's values, the log-likelihood along θ₁₂ peaks near 1.78e4: it is −267.60 at 31.4, −267.57 at 1e3, −267.37 at 1.78e4 and −270.26 at 1e5.

The case is therefore listed in `R_NOT_A_MAXIMUM` and checked as described under [Cases whose R reference is not a maximum](#cases-whose-r-reference-is-not-a-maximum-passr). At R's θ the largest differences from R are 3.5e-10 in the log-likelihood and 1.03e-9 in the predictions, absolute, except for the upper-tail odds (values up to 9.9e214), whose largest relative difference is 9.7e-10. It can move back to the ordinary comparison if the R reference is regenerated with an optimizer setting under which R reaches the same maximum.
