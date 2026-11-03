# #183 mandatory-corpus extension: generated tables

Library sha256 `47fbb2b7f80fba6409455a9583b566b5947f7fd6176175c9b2a0c1cb1e27cebf`, checkout `cec61c2626b83f70937eb0e4fafa3400e10f4209`, Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS-26.6.2-arm64-arm-64bit-Mach-O. R: R version 4.6.1 (2026-06-24), mlt 1.8.4, tram 1.4.7, basefun 1.2.6, variables 1.1.2.

Gates (per unit weight): F=1e-09, row=1e-09, g_atol=1e-07, g_rtol=1e-06, H_atol=1e-06, H_rtol=1e-05, c_val=1e-10, c_atol=1e-07, c_rtol=1e-06

## Calibration

```
{
 "scaled_interaction_normal_closed_form_vs_oracle_maxabs": 6.199485369506874e-13,
 "onehot_exact": true,
 "ordinal_exact": true,
 "polr_oracle_cs_vs_richardson": {
  "logistic": 3.2259004495438504e-13,
  "normal": 4.093045347097757e-13,
  "min_extreme_value": 1.764877306797974e-13
 },
 "interval_reference_vs_exact_maxabs": {
  "logistic": 1.6697754290362354e-13,
  "normal": 9.094947017729282e-12,
  "min_extreme_value": 1.3855583347321954e-13
 }
}
```

## Interaction × scale × x-basis (exact data)

3600 records. Hessian oracle: cs+Richardson (Laplace: branch formula). `TT`, `Tg`, `gg` = max Hessian gate ratio in the Θ-Θ, Θ-γ and γ-γ blocks (ratio > 1 fails). SE = max relative error of sqrt(diag H⁻¹) where both are PD.

| link | x-basis | q_s | n | F | row | grad | score Σ err | Hess | TT max | Tg max | gg max | SE max | kink-near |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | bernstein | 0 | 60 | 60/60 | 60/60 | 60/60 | 1.3e-16 | 14/60 | 3.7e+00 | — | — | 4.1e-02 | 0 |
| normal | bernstein | 1 | 60 | 60/60 | 60/60 | 60/60 | 1.5e-16 | 12/60 | 4.2e+00 | 3.2e+00 | 8.9e-01 | 5.9e-02 | 0 |
| normal | bernstein | 2 | 60 | 60/60 | 60/60 | 60/60 | 1.5e-16 | 13/60 | 5.0e+00 | 4.0e+00 | 1.6e+00 | 2.9e-02 | 0 |
| normal | onehot | 0 | 60 | 60/60 | 60/60 | 60/60 | 1.0e-16 | 26/60 | 4.1e+00 | — | — | 7.9e-03 | 0 |
| normal | onehot | 1 | 60 | 60/60 | 60/60 | 60/60 | 4.1e-16 | 21/60 | 4.3e+00 | 2.7e+00 | 1.5e+00 | 1.1e-02 | 0 |
| normal | onehot | 2 | 60 | 60/60 | 60/60 | 60/60 | 3.2e-16 | 19/60 | 3.8e+00 | 3.3e+00 | 1.8e+00 | 4.8e-03 | 0 |
| normal | ordinal | 0 | 60 | 60/60 | 60/60 | 60/60 | 1.0e-16 | 26/60 | 4.1e+00 | — | — | 7.9e-03 | 0 |
| normal | ordinal | 1 | 60 | 60/60 | 60/60 | 60/60 | 4.1e-16 | 21/60 | 4.3e+00 | 2.7e+00 | 1.5e+00 | 1.1e-02 | 0 |
| normal | ordinal | 2 | 60 | 60/60 | 60/60 | 60/60 | 3.2e-16 | 19/60 | 3.8e+00 | 3.3e+00 | 1.8e+00 | 4.8e-03 | 0 |
| logistic | bernstein | 0 | 60 | 60/60 | 60/60 | 60/60 | 7.4e-17 | 4/60 | 2.6e+00 | — | — | 2.4e-02 | 0 |
| logistic | bernstein | 1 | 60 | 60/60 | 60/60 | 60/60 | 9.0e-17 | 5/60 | 2.5e+00 | 2.3e+00 | 1.5e+00 | 3.3e-02 | 0 |
| logistic | bernstein | 2 | 60 | 60/60 | 60/60 | 60/60 | 9.0e-17 | 2/60 | 2.6e+00 | 2.6e+00 | 1.7e+00 | 3.4e-02 | 0 |
| logistic | onehot | 0 | 60 | 60/60 | 60/60 | 60/60 | 4.8e-17 | 13/60 | 2.3e+00 | — | — | 4.4e-03 | 0 |
| logistic | onehot | 1 | 60 | 60/60 | 60/60 | 60/60 | 6.7e-17 | 11/60 | 2.1e+00 | 2.0e+00 | 1.7e+00 | 2.8e-03 | 0 |
| logistic | onehot | 2 | 60 | 60/60 | 60/60 | 60/60 | 5.9e-17 | 10/60 | 2.6e+00 | 3.5e+00 | 2.2e+00 | 4.4e-03 | 0 |
| logistic | ordinal | 0 | 60 | 60/60 | 60/60 | 60/60 | 4.8e-17 | 13/60 | 2.3e+00 | — | — | 4.4e-03 | 0 |
| logistic | ordinal | 1 | 60 | 60/60 | 60/60 | 60/60 | 6.7e-17 | 11/60 | 2.1e+00 | 2.0e+00 | 1.7e+00 | 2.8e-03 | 0 |
| logistic | ordinal | 2 | 60 | 60/60 | 60/60 | 60/60 | 5.9e-17 | 10/60 | 2.6e+00 | 3.5e+00 | 2.2e+00 | 4.4e-03 | 0 |
| min_extreme_value | bernstein | 0 | 60 | 60/60 | 60/60 | 60/60 | 7.8e-16 | 12/60 | 1.4e+01 | — | — | 1.3e-01 | 0 |
| min_extreme_value | bernstein | 1 | 60 | 60/60 | 60/60 | 60/60 | 1.4e-15 | 13/60 | 1.3e+01 | 8.8e+00 | 1.1e+00 | 1.1e-01 | 0 |
| min_extreme_value | bernstein | 2 | 60 | 60/60 | 60/60 | 60/60 | 1.5e-15 | 7/60 | 1.5e+01 | 1.0e+01 | 1.8e+00 | 1.4e-01 | 0 |
| min_extreme_value | onehot | 0 | 60 | 60/60 | 60/60 | 60/60 | 1.6e-15 | 16/60 | 1.2e+01 | — | — | 3.6e-02 | 0 |
| min_extreme_value | onehot | 1 | 60 | 60/60 | 60/60 | 60/60 | 6.5e-15 | 16/60 | 2.1e+01 | 9.3e+00 | 9.3e-01 | 2.4e-02 | 0 |
| min_extreme_value | onehot | 2 | 60 | 60/60 | 60/60 | 60/60 | 3.1e-15 | 17/60 | 1.7e+01 | 1.4e+01 | 1.8e+00 | 5.2e-02 | 0 |
| min_extreme_value | ordinal | 0 | 60 | 60/60 | 60/60 | 60/60 | 1.6e-15 | 16/60 | 1.2e+01 | — | — | 3.6e-02 | 0 |
| min_extreme_value | ordinal | 1 | 60 | 60/60 | 60/60 | 60/60 | 6.5e-15 | 16/60 | 2.1e+01 | 9.3e+00 | 9.3e-01 | 2.4e-02 | 0 |
| min_extreme_value | ordinal | 2 | 60 | 60/60 | 60/60 | 60/60 | 3.1e-15 | 17/60 | 1.7e+01 | 1.4e+01 | 1.8e+00 | 5.2e-02 | 0 |
| max_extreme_value | bernstein | 0 | 60 | 60/60 | 60/60 | 60/60 | 1.6e-15 | 12/60 | 1.4e+01 | — | — | 8.5e-02 | 0 |
| max_extreme_value | bernstein | 1 | 60 | 60/60 | 60/60 | 60/60 | 2.3e-15 | 13/60 | 2.1e+01 | 9.6e+00 | 1.5e+00 | 1.4e-01 | 0 |
| max_extreme_value | bernstein | 2 | 60 | 60/60 | 60/60 | 60/60 | 1.9e-15 | 4/60 | 1.5e+01 | 9.4e+00 | 1.6e+00 | 1.6e-01 | 0 |
| max_extreme_value | onehot | 0 | 60 | 60/60 | 60/60 | 60/60 | 1.4e-15 | 20/60 | 1.1e+01 | — | — | 1.6e-02 | 0 |
| max_extreme_value | onehot | 1 | 60 | 60/60 | 60/60 | 60/60 | 1.2e-15 | 16/60 | 1.5e+01 | 6.2e+00 | 1.7e+00 | 1.2e-02 | 0 |
| max_extreme_value | onehot | 2 | 60 | 60/60 | 60/60 | 60/60 | 1.2e-14 | 15/60 | 8.2e+01 | 1.7e+01 | 2.0e+00 | 2.6e-02 | 0 |
| max_extreme_value | ordinal | 0 | 60 | 60/60 | 60/60 | 60/60 | 1.4e-15 | 20/60 | 1.1e+01 | — | — | 1.6e-02 | 0 |
| max_extreme_value | ordinal | 1 | 60 | 60/60 | 60/60 | 60/60 | 1.2e-15 | 16/60 | 1.5e+01 | 6.2e+00 | 1.7e+00 | 1.2e-02 | 0 |
| max_extreme_value | ordinal | 2 | 60 | 60/60 | 60/60 | 60/60 | 1.2e-14 | 15/60 | 8.2e+01 | 1.7e+01 | 2.0e+00 | 2.6e-02 | 0 |
| cauchy | bernstein | 0 | 60 | 60/60 | 60/60 | 60/60 | 7.4e-17 | 4/60 | 3.2e+00 | — | — | 3.9e-03 | 0 |
| cauchy | bernstein | 1 | 60 | 60/60 | 60/60 | 60/60 | 9.9e-17 | 0/60 | 3.5e+00 | 2.5e+00 | 2.9e+00 | 2.2e-03 | 0 |
| cauchy | bernstein | 2 | 60 | 60/60 | 60/60 | 60/60 | 8.5e-17 | 1/60 | 2.7e+00 | 3.3e+00 | 2.0e+00 | 3.4e-03 | 0 |
| cauchy | onehot | 0 | 60 | 60/60 | 60/60 | 60/60 | 5.0e-17 | 16/60 | 2.0e+00 | — | — | 4.2e-04 | 0 |
| cauchy | onehot | 1 | 60 | 60/60 | 60/60 | 60/60 | 4.8e-17 | 8/60 | 2.4e+00 | 2.1e+00 | 1.6e+00 | 4.2e-04 | 0 |
| cauchy | onehot | 2 | 60 | 60/60 | 60/60 | 60/60 | 5.9e-17 | 9/60 | 1.8e+00 | 2.1e+00 | 1.8e+00 | 5.7e-04 | 0 |
| cauchy | ordinal | 0 | 60 | 60/60 | 60/60 | 60/60 | 5.0e-17 | 16/60 | 2.0e+00 | — | — | 4.2e-04 | 0 |
| cauchy | ordinal | 1 | 60 | 60/60 | 60/60 | 60/60 | 4.8e-17 | 8/60 | 2.4e+00 | 2.1e+00 | 1.6e+00 | 4.2e-04 | 0 |
| cauchy | ordinal | 2 | 60 | 60/60 | 60/60 | 60/60 | 5.9e-17 | 9/60 | 1.8e+00 | 2.1e+00 | 1.8e+00 | 5.7e-04 | 0 |
| exponential | bernstein | 0 | 40 | 40/40 | 40/40 | 40/40 | 1.4e-16 | 0/40 | 5.4e+00 | — | — | — | 0 |
| exponential | bernstein | 1 | 40 | 40/40 | 40/40 | 40/40 | 1.2e-16 | 0/40 | 6.7e+00 | 6.1e+00 | 1.4e+00 | — | 0 |
| exponential | bernstein | 2 | 40 | 40/40 | 40/40 | 40/40 | 9.9e-17 | 0/40 | 5.9e+00 | 5.5e+00 | 4.5e+00 | — | 0 |
| exponential | onehot | 0 | 40 | 40/40 | 40/40 | 40/40 | 6.5e-17 | 0/40 | 4.0e+00 | — | — | — | 0 |
| exponential | onehot | 1 | 40 | 40/40 | 40/40 | 40/40 | 1.0e-16 | 0/40 | 3.8e+00 | 4.0e+00 | 2.0e+00 | — | 0 |
| exponential | onehot | 2 | 40 | 40/40 | 40/40 | 40/40 | 1.2e-16 | 0/40 | 4.4e+00 | 3.6e+00 | 2.8e+00 | — | 0 |
| exponential | ordinal | 0 | 40 | 40/40 | 40/40 | 40/40 | 6.5e-17 | 0/40 | 4.0e+00 | — | — | — | 0 |
| exponential | ordinal | 1 | 40 | 40/40 | 40/40 | 40/40 | 1.0e-16 | 0/40 | 3.8e+00 | 4.0e+00 | 2.0e+00 | — | 0 |
| exponential | ordinal | 2 | 40 | 40/40 | 40/40 | 40/40 | 1.2e-16 | 0/40 | 4.4e+00 | 3.6e+00 | 2.8e+00 | — | 0 |
| laplace | bernstein | 0 | 60 | 60/60 | 60/60 | 60/60 | 7.4e-17 | 8/60 | 3.1e+00 | — | — | — | 38 |
| laplace | bernstein | 1 | 60 | 60/60 | 60/60 | 60/60 | 7.1e-17 | 12/60 | 3.1e+00 | 2.4e+00 | 1.2e+00 | — | 28 |
| laplace | bernstein | 2 | 60 | 60/60 | 60/60 | 60/60 | 9.0e-17 | 6/60 | 2.8e+00 | 2.8e+00 | 1.6e+00 | — | 30 |
| laplace | onehot | 0 | 60 | 60/60 | 60/60 | 60/60 | 4.9e-17 | 19/60 | 2.5e+00 | — | — | — | 30 |
| laplace | onehot | 1 | 60 | 60/60 | 60/60 | 60/60 | 7.4e-17 | 14/60 | 3.1e+00 | 2.1e+00 | 1.5e+00 | — | 24 |
| laplace | onehot | 2 | 60 | 60/60 | 60/60 | 60/60 | 4.4e-17 | 23/60 | 2.2e+00 | 1.9e+00 | 2.6e+00 | — | 32 |
| laplace | ordinal | 0 | 60 | 60/60 | 60/60 | 60/60 | 4.9e-17 | 19/60 | 2.5e+00 | — | — | — | 30 |
| laplace | ordinal | 1 | 60 | 60/60 | 60/60 | 60/60 | 7.4e-17 | 14/60 | 3.1e+00 | 2.1e+00 | 1.5e+00 | — | 24 |
| laplace | ordinal | 2 | 60 | 60/60 | 60/60 | 60/60 | 4.4e-17 | 23/60 | 2.2e+00 | 1.9e+00 | 2.6e+00 | — | 32 |

### Interaction Hessian by weight multiplier and point (seed 0)

| mult | point | n | Hess pass | max ratio | max abs err | median ratio |
|---|---|---|---|---|---|---|
| 1 | start | 224 | 45/224 | 5.4e+00 | 5.9e-06 | 1.5e+00 |
| 1 | perturbed | 228 | 43/228 | 6.7e+00 | 6.7e-06 | 1.5e+00 |
| 1 | tail | 210 | 14/210 | 8.2e+01 | 1.3e-04 | 2.4e+00 |
| 10000 | start | 224 | 43/224 | 4.2e+00 | 4.5e-06 | 1.2e+00 |
| 10000 | perturbed | 228 | 55/228 | 3.9e+00 | 3.9e-06 | 1.2e+00 |
| 10000 | tail | 210 | 20/210 | 7.0e+01 | 1.2e-04 | 1.9e+00 |
| 1e+08 | start | 224 | 97/224 | 4.0e+00 | 4.1e-06 | 1.1e+00 |
| 1e+08 | perturbed | 228 | 103/228 | 3.9e+00 | 4.5e-06 | 1.1e+00 |
| 1e+08 | tail | 210 | 42/210 | 6.8e+01 | 1.2e-04 | 1.7e+00 |

Interaction records failing a value/row/gradient/score gate or raising: 0


### Interaction data sensitivity (multiplier 1)

| seed | n | F | row | grad | Hess | max grad ratio | max Hess ratio (non-kink) |
|---|---|---|---|---|---|---|---|
| 0 | 720 | 720/720 | 720/720 | 720/720 | 120/720 | 4.3e-09 | 8.2e+01 |
| 1 | 720 | 720/720 | 720/720 | 720/720 | 69/720 | 1.2e-08 | 2.1e+01 |
| 2 | 720 | 720/720 | 720/720 | 720/720 | 127/720 | 1.1e-08 | 1.7e+01 |

### Interaction FD Hessian at R's MLE (existing R fixtures)

| fixture | link | n | θ | oracle ‖∇F‖∞ | Hess | max ratio | TT | Tg | gg | max rel SE err | cond(H) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| interaction_bs_bs_normal | normal | 300 | 9 | 1.8e-07 | fail | 1.42 | 1.42 | — | — | 1.0e-03 | 163 |
| interaction_bs_bs_logistic | logistic | 300 | 9 | 3.3e-07 | pass | 0.98 | 0.98 | — | — | 1.1e-03 | 224 |
| stram_bs_bs_normal | normal | 300 | 10 | 1.2e-03 | pass | 0.51 | 0.51 | 0.48 | 0.015 | 2.6e-04 | 1164 |
| stram_onehot_lm | normal | 900 | 7 | 2.2e-09 | pass | 0.92 | 0.63 | 0.92 | 0.002 | 1.0e-04 | 379 |

## Shift-path case matrix at dataset seeds 0, 1, 2

1680 records: the #173 configurations (link × censoring × rotated design/offset/weights × point), each at seeds 0, 1, 2. A failure is attributed to F1 when an interval/truncation window has a lower end at or above the link's narrow-branch threshold, to L2 when a Laplace evaluation is within 1e-2 of the kink; anything else is listed as unexplained.

| seed | n | F | row | grad | Hess | errors |
|---|---|---|---|---|---|---|
| 0 | 560 | 549/560 | 549/560 | 549/560 | 542/560 | 0 |
| 1 | 560 | 551/560 | 551/560 | 549/560 | 539/560 | 0 |
| 2 | 560 | 560/560 | 560/560 | 560/560 | 552/560 | 0 |

| attribution | records | seeds | links × censoring | failing gates |
|---|---|---|---|---|
| F1 (upper-tail interval/window) | 20 | [0, 1] | min_extreme_value/interval, min_extreme_value/trunc_right, min_extreme_value/trunc_two | F_ok, grad_ok, hess_ok, row_ok |
| L2 (Laplace kink within oracle reach, inconclusive) | 27 | [0, 1, 2] | laplace/exact, laplace/interval, laplace/left, laplace/right, laplace/trunc_left, laplace/trunc_right, laplace/trunc_two | grad_ok, hess_ok |

Laplace recheck (the seed-2 record with min |h| = 0.0111): oracle outer step 0.01: ratio 9.4e+04 (fail); oracle outer step 0.001: ratio 0.0082 (pass); oracle outer step 0.0001: ratio 0.71 (pass)

Configurations whose gate verdicts change with the dataset seed: 32 of 560.

- ('laplace', 'exact', 0, 'perturbed'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✓; seed 2: ✓✓✓✗
- ('laplace', 'exact', 1, 'start'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✓; seed 2: ✓✓✓✗
- ('laplace', 'exact', 3, 'perturbed'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✓; seed 2: ✓✓✓✗
- ('laplace', 'interval', 0, 'perturbed'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✓; seed 2: ✓✓✓✗
- ('laplace', 'interval', 0, 'start'): seed 0: ✓✓✓✓; seed 1: ✓✓✗✗; seed 2: ✓✓✓✓
- ('laplace', 'interval', 1, 'start'): seed 0: ✓✓✓✗; seed 1: ✓✓✓✓; seed 2: ✓✓✓✓
- ('laplace', 'left', 0, 'perturbed'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✓; seed 2: ✓✓✓✗
- ('laplace', 'right', 1, 'start'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✗; seed 2: ✓✓✓✓
- ('laplace', 'trunc_left', 1, 'start'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✗; seed 2: ✓✓✓✓
- ('laplace', 'trunc_left', 2, 'start'): seed 0: ✓✓✓✗; seed 1: ✓✓✓✓; seed 2: ✓✓✓✓
- ('laplace', 'trunc_left', 3, 'perturbed'): seed 0: ✓✓✓✗; seed 1: ✓✓✓✓; seed 2: ✓✓✓✓
- ('laplace', 'trunc_left', 3, 'start'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✗; seed 2: ✓✓✓✓
- ('laplace', 'trunc_right', 0, 'start'): seed 0: ✓✓✓✗; seed 1: ✓✓✓✓; seed 2: ✓✓✓✓
- ('laplace', 'trunc_right', 1, 'perturbed'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✗; seed 2: ✓✓✓✓
- ('laplace', 'trunc_right', 1, 'start'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✗; seed 2: ✓✓✓✓
- ('laplace', 'trunc_right', 2, 'perturbed'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✓; seed 2: ✓✓✓✗
- ('laplace', 'trunc_right', 2, 'start'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✗; seed 2: ✓✓✓✓
- ('laplace', 'trunc_two', 0, 'perturbed'): seed 0: ✓✓✓✗; seed 1: ✓✓✓✓; seed 2: ✓✓✓✓
- ('laplace', 'trunc_two', 0, 'start'): seed 0: ✓✓✓✓; seed 1: ✓✓✗✗; seed 2: ✓✓✓✓
- ('laplace', 'trunc_two', 0, 'tail'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✗; seed 2: ✓✓✓✓
- ('laplace', 'trunc_two', 3, 'start'): seed 0: ✓✓✓✓; seed 1: ✓✓✓✗; seed 2: ✓✓✓✓
- ('min_extreme_value', 'interval', 1, 'tail'): seed 0: ✗✗✗✗; seed 1: ✓✓✓✓; seed 2: ✓✓✓✓
- ('min_extreme_value', 'interval', 2, 'tail'): seed 0: ✗✗✗✗; seed 1: ✗✗✗✗; seed 2: ✓✓✓✓
- ('min_extreme_value', 'interval', 3, 'tail'): seed 0: ✗✗✗✗; seed 1: ✓✓✓✓; seed 2: ✓✓✓✓
- ('min_extreme_value', 'trunc_right', 0, 'tail'): seed 0: ✗✗✗✗; seed 1: ✗✗✗✗; seed 2: ✓✓✓✓
- ('min_extreme_value', 'trunc_right', 1, 'tail'): seed 0: ✗✗✗✗; seed 1: ✗✗✗✗; seed 2: ✓✓✓✓
- ('min_extreme_value', 'trunc_right', 2, 'tail'): seed 0: ✗✗✗✗; seed 1: ✗✗✗✗; seed 2: ✓✓✓✓
- ('min_extreme_value', 'trunc_right', 3, 'tail'): seed 0: ✗✗✗✗; seed 1: ✗✗✗✗; seed 2: ✓✓✓✓
- ('min_extreme_value', 'trunc_two', 0, 'tail'): seed 0: ✗✗✗✗; seed 1: ✗✗✗✗; seed 2: ✓✓✓✓
- ('min_extreme_value', 'trunc_two', 1, 'tail'): seed 0: ✗✗✗✗; seed 1: ✗✗✗✗; seed 2: ✓✓✓✓
- ('min_extreme_value', 'trunc_two', 2, 'tail'): seed 0: ✗✗✗✗; seed 1: ✗✗✗✗; seed 2: ✓✓✓✓
- ('min_extreme_value', 'trunc_two', 3, 'tail'): seed 0: ✗✗✗✗; seed 1: ✗✗✗✗; seed 2: ✓✓✓✓

| seed | max F err (passing-domain) | max grad ratio | max Hess ratio (analytic, non-kink) |
|---|---|---|---|
| 0 | 7.6e-14 | 1.7e-05 | 1.5e-06 |
| 1 | 7.5e-13 | 1.7e-05 | 1.3e-05 |
| 2 | 3.6e-15 | 1.3e-05 | 1.4e-06 |

## Polr / ordinal likelihood (OrdinalBasis, INTERVAL)

864 records. `f1` = records with a two-sided row whose lower end is at or above the threshold.

| link | point | n | encoding | f1 | F | row | grad | Hess | max F err | max grad ratio | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic | true | 72 | 72 | 0 | 72/72 | 72/72 | 72/72 | 72/72 | 4.4e-16 | 5.1e-09 | 0 |
| logistic | perturbed | 72 | 72 | 0 | 72/72 | 72/72 | 72/72 | 72/72 | 6.7e-16 | 3.2e-09 | 0 |
| logistic | lower_tail | 48 | 48 | 0 | 48/48 | 48/48 | 48/48 | 48/48 | 5.3e-15 | 1.3e-09 | 0 |
| logistic | upper_tail | 48 | 48 | 48 | 0/48 | 0/48 | 0/48 | 0/48 | 7.9e-02 | 1.5e+05 | 0 |
| logistic | beyond_clip | 48 | 48 | 48 | 0/0 (+48 n/a) | 0/0 (+48 n/a) | 0/0 (+48 n/a) | 0/0 (+48 n/a) | — | — | 48 |
| normal | true | 72 | 72 | 0 | 72/72 | 72/72 | 72/72 | 72/72 | 4.4e-16 | 5.9e-09 | 0 |
| normal | perturbed | 72 | 72 | 0 | 72/72 | 72/72 | 72/72 | 72/72 | 4.4e-16 | 3.8e-09 | 0 |
| normal | lower_tail | 48 | 48 | 0 | 48/48 | 48/48 | 48/48 | 48/48 | 7.1e-15 | 5.8e-09 | 0 |
| normal | upper_tail | 48 | 48 | 48 | 0/48 | 0/48 | 0/48 | 0/48 | 3.1e+00 | 1.0e+06 | 0 |
| normal | beyond_clip | 48 | 48 | 48 | 0/0 (+48 n/a) | 0/0 (+48 n/a) | 0/0 (+48 n/a) | 0/0 (+48 n/a) | — | — | 48 |
| min_extreme_value | true | 72 | 72 | 0 | 72/72 | 72/72 | 72/72 | 72/72 | 4.4e-16 | 3.6e-09 | 0 |
| min_extreme_value | perturbed | 72 | 72 | 0 | 72/72 | 72/72 | 72/72 | 72/72 | 4.4e-16 | 3.8e-09 | 0 |
| min_extreme_value | lower_tail | 48 | 48 | 0 | 48/48 | 48/48 | 48/48 | 48/48 | 8.9e-16 | 3.5e-09 | 0 |
| min_extreme_value | upper_tail | 48 | 48 | 48 | 0/48 | 0/48 | 0/48 | 0/48 | 9.3e+01 | 1.0e+06 | 0 |
| min_extreme_value | beyond_clip | 48 | 48 | 48 | 0/0 (+48 n/a) | 0/0 (+48 n/a) | 0/0 (+48 n/a) | 0/0 (+48 n/a) | — | — | 48 |

Direction of the F1 value error on Polr upper-tail records: library F > oracle F (likelihood understated) in 144 of 144.

Polr failures without F1 exposure (excluding beyond-clip points): 0

Library errors: ['InfeasibleParameterError: log_likelihood returned -inf.  Pos']

## Same-parameter R parity

Interaction: per unit weight; map = max |R tensor design × mapped Θ (× scale) − independent h|. R `Hessian()` for scaled models evaluates `optimHess` at the fitted coefficients, not at `parm` (mlt 1.8.4 `.mlt_setup`), so the R Hessian column is a reference only for q_s = 0.

| case | map | F py−R | F R−oracle | grad py−R | grad R−oracle | H R−oracle | H py−oracle |
|---|---|---|---|---|---|---|---|
| inter-normal-bernstein-s0 | 3.8e-15 | 6.5e-16 | 4.9e-16 | 9.1e-17 | 9.1e-17 | 4.5e-14 | 1.4e-06 |
| inter-normal-bernstein-s1 | 4.4e-15 | 2.8e-15 | 3.0e-15 | 7.1e-17 | 5.4e-17 | 7.4e-02 | 1.1e-06 |
| inter-normal-onehot-s0 | 5.1e-15 | 2.1e-15 | 2.4e-15 | 5.3e-17 | 6.2e-17 | 2.5e-14 | 7.3e-07 |
| inter-normal-onehot-s1 | 4.2e-15 | 4.6e-15 | 4.6e-15 | 5.5e-17 | 6.9e-17 | 2.0e-01 | 8.8e-07 |
| inter-logistic-bernstein-s0 | 3.8e-15 | 4.5e-15 | 4.5e-15 | 6.1e-17 | 4.0e-17 | 4.0e-14 | 1.3e-06 |
| inter-logistic-bernstein-s1 | 4.4e-15 | 2.8e-15 | 3.4e-15 | 7.6e-17 | 8.0e-17 | 7.9e-02 | 1.6e-06 |
| inter-logistic-onehot-s0 | 5.1e-15 | 2.6e-15 | 2.6e-15 | 1.8e-16 | 1.4e-16 | 5.2e-14 | 1.4e-06 |
| inter-logistic-onehot-s1 | 4.2e-15 | 4.7e-15 | 4.7e-15 | 5.5e-17 | 7.4e-17 | 1.7e-01 | 1.5e-06 |
| inter-min_extreme_value-bernstein-s0 | 3.8e-15 | 3.9e-15 | 3.9e-15 | 1.0e-16 | 8.1e-17 | 2.9e-14 | 9.1e-07 |
| inter-min_extreme_value-bernstein-s1 | 4.4e-15 | 1.0e-15 | 1.0e-15 | 5.3e-17 | 7.1e-17 | 5.1e-02 | 9.1e-07 |
| inter-min_extreme_value-onehot-s0 | 5.1e-15 | 1.9e-15 | 2.0e-15 | 1.2e-16 | 1.2e-16 | 5.6e-14 | 1.2e-06 |
| inter-min_extreme_value-onehot-s1 | 4.2e-15 | 4.1e-15 | 4.0e-15 | 3.5e-16 | 3.9e-16 | 6.0e-02 | 1.3e-06 |
| inter-max_extreme_value-bernstein-s0 | 3.8e-15 | 1.6e-15 | 1.5e-15 | 9.1e-17 | 5.6e-17 | 3.3e-14 | 1.1e-06 |
| inter-max_extreme_value-bernstein-s1 | 4.4e-15 | 5.0e-15 | 5.1e-15 | 5.3e-17 | 5.3e-17 | 5.4e-02 | 1.5e-06 |
| inter-max_extreme_value-onehot-s0 | 5.1e-15 | 2.4e-15 | 2.6e-15 | 3.4e-16 | 3.0e-16 | 3.8e-14 | 8.4e-07 |
| inter-max_extreme_value-onehot-s1 | 4.2e-15 | 7.4e-16 | 8.8e-16 | 5.5e-17 | 5.5e-17 | 1.8e-01 | 1.2e-06 |

Polr: R parm = [cutpoints | −β]; gradient/Hessian mapped back by the same sign matrix. `maxlo` = largest lower end h over two-sided rows.

| case | maxlo | map | F R−oracle | F py−oracle | grad R−oracle | grad py−oracle | H R−oracle | H py−oracle |
|---|---|---|---|---|---|---|---|---|
| polr-logistic-K3-true | 0.49 | 0.0e+00 | 3.6e-16 | 0.0e+00 | 1.6e-16 | 4.4e-17 | 4.2e-14 | 4.2e-14 |
| polr-logistic-K3-perturbed | 0.75 | 0.0e+00 | 3.6e-16 | 0.0e+00 | 1.0e-16 | 1.2e-16 | 3.3e-14 | 3.3e-14 |
| polr-logistic-K3-upper_tail | 15.30 | 0.0e+00 | 3.2e-12 | 4.6e-02 | 4.7e-01 | 5.8e-02 | 3.2e-11 | 8.8e-02 |
| polr-logistic-K5-true | 1.84 | 0.0e+00 | 9.2e-16 | 0.0e+00 | 1.2e-16 | 4.6e-17 | 9.0e-13 | 9.0e-13 |
| polr-logistic-K5-perturbed | 1.95 | 0.0e+00 | 1.8e-16 | 1.8e-16 | 2.1e-16 | 4.6e-17 | 1.4e-12 | 1.4e-12 |
| polr-logistic-K5-upper_tail | 15.30 | 0.0e+00 | 2.3e-11 | 4.7e-03 | 2.1e-01 | 4.0e-03 | 1.2e-10 | 2.2e-02 |
| polr-normal-K3-true | 0.90 | 0.0e+00 | 1.5e-15 | 0.0e+00 | 1.5e-16 | 9.9e-17 | 1.2e-13 | 1.2e-13 |
| polr-normal-K3-perturbed | 1.12 | 0.0e+00 | 1.3e-15 | 0.0e+00 | 1.2e-16 | 2.1e-16 | 1.4e-13 | 1.4e-13 |
| polr-normal-K3-upper_tail | 6.25 | 0.0e+00 | 2.6e-10 | 3.9e-01 | 1.2e+00 | 1.7e+01 | 1.4e-05 | 3.4e+03 |
| polr-normal-K5-true | 1.37 | 0.0e+00 | 5.1e-16 | 1.7e-16 | 9.9e-17 | 1.7e-16 | 1.0e-12 | 1.0e-12 |
| polr-normal-K5-perturbed | 1.52 | 0.0e+00 | 1.4e-15 | 0.0e+00 | 2.9e-16 | 6.9e-17 | 1.4e-12 | 1.4e-12 |
| polr-normal-K5-upper_tail | 6.25 | 0.0e+00 | 1.3e-09 | 1.1e-01 | 1.2e+00 | 5.3e-01 | 6.5e-05 | 5.2e+00 |
| polr-min_extreme_value-K3-true | -0.01 | 0.0e+00 | 7.1e-16 | 1.8e-16 | 1.6e-16 | 5.6e-17 | 6.3e-14 | 6.3e-14 |
| polr-min_extreme_value-K3-perturbed | 0.25 | 0.0e+00 | 1.8e-16 | 0.0e+00 | 9.4e-17 | 1.6e-16 | 1.0e-13 | 1.0e-13 |
| polr-min_extreme_value-K3-upper_tail | 4.13 | 0.0e+00 | R logLik −Inf | 1.4e+01 | 9.7e+00 | 3.7e+55 | non-finite | 1.5e+113 |
| polr-min_extreme_value-K5-true | 0.78 | 0.0e+00 | 1.3e-15 | 3.7e-16 | 7.2e-15 | 9.2e-17 | 6.2e-13 | 6.2e-13 |
| polr-min_extreme_value-K5-perturbed | 0.93 | 0.0e+00 | 1.1e-15 | 0.0e+00 | 2.1e-14 | 1.2e-16 | 7.8e-13 | 7.8e-13 |
| polr-min_extreme_value-K5-upper_tail | 4.13 | 0.0e+00 | R logLik −Inf | 2.9e+00 | 7.3e+00 | 4.2e+10 | non-finite | 2.0e+23 |

## Polr fits in practice (instrumented `_log_diff_ndtr`)

`traj` = every evaluation during the fit; `final` = the returned θ. Interval error is |library − oracle| on the (clipped) arguments the library passed, so it isolates F1. Oracle ‖∇F‖∞ is the independent gradient at the returned θ (unconstrained cutpoints are interior unless tied).

| design | fit link | solver | K | n | traj max lower h | threshold | traj max interval err | calls > gate | final max lower h | final F1 rows | final F err | oracle ‖∇F‖∞ | F(py) − F(R) | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixture_polr_logistic | logistic | auglag | 3 | 300 | 0.00 | 13.8 | 4.4e-16 | 0/26 | -0.31 | 0 | 0.0e+00 | 3.2e-11 | -2.2e-16 |  |
| fixture_polr_logistic | logistic | slsqp | 3 | 300 | 12.45 | 13.8 | 7.1e-15 | 0/23 | -0.31 | 0 | 0.0e+00 | 6.2e-07 | 1.9e-12 |  |
| fixture_polr_logistic | logistic | trust-constr | 3 | 300 | 0.00 | 13.8 | 4.4e-16 | 0/30 | -0.31 | 0 | 2.2e-16 | 6.2e-10 | -2.2e-16 |  |
| fixture_polr_probit | normal | auglag | 3 | 300 | 0.00 | 4.75 | 5.6e-16 | 0/23 | -0.21 | 0 | 2.2e-16 | 5.6e-11 | -3.6e-14 |  |
| fixture_polr_probit | normal | slsqp | 3 | 300 | 9.14 | 4.75 | 7.1e-15 | 0/21 | -0.21 | 0 | 0.0e+00 | 7.4e-08 | -2.4e-14 |  |
| fixture_polr_probit | normal | trust-constr | 3 | 300 | 0.00 | 4.75 | 4.4e-16 | 0/26 | -0.21 | 0 | 0.0e+00 | 8.0e-10 | -3.6e-14 |  |
| fixture_polr_cloglog | min_extreme_value | auglag | 3 | 300 | 0.00 | 2.63 | 8.9e-16 | 0/25 | -0.69 | 0 | 0.0e+00 | 1.8e-10 | -2.3e-14 |  |
| fixture_polr_cloglog | min_extreme_value | slsqp | 3 | 300 | 12.83 | 2.63 | 5.1e+05 | 1/24 | -0.69 | 0 | 0.0e+00 | 2.6e-06 | 1.0e-11 |  |
| fixture_polr_cloglog | min_extreme_value | trust-constr | 3 | 300 | 0.00 | 2.63 | 5.6e-16 | 0/25 | -0.69 | 0 | 4.4e-16 | 9.8e-09 | -2.3e-14 |  |
| test_polr_synthetic_K4 | logistic | auglag | 4 | 300 | 0.50 | 13.8 | 6.7e-16 | 0/23 | -0.04 | 0 | 2.2e-16 | 1.2e-10 | — |  |
| test_polr_synthetic_K4 | logistic | slsqp | 4 | 300 | 15.47 | 13.8 | 4.8e-12 | 0/30 | -0.04 | 0 | 0.0e+00 | 2.5e-07 | — |  |
| test_polr_synthetic_K4 | logistic | trust-constr | 4 | 300 | 0.50 | 13.8 | 8.9e-16 | 0/59 | -0.04 | 0 | 2.2e-16 | 1.2e-09 | — |  |
| test_polr_K2 | logistic | auglag | 2 | 150 | -inf | 13.8 | 0.0e+00 | 0/0 | — | 0 | 0.0e+00 | 1.2e-13 | — |  |
| test_polr_K2 | logistic | slsqp | 2 | 150 | -inf | 13.8 | 0.0e+00 | 0/0 | — | 0 | 2.2e-16 | 2.5e-07 | — |  |
| test_polr_K2 | logistic | trust-constr | 2 | 150 | -inf | 13.8 | 0.0e+00 | 0/0 | — | — | — | — | — | ValueError: zero-size array to reduction operation maximum which has no identity |
| stress_min_extreme_value_gen_K6 | logistic | auglag | 6 | 1000 | 3.37 | 13.8 | 4.4e-15 | 0/37 | 3.34 | 0 | 0.0e+00 | 5.8e-10 | — |  |
| stress_min_extreme_value_gen_K6 | logistic | slsqp | 6 | 1000 | 30.00 | 13.8 | 5.2e+00 | 5/41 | 3.34 | 0 | 2.2e-16 | 6.2e-07 | — |  |
| stress_min_extreme_value_gen_K6 | logistic | trust-constr | 6 | 1000 | 3.34 | 13.8 | 2.2e-15 | 0/61 | 3.34 | 0 | 2.2e-16 | 1.5e-09 | — |  |
| stress_min_extreme_value_gen_K6 | normal | auglag | 6 | 1000 | 2.91 | 4.75 | 4.7e-14 | 0/33 | 1.94 | 0 | 0.0e+00 | 1.8e-09 | — |  |
| stress_min_extreme_value_gen_K6 | normal | slsqp | 6 | 1000 | 30.00 | 4.75 | 1.4e+02 | 9/41 | 1.94 | 0 | 0.0e+00 | 3.9e-07 | — |  |
| stress_min_extreme_value_gen_K6 | normal | trust-constr | 6 | 1000 | 1.94 | 4.75 | 2.7e-15 | 0/57 | 1.94 | 0 | 0.0e+00 | 2.9e-09 | — |  |
| stress_min_extreme_value_gen_K6 | min_extreme_value | auglag | 6 | 1000 | 2.73 | 2.63 | 5.1e+00 | 1/42 | 1.73 | 0 | 2.2e-16 | 3.3e-10 | — |  |
| stress_min_extreme_value_gen_K6 | min_extreme_value | slsqp | 6 | 1000 | 30.00 | 2.63 | 2.7e+12 | 8/37 | 1.73 | 0 | 0.0e+00 | 1.4e-07 | — |  |
| stress_min_extreme_value_gen_K6 | min_extreme_value | trust-constr | 6 | 1000 | 1.73 | 2.63 | 2.5e-14 | 0/55 | 1.73 | 0 | 0.0e+00 | 1.4e-09 | — |  |
| stress_logistic_gen_K6 | logistic | auglag | 6 | 1000 | 4.66 | 13.8 | 1.2e-14 | 0/34 | 4.15 | 0 | 0.0e+00 | 4.8e-10 | — |  |
| stress_logistic_gen_K6 | logistic | slsqp | 6 | 1000 | 30.00 | 13.8 | 5.2e+00 | 4/41 | 4.15 | 0 | 0.0e+00 | 2.9e-07 | — |  |
| stress_logistic_gen_K6 | logistic | trust-constr | 6 | 1000 | 4.15 | 13.8 | 6.2e-15 | 0/61 | 4.15 | 0 | 2.2e-16 | 1.5e-09 | — |  |
| stress_logistic_gen_K6 | normal | auglag | 6 | 1000 | 3.51 | 4.75 | 9.8e-15 | 0/33 | 2.42 | 0 | 4.4e-16 | 1.6e-09 | — |  |
| stress_logistic_gen_K6 | normal | slsqp | 6 | 1000 | 30.00 | 4.75 | 1.4e+02 | 8/43 | 2.42 | 0 | 0.0e+00 | 1.6e-06 | — |  |
| stress_logistic_gen_K6 | normal | trust-constr | 6 | 1000 | 2.42 | 4.75 | 8.0e-15 | 0/59 | 2.42 | 0 | 0.0e+00 | 4.7e-09 | — |  |
| stress_logistic_gen_K6 | min_extreme_value | auglag | 6 | 1000 | 2.90 | 2.63 | 3.5e-01 | 1/45 | 2.04 | 0 | 0.0e+00 | 6.8e-10 | — |  |
| stress_logistic_gen_K6 | min_extreme_value | slsqp | 6 | 1000 | 30.00 | 2.63 | 2.6e+12 | 9/44 | 2.04 | 0 | 2.2e-16 | 3.0e-07 | — |  |
| stress_logistic_gen_K6 | min_extreme_value | trust-constr | 6 | 1000 | 2.04 | 2.63 | 2.6e-13 | 0/61 | 2.04 | 0 | 0.0e+00 | 2.1e-09 | — |  |
| stress_cauchy_gen_K6 | logistic | auglag | 6 | 1000 | 3.35 | 13.8 | 4.4e-15 | 0/30 | 3.00 | 0 | 2.2e-16 | 8.9e-11 | — |  |
| stress_cauchy_gen_K6 | logistic | slsqp | 6 | 1000 | 30.00 | 13.8 | 5.2e+00 | 6/39 | 3.00 | 0 | 2.2e-16 | 7.0e-07 | — |  |
| stress_cauchy_gen_K6 | logistic | trust-constr | 6 | 1000 | 3.00 | 13.8 | 2.7e-15 | 0/63 | 3.00 | 0 | 2.2e-16 | 2.9e-10 | — |  |
| stress_cauchy_gen_K6 | normal | auglag | 6 | 1000 | 2.42 | 4.75 | 7.1e-15 | 0/33 | 1.63 | 0 | 0.0e+00 | 1.3e-09 | — |  |
| stress_cauchy_gen_K6 | normal | slsqp | 6 | 1000 | 30.00 | 4.75 | 1.4e+02 | 6/42 | 1.63 | 0 | 2.2e-16 | 1.1e-06 | — |  |
| stress_cauchy_gen_K6 | normal | trust-constr | 6 | 1000 | 1.63 | 4.75 | 2.7e-15 | 0/55 | 1.63 | 0 | 2.2e-16 | 9.7e-09 | — |  |
| stress_cauchy_gen_K6 | min_extreme_value | auglag | 6 | 1000 | 2.01 | 2.63 | 5.9e-14 | 0/42 | 1.14 | 0 | 0.0e+00 | 3.5e-10 | — |  |
| stress_cauchy_gen_K6 | min_extreme_value | slsqp | 6 | 1000 | 30.00 | 2.63 | 2.7e+12 | 7/43 | 1.14 | 0 | 0.0e+00 | 5.6e-07 | — |  |
| stress_cauchy_gen_K6 | min_extreme_value | trust-constr | 6 | 1000 | 1.36 | 2.63 | 6.2e-15 | 0/55 | 1.14 | 0 | 0.0e+00 | 9.9e-10 | — |  |
| stress_normal_gen_K6 | logistic | auglag | 6 | 1000 | 4.22 | 13.8 | 2.5e-14 | 0/38 | 4.07 | 0 | 0.0e+00 | 2.2e-10 | — |  |
| stress_normal_gen_K6 | logistic | slsqp | 6 | 1000 | 30.00 | 13.8 | 5.0e+00 | 6/38 | 4.07 | 0 | 1.1e-16 | 1.3e-07 | — |  |
| stress_normal_gen_K6 | logistic | trust-constr | 6 | 1000 | 4.07 | 13.8 | 4.4e-15 | 0/82 | 4.07 | 0 | 2.2e-16 | 1.2e-10 | — |  |
| stress_normal_gen_K6 | normal | auglag | 6 | 1000 | 2.92 | 4.75 | 2.8e-14 | 0/53 | 2.30 | 0 | 1.1e-16 | 4.1e-10 | — |  |
| stress_normal_gen_K6 | normal | slsqp | 6 | 1000 | 30.00 | 4.75 | 1.4e+02 | 9/45 | 2.30 | 0 | 0.0e+00 | 2.0e-07 | — |  |
| stress_normal_gen_K6 | normal | trust-constr | 6 | 1000 | 2.30 | 4.75 | 6.2e-15 | 0/78 | 2.30 | 0 | 2.2e-16 | 2.0e-10 | — |  |
| stress_normal_gen_K6 | min_extreme_value | auglag | 6 | 1000 | 1.96 | 2.63 | 1.7e-13 | 0/53 | 1.93 | 0 | 2.2e-16 | 9.8e-10 | — |  |
| stress_normal_gen_K6 | min_extreme_value | slsqp | 6 | 1000 | 30.00 | 2.63 | 2.6e+12 | 11/44 | 1.93 | 0 | 1.1e-16 | 2.8e-07 | — |  |
| stress_normal_gen_K6 | min_extreme_value | trust-constr | 6 | 1000 | 1.93 | 2.63 | 9.6e-14 | 0/61 | 1.93 | 0 | 1.1e-16 | 8.8e-10 | — |  |
