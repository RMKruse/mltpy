# #265 holdout: 154 designs with all four routes

## Verdicts and gaps per stratum

### untruncated kink (105 designs)

| route | verified | accepted | raised | >1e-6 above lowest | median gap | worst gap |
|---|---|---|---|---|---|---|
| hess | 6 | 6 | 0 | 81 | 0.0046 | 1.7 |
| bfgs | 6 | 6 | 0 | 15 | 1.8e-09 | 0.003 |
| auglag | 6 | 6 | 0 | 24 | 6.8e-08 | 0.0018 |
| slsqp | 6 | 5 | 0 | 5 | 0 | 0.00019 |

### truncated kink (49 designs)

| route | verified | accepted | raised | >1e-6 above lowest | median gap | worst gap |
|---|---|---|---|---|---|---|
| hess | 18 | 18 | 0 | 29 | 0.0012 | 0.14 |
| bfgs | 13 | 13 | 0 | 16 | 8e-11 | 0.065 |
| auglag | 9 | 9 | 0 | 18 | 1.2e-07 | 0.039 |
| slsqp | 10 | 10 | 0 | 9 | 0 | 0.064 |

## Untruncated kink fits

U1 passes: leaving none; gaining none

U2 passes: >1e-6 above lowest hess 81, bfgs 15; median gap hess 0.0046, bfgs 1.8e-09

U3 FAILS: BFGS >1e-4 worse than hess: [('core_left_n100_o4_s0_w0_t0_seed4', '0.00031'), ('core_right_n100_o4_s0_w0_t0_seed5', '0.003'), ('core_right_n100_o4_s1_w0_t0_seed3', '0.0014')]
   (reverse, hess >1e-4 worse than BFGS: 76)

## Truncated kink fits

T1 passes: >1e-6 above lowest bfgs 16, hess 29
T2 passes: median gap bfgs 8e-11, hess 0.0012
T3 passes: worst gap bfgs 0.065, hess 0.14
T4 passes: BFGS >1e-4 worse 10, hess >1e-4 worse 21
   bfgs worse: features_10_s0 0.00056 (hess rejected, bfgs rejected)
   bfgs worse: features_11_s0 0.0065 (hess verified, bfgs rejected)
   bfgs worse: features_11_s1 0.02 (hess verified, bfgs rejected)
   bfgs worse: trunc_exact_n1000_o4_s0_w0_t1_seed9 0.0091 (hess rejected, bfgs verified)
   bfgs worse: trunc_exact_n100_o4_s0_w0_t1_seed10 0.00018 (hess rejected, bfgs rejected)
   bfgs worse: trunc_exact_n100_o4_s0_w0_t1_seed9 0.06 (hess rejected, bfgs verified)
   bfgs worse: trunc_right_n1000_o4_s0_w0_t1_seed10 0.054 (hess rejected, bfgs verified)
   bfgs worse: trunc_right_n1000_o4_s0_w0_t1_seed3 0.032 (hess rejected, bfgs verified)
   bfgs worse: trunc_right_n1000_o4_s0_w0_t1_seed8 0.036 (hess rejected, bfgs verified)
   bfgs worse: trunc_right_n100_o4_s0_w0_t1_seed12 0.051 (hess rejected, bfgs verified)
   hess worse: features_10_s1 0.07 (hess verified, bfgs rejected)
   hess worse: features_41_s0 0.01 (hess rejected, bfgs rejected)
   hess worse: features_41_s1 0.022 (hess rejected, bfgs rejected)
   hess worse: trunc_exact_n1000_o4_s0_w0_t1_seed10 0.064 (hess verified, bfgs rejected)
   hess worse: trunc_exact_n1000_o4_s0_w0_t1_seed12 0.06 (hess verified, bfgs rejected)
   hess worse: trunc_exact_n1000_o4_s0_w0_t1_seed3 0.002 (hess rejected, bfgs rejected)
   hess worse: trunc_exact_n1000_o4_s0_w0_t1_seed4 0.0079 (hess rejected, bfgs rejected)
   hess worse: trunc_exact_n1000_o4_s0_w0_t1_seed5 0.0022 (hess rejected, bfgs rejected)
   hess worse: trunc_exact_n1000_o4_s0_w0_t1_seed7 0.053 (hess verified, bfgs rejected)
   hess worse: trunc_exact_n1000_o4_s0_w0_t1_seed8 0.0012 (hess rejected, bfgs rejected)
   hess worse: trunc_exact_n100_o4_s0_w0_t1_seed11 0.092 (hess verified, bfgs rejected)
   hess worse: trunc_exact_n100_o4_s0_w0_t1_seed3 0.063 (hess verified, bfgs rejected)
   hess worse: trunc_exact_n100_o4_s0_w0_t1_seed6 0.14 (hess verified, bfgs rejected)
   hess worse: trunc_right_n1000_o4_s0_w0_t1_seed4 0.00082 (hess rejected, bfgs rejected)
   hess worse: trunc_right_n1000_o4_s0_w0_t1_seed6 0.062 (hess verified, bfgs rejected)
   hess worse: trunc_right_n1000_o4_s0_w0_t1_seed7 0.0012 (hess rejected, bfgs rejected)
   hess worse: trunc_right_n1000_o4_s0_w0_t1_seed9 0.059 (hess rejected, bfgs verified)
   hess worse: trunc_right_n100_o4_s0_w0_t1_seed10 0.056 (hess verified, bfgs rejected)
   hess worse: trunc_right_n100_o4_s0_w0_t1_seed11 0.14 (hess rejected, bfgs verified)
   hess worse: trunc_right_n100_o4_s0_w0_t1_seed3 0.09 (hess verified, bfgs rejected)
   hess worse: trunc_right_n100_o4_s0_w0_t1_seed8 0.1 (hess verified, bfgs rejected)
T5 FAILS: verified bfgs 13, hess 18; leaving ['features_10_s1', 'features_11_s0', 'features_11_s1', 'trunc_exact_n1000_o4_s0_w0_t1_seed10', 'trunc_exact_n1000_o4_s0_w0_t1_seed12', 'trunc_exact_n1000_o4_s0_w0_t1_seed7', 'trunc_exact_n100_o4_s0_w0_t1_seed11', 'trunc_exact_n100_o4_s0_w0_t1_seed3', 'trunc_exact_n100_o4_s0_w0_t1_seed6', 'trunc_right_n1000_o4_s0_w0_t1_seed6', 'trunc_right_n100_o4_s0_w0_t1_seed10', 'trunc_right_n100_o4_s0_w0_t1_seed3', 'trunc_right_n100_o4_s0_w0_t1_seed8']; gaining ['trunc_exact_n1000_o4_s0_w0_t1_seed9', 'trunc_exact_n100_o4_s0_w0_t1_seed9', 'trunc_right_n1000_o4_s0_w0_t1_seed10', 'trunc_right_n1000_o4_s0_w0_t1_seed3', 'trunc_right_n1000_o4_s0_w0_t1_seed8', 'trunc_right_n1000_o4_s0_w0_t1_seed9', 'trunc_right_n100_o4_s0_w0_t1_seed11', 'trunc_right_n100_o4_s0_w0_t1_seed12']

## Cost (kink cells)

C passes: 42 cells; median ratio 0.59; total s hess 334.4, bfgs 203.5 (auglag 154.5, slsqp 21.2)

| cell over 1.5x | bfgs/hess | hess s | bfgs s |
|---|---|---|---|
| features_10 | 2.91 | 0.749 | 2.180 |
| features_24 | 1.77 | 0.572 | 1.014 |
| joint_shift_07 | 1.75 | 0.050 | 0.087 |
| features_11 | 1.67 | 0.326 | 0.543 |

## Raw trust-constr exits on kink fits (attempts)

- hess: status 0: 470, status 1: 22, status 2: 263
- bfgs: status 0: 158, status 1: 19, status 2: 587

## R reference (not a gate): {'r': 'R version 4.6.1 (2026-06-24)', 'mlt': '1.8.4', 'basefun': '1.2.6'}

| cell | R F | hess - R | bfgs - R | auglag - R |
|---|---|---|---|---|
| core_exact_n100_o4_s0_w0_t0_seed3 | 1.860866 | 2.7e-09 | 3.2e-09 | 1e-06 |
| core_exact_n100_o4_s0_w0_t0_seed4 | 2.210522 | 0.022 | -3.7e-07 | 3.6e-05 |
| core_exact_n100_o4_s0_w0_t0_seed5 | 1.784259 | 0.027 | -5.3e-08 | 4.1e-05 |
| core_exact_n1000_o4_s0_w0_t0_seed3 | 1.873362 | 0.0018 | 6.6e-11 | 6.8e-08 |
| core_exact_n1000_o4_s0_w0_t0_seed4 | 1.861430 | 0.0068 | -5.8e-08 | 4.5e-07 |
| core_exact_n1000_o4_s0_w0_t0_seed5 | 2.003549 | 0.079 | -3.9e-10 | 6.7e-07 |
| order_exact_n1000_o2_s0_w0_t0_seed3 | 1.934560 | 0.00043 | -1.5e-08 | -1.4e-08 |
| order_exact_n1000_o2_s0_w0_t0_seed4 | 1.967933 | 0.0055 | -3.1e-08 | 1.5e-07 |
| order_exact_n1000_o2_s0_w0_t0_seed5 | 1.963344 | 0.12 | -1.8e-08 | 1.7e-08 |
| order_exact_n1000_o8_s0_w0_t0_seed3 | 1.770089 | 0.002 | -2.8e-09 | 9.4e-08 |
| order_exact_n1000_o8_s0_w0_t0_seed4 | 1.798405 | 0.015 | -7e-09 | -7e-09 |
| order_exact_n1000_o8_s0_w0_t0_seed5 | 1.805024 | 0.0015 | -2e-08 | -1.8e-08 |
| weights_exact_n1000_o4_s0_w1_t0_seed3 | 1.940026 | 0.0025 | -1.4e-08 | -8.6e-09 |
| weights_exact_n1000_o4_s0_w1_t0_seed4 | 1.902823 | 0.0019 | 4.1e-07 | 4.5e-07 |
| weights_exact_n1000_o4_s0_w1_t0_seed5 | 1.898713 | 0.002 | -4.5e-10 | 4.5e-07 |

## Outcome

- untruncated kink fits: FAILS
- truncated kink fits: FAILS
- cost: passes
