designs with both trust-constr routes: 183

## Verdicts per stratum and route

| stratum | designs | route | verified | accepted | raised | >1e-6 above lowest | median gap | worst gap |
|---|---|---|---|---|---|---|---|---|
| kink | 120 | hess | 10 | 10 | 0 | 88 | 0.003 | 2.2 |
| kink | 120 | bfgs | 10 | 10 | 0 | 19 | 1.7e-09 | 0.04 |
| kink | 120 | auglag | 12 | 11 | 0 | 27 | 3.1e-08 | 0.035 |
| kink | 120 | slsqp | 10 | 9 | 0 | 8 | 0 | 0.082 |
| censored-only | 63 | hess | 62 | 59 | 0 | 0 | 1.1e-16 | 1e-10 |
| censored-only | 63 | bfgs | 63 | 60 | 0 | 0 | 2.2e-16 | 1.9e-08 |
| censored-only | 63 | auglag | 63 | 60 | 0 | 0 | 0 | 1.2e-08 |
| censored-only | 63 | slsqp | 63 | 60 | 0 | 0 | 1.1e-13 | 8.2e-07 |

## C1: fits leaving verified/accept on BFGS: 8
   ('features_11_s1', 'verified', 'verified', 'rejected')
   ('features_11_s1', 'accept', 'accepted', {'accepted': False, 'strict': 'inconclusive', 'convex': 'out of class', 'mfcq': 'out of class', 'strict_reasons': ['library gradient disagrees with oracle'], 'on_kink': 1, 'F_ind': -0.2760028796266934})
   ('features_10_s1', 'verified', 'verified', 'rejected')
   ('features_10_s1', 'accept', 'accepted', {'accepted': False, 'strict': 'inconclusive', 'convex': 'out of class', 'mfcq': 'out of class', 'strict_reasons': ['library gradient disagrees with oracle'], 'on_kink': 3, 'F_ind': -0.37179636776699243})
   ('trunc_exact_n1000_o4_s0_w0_t1_seed0', 'verified', 'verified', 'rejected')
   ('trunc_exact_n1000_o4_s0_w0_t1_seed0', 'accept', 'accepted', {'accepted': False, 'strict': 'inconclusive', 'convex': 'out of class', 'mfcq': 'out of class', 'strict_reasons': ['library gradient disagrees with oracle'], 'on_kink': 3, 'F_ind': 1.5623003893267862})
   ('features_11_s0', 'verified', 'verified', 'rejected')
   ('features_11_s0', 'accept', 'accepted', {'accepted': False, 'strict': 'inconclusive', 'convex': 'out of class', 'mfcq': 'out of class', 'strict_reasons': ['library gradient disagrees with oracle'], 'on_kink': 1, 'F_ind': -0.31844176304662236})
   (fits gaining verified/accept on BFGS: 5: ['trunc_exact_n1000_o4_s0_w0_t1_seed2', 'trunc_right_n1000_o4_s0_w0_t1_seed0', 'order_current_status_n1000_o2_s0_w0_t0_seed0', 'trunc_exact_n1000_o4_s0_w0_t1_seed1', 'trunc_right_n1000_o4_s0_w0_t1_seed2'])

## C2 (kink fits, 120): >1e-6 above lowest: hess 88, bfgs 19; median gap hess 0.003, bfgs 1.7e-09 -> passes

## C3: fits where BFGS is > 1e-4 worse than hess: 6 (both raise, excluded: [])
   ('features_10_s0', '0.00056', 'rejected', 'rejected')
   ('features_11_s0', '0.0065', 'verified', 'rejected')
   ('features_11_s1', '0.02', 'verified', 'rejected')
   ('trunc_exact_n1000_o4_s0_w0_t1_seed2', '0.036', 'rejected', 'verified')
   ('trunc_right_n1000_o4_s0_w0_t1_seed0', '0.035', 'rejected', 'verified')
   ('trunc_right_n1000_o4_s0_w0_t1_seed2', '0.026', 'rejected', 'verified')
   (reverse: hess > 1e-4 worse than BFGS: 79)
     ('core_exact_n10000_o4_s0_w0_t0_seed0', '0.32', 'rejected', 'rejected')
     ('core_exact_n10000_o4_s0_w0_t0_seed1', '0.054', 'rejected', 'rejected')
     ('core_exact_n10000_o4_s0_w0_t0_seed2', '0.48', 'rejected', 'rejected')
     ('core_exact_n10000_o4_s1_w0_t0_seed0', '0.84', 'rejected', 'rejected')
     ('core_exact_n10000_o4_s1_w0_t0_seed1', '1.7', 'rejected', 'rejected')
     ('core_exact_n10000_o4_s1_w0_t0_seed2', '0.63', 'rejected', 'rejected')
     ('core_exact_n1000_o4_s0_w0_t0_seed0', '0.0017', 'rejected', 'rejected')
     ('core_exact_n1000_o4_s0_w0_t0_seed1', '0.1', 'rejected', 'rejected')
     ('core_exact_n1000_o4_s0_w0_t0_seed2', '0.018', 'rejected', 'rejected')
     ('core_exact_n1000_o4_s1_w0_t0_seed0', '0.46', 'rejected', 'rejected')
     ('core_exact_n1000_o4_s1_w0_t0_seed1', '0.0021', 'rejected', 'rejected')
     ('core_exact_n1000_o4_s1_w0_t0_seed2', '0.002', 'rejected', 'rejected')
     ('core_exact_n100_o4_s0_w0_t0_seed1', '0.011', 'rejected', 'rejected')
     ('core_left_n10000_o4_s0_w0_t0_seed0', '1.2', 'rejected', 'rejected')
     ('core_left_n10000_o4_s0_w0_t0_seed1', '0.39', 'rejected', 'rejected')
     ('core_left_n10000_o4_s0_w0_t0_seed2', '0.45', 'rejected', 'rejected')
     ('core_left_n10000_o4_s1_w0_t0_seed0', '1', 'rejected', 'rejected')
     ('core_left_n10000_o4_s1_w0_t0_seed1', '0.78', 'rejected', 'rejected')
     ('core_left_n10000_o4_s1_w0_t0_seed2', '2', 'rejected', 'rejected')
     ('core_left_n1000_o4_s0_w0_t0_seed0', '0.035', 'rejected', 'rejected')
     ('core_left_n1000_o4_s0_w0_t0_seed1', '0.002', 'rejected', 'rejected')
     ('core_left_n1000_o4_s1_w0_t0_seed0', '0.0018', 'rejected', 'rejected')
     ('core_left_n1000_o4_s1_w0_t0_seed1', '0.0031', 'rejected', 'rejected')
     ('core_left_n1000_o4_s1_w0_t0_seed2', '2.2', 'rejected', 'rejected')
     ('core_left_n100_o4_s0_w0_t0_seed1', '0.0072', 'rejected', 'rejected')
     ('core_left_n100_o4_s1_w0_t0_seed0', '0.01', 'rejected', 'rejected')
     ('core_right_n10000_o4_s0_w0_t0_seed0', '0.0018', 'rejected', 'rejected')
     ('core_right_n10000_o4_s0_w0_t0_seed1', '0.017', 'rejected', 'rejected')
     ('core_right_n10000_o4_s0_w0_t0_seed2', '0.00072', 'rejected', 'rejected')
     ('core_right_n10000_o4_s1_w0_t0_seed0', '0.32', 'rejected', 'rejected')
     ('core_right_n10000_o4_s1_w0_t0_seed1', '0.87', 'rejected', 'rejected')
     ('core_right_n10000_o4_s1_w0_t0_seed2', '0.72', 'rejected', 'rejected')
     ('core_right_n1000_o4_s0_w0_t0_seed0', '0.0014', 'rejected', 'rejected')
     ('core_right_n1000_o4_s0_w0_t0_seed1', '0.0013', 'rejected', 'rejected')
     ('core_right_n1000_o4_s0_w0_t0_seed2', '0.0018', 'rejected', 'rejected')
     ('core_right_n1000_o4_s1_w0_t0_seed0', '0.053', 'rejected', 'rejected')
     ('core_right_n1000_o4_s1_w0_t0_seed1', '0.26', 'rejected', 'rejected')
     ('core_right_n1000_o4_s1_w0_t0_seed2', '0.013', 'rejected', 'rejected')
     ('core_right_n100_o4_s0_w0_t0_seed1', '0.014', 'rejected', 'rejected')
     ('core_right_n100_o4_s1_w0_t0_seed0', '0.00034', 'rejected', 'rejected')
     ('features_10_s1', '0.07', 'verified', 'rejected')
     ('features_41_s0', '0.01', 'rejected', 'rejected')
     ('features_41_s1', '0.022', 'rejected', 'rejected')
     ('joint_shift_03_s0', '0.0024', 'rejected', 'rejected')
     ('joint_shift_03_s1', '0.0018', 'rejected', 'rejected')
     ('joint_shift_03_s2', '0.0049', 'rejected', 'rejected')
     ('order_exact_n1000_o2_s0_w0_t0_seed0', '0.003', 'rejected', 'rejected')
     ('order_exact_n1000_o2_s0_w0_t0_seed1', '0.00049', 'rejected', 'rejected')
     ('order_exact_n1000_o2_s0_w0_t0_seed2', '0.013', 'rejected', 'rejected')
     ('order_exact_n1000_o8_s0_w0_t0_seed0', '0.0077', 'rejected', 'rejected')
     ('order_exact_n1000_o8_s0_w0_t0_seed1', '0.0031', 'rejected', 'rejected')
     ('order_exact_n1000_o8_s0_w0_t0_seed2', '0.0047', 'rejected', 'rejected')
     ('order_left_n1000_o2_s0_w0_t0_seed0', '0.22', 'rejected', 'rejected')
     ('order_left_n1000_o2_s0_w0_t0_seed1', '0.075', 'rejected', 'rejected')
     ('order_left_n1000_o2_s0_w0_t0_seed2', '1.5', 'rejected', 'rejected')
     ('order_left_n1000_o8_s0_w0_t0_seed2', '0.012', 'rejected', 'rejected')
     ('order_right_n1000_o2_s0_w0_t0_seed0', '0.038', 'rejected', 'rejected')
     ('order_right_n1000_o2_s0_w0_t0_seed1', '0.38', 'rejected', 'rejected')
     ('order_right_n1000_o2_s0_w0_t0_seed2', '0.0063', 'rejected', 'rejected')
     ('order_right_n1000_o8_s0_w0_t0_seed0', '0.002', 'rejected', 'rejected')
     ('order_right_n1000_o8_s0_w0_t0_seed2', '0.13', 'rejected', 'rejected')
     ('trunc_exact_n1000_o4_s0_w0_t1_seed0', '0.082', 'verified', 'rejected')
     ('trunc_exact_n1000_o4_s0_w0_t1_seed1', '0.16', 'rejected', 'verified')
     ('weights_exact_n1000_o4_s0_w1_t0_seed0', '0.15', 'rejected', 'rejected')
     ('weights_exact_n1000_o4_s0_w1_t0_seed1', '0.063', 'rejected', 'rejected')
     ('weights_exact_n1000_o4_s0_w1_t0_seed2', '0.002', 'rejected', 'rejected')
     ('weights_exact_n1000_o4_s1_w1_t0_seed0', '0.0014', 'rejected', 'rejected')
     ('weights_exact_n1000_o4_s1_w1_t0_seed1', '0.076', 'rejected', 'rejected')
     ('weights_exact_n1000_o4_s1_w1_t0_seed2', '0.0046', 'rejected', 'rejected')
     ('weights_left_n1000_o4_s0_w1_t0_seed0', '0.0014', 'rejected', 'rejected')
     ('weights_left_n1000_o4_s0_w1_t0_seed1', '0.0069', 'rejected', 'rejected')
     ('weights_left_n1000_o4_s0_w1_t0_seed2', '0.0061', 'rejected', 'rejected')
     ('weights_left_n1000_o4_s1_w1_t0_seed0', '0.11', 'rejected', 'rejected')
     ('weights_left_n1000_o4_s1_w1_t0_seed1', '0.031', 'rejected', 'rejected')
     ('weights_left_n1000_o4_s1_w1_t0_seed2', '0.037', 'rejected', 'rejected')
     ('weights_right_n1000_o4_s0_w1_t0_seed0', '0.0011', 'rejected', 'rejected')
     ('weights_right_n1000_o4_s0_w1_t0_seed1', '0.0078', 'rejected', 'rejected')
     ('weights_right_n1000_o4_s0_w1_t0_seed2', '0.0024', 'rejected', 'rejected')
     ('weights_right_n1000_o4_s1_w1_t0_seed2', '0.14', 'rejected', 'rejected')

## C4: cells 61; median bfgs/hess per cell: min 0.25, median 0.94, max 3.58; cells over 1.5: 18
   features_10: x3.58
   core_current_status_n1000_o4_s1_w0_t0: x3.03
   order_current_status_n1000_o8_s0_w0_t0: x2.89
   weights_current_status_n1000_o4_s0_w1_t0: x2.80
   core_current_status_n1000_o4_s0_w0_t0: x2.73
   order_interval_n1000_o8_s0_w0_t0: x2.22
   core_current_status_n100_o4_s0_w0_t0: x2.20
   weights_current_status_n1000_o4_s1_w1_t0: x2.09
   core_interval_n100_o4_s0_w0_t0: x2.01
   core_current_status_n100_o4_s1_w0_t0: x2.01
   features_40: x1.89
   core_right_n100_o4_s0_w0_t0: x1.84
   features_11: x1.77
   core_interval_n100_o4_s1_w0_t0: x1.76
   joint_shift_07: x1.73
   features_23: x1.65
   core_current_status_n10000_o4_s1_w0_t0: x1.51
   core_interval_n1000_o4_s1_w0_t0: x1.50
   total time per route (s): {'hess': 233.6, 'bfgs': 142.4, 'auglag': 129.6, 'slsqp': 15.0}

## Gap > 1e-6 above lowest, per censoring type (grid) / corpus

| censoring | designs | hess | bfgs | auglag | slsqp | hess median | bfgs median |
|---|---|---|---|---|---|---|---|
| corpus | 27 | 9 | 6 | 13 | 5 | 2e-12 | 1.3e-11 |
| current_status | 30 | 0 | 0 | 0 | 0 | 2.5e-15 | 5.7e-14 |
| exact | 33 | 29 | 3 | 4 | 1 | 0.0077 | 5.6e-10 |
| interval | 30 | 0 | 0 | 0 | 0 | 0 | 1.1e-16 |
| left | 30 | 25 | 7 | 7 | 1 | 0.012 | 4.5e-08 |
| right | 33 | 25 | 3 | 3 | 1 | 0.002 | 9e-10 |

## R reference ({'r': 'R version 4.6.1 (2026-06-24)', 'mlt': '1.8.4', 'basefun': '1.2.6'})

| case | F_R - lowest mltpy | hess - F_R | bfgs - F_R |
|---|---|---|---|
| core_exact_n100_o4_s0_w0_t0_seed0 | 1.90e-05 | -1.83e-05 | -1.15e-05 |
| core_exact_n100_o4_s0_w0_t0_seed1 | 2.59e-08 | 1.06e-02 | -2.58e-08 |
| core_exact_n100_o4_s0_w0_t0_seed2 | 1.09e-08 | 8.17e-05 | -5.94e-09 |
| core_exact_n1000_o4_s0_w0_t0_seed0 | 4.78e-08 | 1.67e-03 | 2.84e-07 |
| core_exact_n1000_o4_s0_w0_t0_seed1 | 6.53e-09 | 1.00e-01 | -6.49e-09 |
| core_exact_n1000_o4_s0_w0_t0_seed2 | 6.50e-08 | 1.77e-02 | -6.46e-08 |
| order_exact_n1000_o2_s0_w0_t0_seed0 | 7.26e-09 | 3.00e-03 | -7.26e-09 |
| order_exact_n1000_o2_s0_w0_t0_seed1 | 9.23e-08 | 4.93e-04 | -9.23e-08 |
| order_exact_n1000_o2_s0_w0_t0_seed2 | 1.57e-08 | 1.31e-02 | 4.00e-08 |
| order_exact_n1000_o8_s0_w0_t0_seed0 | 8.95e-09 | 7.71e-03 | 9.29e-07 |
| order_exact_n1000_o8_s0_w0_t0_seed1 | 1.48e-08 | 3.12e-03 | -1.48e-08 |
| order_exact_n1000_o8_s0_w0_t0_seed2 | 1.77e-07 | 4.70e-03 | 2.91e-06 |
| weights_exact_n1000_o4_s0_w1_t0_seed0 | 1.64e-06 | 1.55e-01 | -1.64e-06 |
| weights_exact_n1000_o4_s0_w1_t0_seed1 | 2.17e-09 | 6.32e-02 | 5.55e-07 |
| weights_exact_n1000_o4_s0_w1_t0_seed2 | 2.33e-08 | 1.98e-03 | -2.33e-08 |

## Overall (C1-C4): Hessian stays (C1 fails, C2 ok, C3 fails, C4 fails)
