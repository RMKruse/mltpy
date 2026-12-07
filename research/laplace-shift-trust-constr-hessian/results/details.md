## C1 and C3 designs: F above the lowest route, verdicts, kink rows

| design | hess gap | bfgs gap | auglag gap | slsqp gap | hess | bfgs | bfgs on-kink rows |
|---|---|---|---|---|---|---|---|
| features_10_s0 | 3.9e-10 | 0.00056 | 0.00043 | 0 | rejected | rejected | 0 |
| features_10_s1 | 0.073 | 0.0025 | 0.00057 | 0 | verified | rejected | 3 |
| features_11_s0 | 0.0011 | 0.0076 | 0.0011 | 0 | verified | rejected | 1 |
| features_11_s1 | 2.8e-16 | 0.02 | 0 | 4.7e-13 | verified | rejected | 1 |
| trunc_exact_n1000_o4_s0_w0_t1_seed0 | 0.082 | 0 | 1.2e-07 | 0.082 | verified | rejected | 3 |
| trunc_exact_n1000_o4_s0_w0_t1_seed2 | 0.004 | 0.04 | 3e-11 | 0 | rejected | verified | 0 |
| trunc_right_n1000_o4_s0_w0_t1_seed0 | 0 | 0.035 | 0.035 | 0.035 | rejected | verified | 0 |
| trunc_right_n1000_o4_s0_w0_t1_seed2 | 0.0095 | 0.035 | 6.1e-08 | 0 | rejected | verified | 0 |

## C4 cells over the bound: median seconds per route

| cell | bfgs/hess | hess s | bfgs s | auglag s | slsqp s |
|---|---|---|---|---|---|
| features_10 | 3.58 | 0.732 | 2.041 | 0.752 | 0.136 |
| core_current_status_n1000_o4_s1_w0_t0 | 3.03 | 0.018 | 0.053 | 0.049 | 0.009 |
| order_current_status_n1000_o8_s0_w0_t0 | 2.89 | 0.022 | 0.067 | 0.082 | 0.008 |
| weights_current_status_n1000_o4_s0_w1_t0 | 2.80 | 0.016 | 0.045 | 0.035 | 0.006 |
| core_current_status_n1000_o4_s0_w0_t0 | 2.73 | 0.015 | 0.043 | 0.053 | 0.006 |
| order_interval_n1000_o8_s0_w0_t0 | 2.22 | 0.064 | 0.135 | 0.325 | 0.037 |
| core_current_status_n100_o4_s0_w0_t0 | 2.20 | 0.012 | 0.035 | 0.025 | 0.004 |
| weights_current_status_n1000_o4_s1_w1_t0 | 2.09 | 0.033 | 0.064 | 0.058 | 0.009 |
| core_interval_n100_o4_s0_w0_t0 | 2.01 | 0.017 | 0.033 | 0.064 | 0.008 |
| core_current_status_n100_o4_s1_w0_t0 | 2.01 | 0.014 | 0.040 | 0.028 | 0.005 |
| features_40 | 1.89 | 0.014 | 0.027 | 0.079 | 0.008 |
| core_right_n100_o4_s0_w0_t0 | 1.84 | 0.420 | 0.773 | 0.459 | 0.059 |
| features_11 | 1.77 | 0.308 | 0.544 | 0.264 | 0.063 |
| core_interval_n100_o4_s1_w0_t0 | 1.76 | 0.025 | 0.045 | 0.050 | 0.008 |
| joint_shift_07 | 1.73 | 0.049 | 0.087 | 0.154 | 0.013 |
| features_23 | 1.65 | 0.348 | 0.461 | 0.110 | 0.017 |
| core_current_status_n10000_o4_s1_w0_t0 | 1.51 | 0.114 | 0.172 | 0.378 | 0.050 |
| core_interval_n1000_o4_s1_w0_t0 | 1.50 | 0.048 | 0.068 | 0.106 | 0.022 |

## Kink designs: hess raw trust-constr exits

  bfgs status 0: 128 attempts
  bfgs status 1: 8 attempts
  bfgs status 2: 374 attempts
  hess status 0: 359 attempts
  hess status 1: 8 attempts
  hess status 2: 143 attempts
