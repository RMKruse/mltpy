Each cell: F gap above the lowest route, library verdict (exact rows on the kink).

## U3: untruncated kink designs where BFGS is > 1e-4 worse than the Hessian

| design | hess | bfgs | auglag | slsqp |
|---|---|---|---|---|
| core_left_n100_o4_s0_w0_t0_seed4 | 0 rejected (1) | 0.00031 rejected (1) | 0.00019 inconclusive (3) | 0.00019 rejected (2) |
| core_right_n100_o4_s0_w0_t0_seed5 | 1.9e-13 rejected (1) | 0.003 rejected (1) | 2e-05 inconclusive (1) | 0 rejected (1) |
| core_right_n100_o4_s1_w0_t0_seed3 | 4.1e-09 rejected (2) | 0.0014 rejected (0) | 8.3e-07 inconclusive (2) | 0 rejected (3) |

## T5: truncated kink designs where `verified` moves between hess and bfgs

| design | hess | bfgs | auglag | slsqp |
|---|---|---|---|---|
| features_10_s1 | 0.073 verified (0) | 0.0025 rejected (3) | 0.00057 inconclusive (3) | 0 rejected (2) |
| features_11_s0 | 0.0011 verified (0) | 0.0076 rejected (1) | 0.0011 verified (0) | 0 rejected (1) |
| features_11_s1 | 2.8e-16 verified (0) | 0.02 rejected (1) | 0 verified (0) | 4.7e-13 verified (0) |
| trunc_exact_n1000_o4_s0_w0_t1_seed10 | 0.064 verified (0) | 0 rejected (2) | 1.8e-07 rejected (3) | 0.064 verified (0) |
| trunc_exact_n1000_o4_s0_w0_t1_seed12 | 0.06 verified (0) | 0 rejected (3) | 2.3e-07 rejected (3) | 0.06 verified (0) |
| trunc_exact_n1000_o4_s0_w0_t1_seed7 | 0.053 verified (0) | 3e-06 rejected (3) | 0 inconclusive (3) | 0.053 verified (0) |
| trunc_exact_n1000_o4_s0_w0_t1_seed9 | 0.024 rejected (0) | 0.033 verified (0) | 0 inconclusive (3) | 0.033 verified (0) |
| trunc_exact_n100_o4_s0_w0_t1_seed11 | 0.092 verified (0) | 7e-07 rejected (1) | 4.3e-06 inconclusive (1) | 0 rejected (3) |
| trunc_exact_n100_o4_s0_w0_t1_seed3 | 0.063 verified (0) | 0 rejected (3) | 3.4e-07 rejected (1) | 3.8e-10 rejected (1) |
| trunc_exact_n100_o4_s0_w0_t1_seed6 | 0.14 verified (0) | 0 rejected (3) | 7.6e-10 rejected (2) | 2.5e-10 rejected (2) |
| trunc_exact_n100_o4_s0_w0_t1_seed9 | 1.3e-12 rejected (3) | 0.06 verified (0) | 7.9e-10 inconclusive (3) | 0 rejected (3) |
| trunc_right_n1000_o4_s0_w0_t1_seed10 | 0 rejected (3) | 0.054 verified (0) | 3.9e-09 rejected (3) | 4.2e-14 rejected (3) |
| trunc_right_n1000_o4_s0_w0_t1_seed3 | 0 rejected (0) | 0.032 verified (0) | 0.032 verified (0) | 0.032 verified (0) |
| trunc_right_n1000_o4_s0_w0_t1_seed6 | 0.062 verified (0) | 2.1e-07 rejected (2) | 3.4e-06 inconclusive (3) | 0 rejected (2) |
| trunc_right_n1000_o4_s0_w0_t1_seed8 | 0.0026 rejected (0) | 0.039 verified (0) | 0.039 verified (0) | 0 rejected (2) |
| trunc_right_n1000_o4_s0_w0_t1_seed9 | 0.059 rejected (0) | 1.8e-15 verified (0) | 0 verified (0) | 1.8e-15 verified (0) |
| trunc_right_n100_o4_s0_w0_t1_seed10 | 0.056 verified (0) | 4.9e-11 rejected (2) | 1.5e-08 inconclusive (3) | 0 rejected (3) |
| trunc_right_n100_o4_s0_w0_t1_seed11 | 0.14 rejected (0) | 0 verified (0) | 1.6e-15 verified (0) | 1.4e-14 verified (0) |
| trunc_right_n100_o4_s0_w0_t1_seed12 | 2.3e-12 rejected (3) | 0.051 verified (0) | 4.6e-09 inconclusive (3) | 0 rejected (3) |
| trunc_right_n100_o4_s0_w0_t1_seed3 | 0.09 verified (0) | 4.6e-13 rejected (3) | 3.8e-09 rejected (3) | 0 rejected (3) |
| trunc_right_n100_o4_s0_w0_t1_seed8 | 0.1 verified (0) | 4.5e-07 rejected (1) | 2.1e-06 inconclusive (1) | 0 rejected (3) |
