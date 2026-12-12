# #220 benchmark tables

Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS-26.6.2-arm64-arm-64bit-Mach-O. Threads: OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1.

## A. Fit time (median of 7 after one warm-up)

| workload | before (ms) | after (ms) | change |
|---|---:|---:|---:|
| boxcox_interval_5000 | 603 | 458 | -24.1% |
| coxph_right_5000 | 254 | 172 | -32.2% |
| coxph_truncated_2000 | 638 | 455 | -28.6% |

## B. Profiled fit: calls and cumulative time (ms)

| workload | function | before calls | before ms | after calls | after ms |
|---|---|---:|---:|---:|---:|
| boxcox_interval_5000 | `_slice_optional` | 1890 | 48.7 | 12 | 0.2 |
| boxcox_interval_5000 | `_weighted_mask` | 1890 | 3.0 | 6 | 0.0 |
| boxcox_interval_5000 | `_CensoredDesign.build` + `_TruncRows.build` | 0 | 0.0 | 1 | 0.2 |
| boxcox_interval_5000 | `evaluate_with_derivative` | 4725 | 17.3 | 4725 | 17.5 |
| boxcox_interval_5000 | `evaluate` | 3780 | 13.9 | 3780 | 14.1 |
| boxcox_interval_5000 | `_negative_log_likelihood_from_dist` | 941 | 632.4 | 941 | 488.8 |
| boxcox_interval_5000 | `_hessian_from_dist` | 3 | 2.2 | 3 | 2.0 |
| boxcox_interval_5000 | total (profiled) | | 661 | | 517 |
| coxph_right_5000 | `_slice_optional` | 2074 | 54.3 | 6 | 0.1 |
| coxph_right_5000 | `_weighted_mask` | 2074 | 3.2 | 6 | 0.0 |
| coxph_right_5000 | `_CensoredDesign.build` + `_TruncRows.build` | 0 | 0.0 | 1 | 0.1 |
| coxph_right_5000 | `evaluate_with_derivative` | 2074 | 10.9 | 2074 | 10.8 |
| coxph_right_5000 | `evaluate` | 1037 | 4.4 | 1037 | 4.2 |
| coxph_right_5000 | `_negative_log_likelihood_from_dist` | 1033 | 270.4 | 1033 | 188.2 |
| coxph_right_5000 | `_hessian_from_dist` | 3 | 0.7 | 3 | 0.6 |
| coxph_right_5000 | total (profiled) | | 297 | | 213 |
| coxph_truncated_2000 | `_slice_optional` | 5960 | 62.1 | 15 | 0.1 |
| coxph_truncated_2000 | `_weighted_mask` | 14900 | 17.1 | 15 | 0.0 |
| coxph_truncated_2000 | `_build_truncation_context` | 2980 | 163.0 | 2980 | 78.0 |
| coxph_truncated_2000 | `_CensoredDesign.build` + `_TruncRows.build` | 0 | 0.0 | 4 | 0.2 |
| coxph_truncated_2000 | `evaluate_with_derivative` | 8940 | 27.2 | 8940 | 30.9 |
| coxph_truncated_2000 | `evaluate` | 5960 | 18.4 | 5960 | 22.2 |
| coxph_truncated_2000 | `_negative_log_likelihood_from_dist` | 2968 | 683.4 | 2968 | 494.7 |
| coxph_truncated_2000 | `_hessian_from_dist` | 11 | 2.6 | 11 | 1.9 |
| coxph_truncated_2000 | total (profiled) | | 759 | | 567 |

## C. Peak traced memory of one fit (tracemalloc, MiB)

| workload | before | after | change |
|---|---:|---:|---:|
| boxcox_interval_5000 | 2.64 | 2.64 | -0.00 |
| coxph_right_5000 | 1.74 | 1.73 | -0.00 |
| coxph_truncated_2000 | 1.16 | 1.19 | +0.03 |
