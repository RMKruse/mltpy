# Case accounting

Condition is the 2-norm condition of the independent transformation Jacobian at the saved common anchor and saved latent responses. For dimension 1, the adverse condition level shrinks its covariate by 1e-7; for dimension 6, it creates near-collinear columns.

| Case | Features | n | Parameters | Jacobian condition | Starts found/5 |
|---|---|---:|---:|---:|---:|
| features_00_s0 | {"design": "none", "link": "normal", "observation": "exact", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_00_s1 | {"design": "none", "link": "normal", "observation": "exact", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_00_s2 | {"design": "none", "link": "normal", "observation": "exact", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_01_s0 | {"design": "shift", "link": "normal", "observation": "right", "offset": "pos", "weights": "nonuniform"} | 100 | 7 | 32.7 | 5 |
| features_01_s1 | {"design": "shift", "link": "normal", "observation": "right", "offset": "pos", "weights": "nonuniform"} | 100 | 7 | 56.8 | 5 |
| features_01_s2 | {"design": "shift", "link": "normal", "observation": "right", "offset": "pos", "weights": "nonuniform"} | 100 | 7 | 58.9 | 5 |
| features_02_s0 | {"design": "scale", "link": "logistic", "observation": "exact", "offset": "neg", "weights": "nonuniform"} | 100 | 6 | 30.2 | 5 |
| features_02_s1 | {"design": "scale", "link": "logistic", "observation": "exact", "offset": "neg", "weights": "nonuniform"} | 100 | 6 | 54.5 | 5 |
| features_02_s2 | {"design": "scale", "link": "logistic", "observation": "exact", "offset": "neg", "weights": "nonuniform"} | 100 | 6 | 52.1 | 5 |
| features_03_s0 | {"design": "shift_scale", "link": "logistic", "observation": "right", "offset": "varying", "weights": "unit"} | 100 | 8 | 34.5 | 4 |
| features_03_s1 | {"design": "shift_scale", "link": "logistic", "observation": "right", "offset": "varying", "weights": "unit"} | 100 | 8 | 62.5 | 4 |
| features_03_s2 | {"design": "shift_scale", "link": "logistic", "observation": "right", "offset": "varying", "weights": "unit"} | 100 | 8 | 59.4 | 4 |
| features_04_s0 | {"design": "none", "link": "min_extreme_value", "observation": "left", "offset": "varying", "weights": "nonuniform"} | 100 | 5 | 30.2 | 5 |
| features_04_s1 | {"design": "none", "link": "min_extreme_value", "observation": "left", "offset": "varying", "weights": "nonuniform"} | 100 | 5 | 54.4 | 5 |
| features_04_s2 | {"design": "none", "link": "min_extreme_value", "observation": "left", "offset": "varying", "weights": "nonuniform"} | 100 | 5 | 52 | 5 |
| features_05_s0 | {"design": "shift", "link": "min_extreme_value", "observation": "interval", "offset": "neg", "weights": "unit"} | 100 | 7 | 32.7 | 5 |
| features_05_s1 | {"design": "shift", "link": "min_extreme_value", "observation": "interval", "offset": "neg", "weights": "unit"} | 100 | 7 | 56.8 | 5 |
| features_05_s2 | {"design": "shift", "link": "min_extreme_value", "observation": "interval", "offset": "neg", "weights": "unit"} | 100 | 7 | 58.9 | 5 |
| features_06_s0 | {"design": "scale", "link": "max_extreme_value", "observation": "left", "offset": "pos", "weights": "unit"} | 100 | 6 | 30.2 | 5 |
| features_06_s1 | {"design": "scale", "link": "max_extreme_value", "observation": "left", "offset": "pos", "weights": "unit"} | 100 | 6 | 54.5 | 5 |
| features_06_s2 | {"design": "scale", "link": "max_extreme_value", "observation": "left", "offset": "pos", "weights": "unit"} | 100 | 6 | 52.1 | 5 |
| features_07_s0 | {"design": "shift_scale", "link": "max_extreme_value", "observation": "interval", "offset": "zero", "weights": "nonuniform"} | 100 | 8 | 34.5 | 4 |
| features_07_s1 | {"design": "shift_scale", "link": "max_extreme_value", "observation": "interval", "offset": "zero", "weights": "nonuniform"} | 100 | 8 | 62.5 | 4 |
| features_07_s2 | {"design": "shift_scale", "link": "max_extreme_value", "observation": "interval", "offset": "zero", "weights": "nonuniform"} | 100 | 8 | 59.4 | 4 |
| features_08_s0 | {"design": "none", "link": "exponential", "observation": "trunc_left", "offset": "pos", "weights": "unit"} | 100 | 5 | 30.2 | 4 |
| features_08_s1 | {"design": "none", "link": "exponential", "observation": "trunc_left", "offset": "pos", "weights": "unit"} | 100 | 5 | 54.4 | 4 |
| features_08_s2 | {"design": "none", "link": "exponential", "observation": "trunc_left", "offset": "pos", "weights": "unit"} | 100 | 5 | 52 | 4 |
| features_09_s0 | {"design": "shift", "link": "exponential", "observation": "trunc_right", "offset": "zero", "weights": "nonuniform"} | 100 | 7 | 32.7 | 3 |
| features_09_s1 | {"design": "shift", "link": "exponential", "observation": "trunc_right", "offset": "zero", "weights": "nonuniform"} | 100 | 7 | 56.8 | 3 |
| features_09_s2 | {"design": "shift", "link": "exponential", "observation": "trunc_right", "offset": "zero", "weights": "nonuniform"} | 100 | 7 | 58.9 | 3 |
| features_10_s0 | {"design": "shift", "link": "laplace", "observation": "trunc_left", "offset": "varying", "weights": "nonuniform"} | 100 | 7 | 32.7 | 5 |
| features_10_s1 | {"design": "shift", "link": "laplace", "observation": "trunc_left", "offset": "varying", "weights": "nonuniform"} | 100 | 7 | 56.8 | 5 |
| features_10_s2 | {"design": "shift", "link": "laplace", "observation": "trunc_left", "offset": "varying", "weights": "nonuniform"} | 100 | 7 | 58.9 | 5 |
| features_11_s0 | {"design": "none", "link": "laplace", "observation": "trunc_right", "offset": "neg", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_11_s1 | {"design": "none", "link": "laplace", "observation": "trunc_right", "offset": "neg", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_11_s2 | {"design": "none", "link": "laplace", "observation": "trunc_right", "offset": "neg", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_12_s0 | {"design": "shift_scale", "link": "normal", "observation": "left", "offset": "neg", "weights": "unit"} | 100 | 8 | 34.5 | 4 |
| features_12_s1 | {"design": "shift_scale", "link": "normal", "observation": "left", "offset": "neg", "weights": "unit"} | 100 | 8 | 62.5 | 4 |
| features_12_s2 | {"design": "shift_scale", "link": "normal", "observation": "left", "offset": "neg", "weights": "unit"} | 100 | 8 | 59.4 | 4 |
| features_13_s0 | {"design": "scale", "link": "normal", "observation": "interval", "offset": "varying", "weights": "unit"} | 100 | 6 | 30.2 | 5 |
| features_13_s1 | {"design": "scale", "link": "normal", "observation": "interval", "offset": "varying", "weights": "unit"} | 100 | 6 | 54.5 | 5 |
| features_13_s2 | {"design": "scale", "link": "normal", "observation": "interval", "offset": "varying", "weights": "unit"} | 100 | 6 | 52.1 | 5 |
| features_14_s0 | {"design": "none", "link": "logistic", "observation": "trunc_two", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_14_s1 | {"design": "none", "link": "logistic", "observation": "trunc_two", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_14_s2 | {"design": "none", "link": "logistic", "observation": "trunc_two", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_15_s0 | {"design": "shift_scale", "link": "min_extreme_value", "observation": "exact", "offset": "pos", "weights": "unit"} | 100 | 8 | 34.5 | 4 |
| features_15_s1 | {"design": "shift_scale", "link": "min_extreme_value", "observation": "exact", "offset": "pos", "weights": "unit"} | 100 | 8 | 62.5 | 4 |
| features_15_s2 | {"design": "shift_scale", "link": "min_extreme_value", "observation": "exact", "offset": "pos", "weights": "unit"} | 100 | 8 | 59.4 | 4 |
| features_16_s0 | {"design": "scale", "link": "min_extreme_value", "observation": "right", "offset": "zero", "weights": "unit"} | 100 | 6 | 30.2 | 5 |
| features_16_s1 | {"design": "scale", "link": "min_extreme_value", "observation": "right", "offset": "zero", "weights": "unit"} | 100 | 6 | 54.5 | 5 |
| features_16_s2 | {"design": "scale", "link": "min_extreme_value", "observation": "right", "offset": "zero", "weights": "unit"} | 100 | 6 | 52.1 | 5 |
| features_17_s0 | {"design": "shift", "link": "max_extreme_value", "observation": "trunc_two", "offset": "neg", "weights": "nonuniform"} | 100 | 7 | 32.7 | 5 |
| features_17_s1 | {"design": "shift", "link": "max_extreme_value", "observation": "trunc_two", "offset": "neg", "weights": "nonuniform"} | 100 | 7 | 56.8 | 5 |
| features_17_s2 | {"design": "shift", "link": "max_extreme_value", "observation": "trunc_two", "offset": "neg", "weights": "nonuniform"} | 100 | 7 | 58.9 | 5 |
| features_18_s0 | {"design": "shift", "link": "logistic", "observation": "left", "offset": "zero", "weights": "unit"} | 100 | 7 | 32.7 | 5 |
| features_18_s1 | {"design": "shift", "link": "logistic", "observation": "left", "offset": "zero", "weights": "unit"} | 100 | 7 | 56.8 | 5 |
| features_18_s2 | {"design": "shift", "link": "logistic", "observation": "left", "offset": "zero", "weights": "unit"} | 100 | 7 | 58.9 | 5 |
| features_19_s0 | {"design": "none", "link": "logistic", "observation": "interval", "offset": "pos", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_19_s1 | {"design": "none", "link": "logistic", "observation": "interval", "offset": "pos", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_19_s2 | {"design": "none", "link": "logistic", "observation": "interval", "offset": "pos", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_20_s0 | {"design": "none", "link": "max_extreme_value", "observation": "exact", "offset": "varying", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_20_s1 | {"design": "none", "link": "max_extreme_value", "observation": "exact", "offset": "varying", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_20_s2 | {"design": "none", "link": "max_extreme_value", "observation": "exact", "offset": "varying", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_21_s0 | {"design": "none", "link": "exponential", "observation": "right", "offset": "neg", "weights": "unit"} | 100 | 5 | 30.2 | 4 |
| features_21_s1 | {"design": "none", "link": "exponential", "observation": "right", "offset": "neg", "weights": "unit"} | 100 | 5 | 54.4 | 4 |
| features_21_s2 | {"design": "none", "link": "exponential", "observation": "right", "offset": "neg", "weights": "unit"} | 100 | 5 | 52 | 4 |
| features_22_s0 | {"design": "shift", "link": "exponential", "observation": "exact", "offset": "varying", "weights": "unit"} | 100 | 7 | 32.7 | 3 |
| features_22_s1 | {"design": "shift", "link": "exponential", "observation": "exact", "offset": "varying", "weights": "unit"} | 100 | 7 | 56.8 | 3 |
| features_22_s2 | {"design": "shift", "link": "exponential", "observation": "exact", "offset": "varying", "weights": "unit"} | 100 | 7 | 58.9 | 3 |
| features_23_s0 | {"design": "scale", "link": "laplace", "observation": "exact", "offset": "zero", "weights": "unit"} | 100 | 6 | 30.2 | 5 |
| features_23_s1 | {"design": "scale", "link": "laplace", "observation": "exact", "offset": "zero", "weights": "unit"} | 100 | 6 | 54.5 | 5 |
| features_23_s2 | {"design": "scale", "link": "laplace", "observation": "exact", "offset": "zero", "weights": "unit"} | 100 | 6 | 52.1 | 5 |
| features_24_s0 | {"design": "shift_scale", "link": "laplace", "observation": "right", "offset": "pos", "weights": "unit"} | 100 | 8 | 34.5 | 4 |
| features_24_s1 | {"design": "shift_scale", "link": "laplace", "observation": "right", "offset": "pos", "weights": "unit"} | 100 | 8 | 62.5 | 4 |
| features_24_s2 | {"design": "shift_scale", "link": "laplace", "observation": "right", "offset": "pos", "weights": "unit"} | 100 | 8 | 59.4 | 4 |
| features_25_s0 | {"design": "none", "link": "normal", "observation": "trunc_left", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_25_s1 | {"design": "none", "link": "normal", "observation": "trunc_left", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_25_s2 | {"design": "none", "link": "normal", "observation": "trunc_left", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_26_s0 | {"design": "none", "link": "normal", "observation": "trunc_right", "offset": "pos", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_26_s1 | {"design": "none", "link": "normal", "observation": "trunc_right", "offset": "pos", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_26_s2 | {"design": "none", "link": "normal", "observation": "trunc_right", "offset": "pos", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_27_s0 | {"design": "none", "link": "normal", "observation": "trunc_two", "offset": "pos", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_27_s1 | {"design": "none", "link": "normal", "observation": "trunc_two", "offset": "pos", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_27_s2 | {"design": "none", "link": "normal", "observation": "trunc_two", "offset": "pos", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_28_s0 | {"design": "none", "link": "logistic", "observation": "trunc_left", "offset": "neg", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_28_s1 | {"design": "none", "link": "logistic", "observation": "trunc_left", "offset": "neg", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_28_s2 | {"design": "none", "link": "logistic", "observation": "trunc_left", "offset": "neg", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_29_s0 | {"design": "none", "link": "logistic", "observation": "trunc_right", "offset": "varying", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_29_s1 | {"design": "none", "link": "logistic", "observation": "trunc_right", "offset": "varying", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_29_s2 | {"design": "none", "link": "logistic", "observation": "trunc_right", "offset": "varying", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_30_s0 | {"design": "none", "link": "min_extreme_value", "observation": "trunc_two", "offset": "varying", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_30_s1 | {"design": "none", "link": "min_extreme_value", "observation": "trunc_two", "offset": "varying", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_30_s2 | {"design": "none", "link": "min_extreme_value", "observation": "trunc_two", "offset": "varying", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_31_s0 | {"design": "scale", "link": "exponential", "observation": "left", "offset": "zero", "weights": "unit"} | 100 | 6 | 30.2 | 5 |
| features_31_s1 | {"design": "scale", "link": "exponential", "observation": "left", "offset": "zero", "weights": "unit"} | 100 | 6 | 54.5 | 5 |
| features_31_s2 | {"design": "scale", "link": "exponential", "observation": "left", "offset": "zero", "weights": "unit"} | 100 | 6 | 52.1 | 5 |
| features_32_s0 | {"design": "shift_scale", "link": "exponential", "observation": "interval", "offset": "zero", "weights": "unit"} | 100 | 8 | 34.5 | 3 |
| features_32_s1 | {"design": "shift_scale", "link": "exponential", "observation": "interval", "offset": "zero", "weights": "unit"} | 100 | 8 | 62.5 | 3 |
| features_32_s2 | {"design": "shift_scale", "link": "exponential", "observation": "interval", "offset": "zero", "weights": "unit"} | 100 | 8 | 59.4 | 3 |
| features_33_s0 | {"design": "none", "link": "min_extreme_value", "observation": "trunc_left", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_33_s1 | {"design": "none", "link": "min_extreme_value", "observation": "trunc_left", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_33_s2 | {"design": "none", "link": "min_extreme_value", "observation": "trunc_left", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_34_s0 | {"design": "none", "link": "min_extreme_value", "observation": "trunc_right", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_34_s1 | {"design": "none", "link": "min_extreme_value", "observation": "trunc_right", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_34_s2 | {"design": "none", "link": "min_extreme_value", "observation": "trunc_right", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_35_s0 | {"design": "none", "link": "max_extreme_value", "observation": "right", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_35_s1 | {"design": "none", "link": "max_extreme_value", "observation": "right", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_35_s2 | {"design": "none", "link": "max_extreme_value", "observation": "right", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_36_s0 | {"design": "none", "link": "max_extreme_value", "observation": "trunc_left", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_36_s1 | {"design": "none", "link": "max_extreme_value", "observation": "trunc_left", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_36_s2 | {"design": "none", "link": "max_extreme_value", "observation": "trunc_left", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_37_s0 | {"design": "none", "link": "max_extreme_value", "observation": "trunc_right", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_37_s1 | {"design": "none", "link": "max_extreme_value", "observation": "trunc_right", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_37_s2 | {"design": "none", "link": "max_extreme_value", "observation": "trunc_right", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_38_s0 | {"design": "none", "link": "exponential", "observation": "trunc_two", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 4 |
| features_38_s1 | {"design": "none", "link": "exponential", "observation": "trunc_two", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 4 |
| features_38_s2 | {"design": "none", "link": "exponential", "observation": "trunc_two", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 4 |
| features_39_s0 | {"design": "none", "link": "laplace", "observation": "left", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_39_s1 | {"design": "none", "link": "laplace", "observation": "left", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_39_s2 | {"design": "none", "link": "laplace", "observation": "left", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_40_s0 | {"design": "none", "link": "laplace", "observation": "interval", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_40_s1 | {"design": "none", "link": "laplace", "observation": "interval", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_40_s2 | {"design": "none", "link": "laplace", "observation": "interval", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| features_41_s0 | {"design": "none", "link": "laplace", "observation": "trunc_two", "offset": "zero", "weights": "unit"} | 100 | 5 | 30.2 | 5 |
| features_41_s1 | {"design": "none", "link": "laplace", "observation": "trunc_two", "offset": "zero", "weights": "unit"} | 100 | 5 | 54.4 | 5 |
| features_41_s2 | {"design": "none", "link": "laplace", "observation": "trunc_two", "offset": "zero", "weights": "unit"} | 100 | 5 | 52 | 5 |
| sizes_00_s0 | {"conditioning": "mild", "dimension": 1, "n": 100, "order": 2, "scale": false, "severity": "mild"} | 100 | 4 | 7.17 | 5 |
| sizes_00_s1 | {"conditioning": "mild", "dimension": 1, "n": 100, "order": 2, "scale": false, "severity": "mild"} | 100 | 4 | 7.09 | 5 |
| sizes_00_s2 | {"conditioning": "mild", "dimension": 1, "n": 100, "order": 2, "scale": false, "severity": "mild"} | 100 | 4 | 7.41 | 5 |
| sizes_01_s0 | {"conditioning": "collinear", "dimension": 6, "n": 100, "order": 4, "scale": true, "severity": "heavy"} | 100 | 12 | 2.21e+07 | 5 |
| sizes_01_s1 | {"conditioning": "collinear", "dimension": 6, "n": 100, "order": 4, "scale": true, "severity": "heavy"} | 100 | 12 | 2.13e+07 | 5 |
| sizes_01_s2 | {"conditioning": "collinear", "dimension": 6, "n": 100, "order": 4, "scale": true, "severity": "heavy"} | 100 | 12 | 2.11e+07 | 5 |
| sizes_02_s0 | {"conditioning": "mild", "dimension": 1, "n": 1000, "order": 8, "scale": true, "severity": "heavy"} | 1000 | 11 | 1.35e+03 | 3 |
| sizes_02_s1 | {"conditioning": "mild", "dimension": 1, "n": 1000, "order": 8, "scale": true, "severity": "heavy"} | 1000 | 11 | 1.03e+03 | 3 |
| sizes_02_s2 | {"conditioning": "mild", "dimension": 1, "n": 1000, "order": 8, "scale": true, "severity": "heavy"} | 1000 | 11 | 1.2e+03 | 3 |
| sizes_03_s0 | {"conditioning": "collinear", "dimension": 6, "n": 10000, "order": 8, "scale": false, "severity": "mild"} | 10000 | 15 | 2.01e+07 | 3 |
| sizes_03_s1 | {"conditioning": "collinear", "dimension": 6, "n": 10000, "order": 8, "scale": false, "severity": "mild"} | 10000 | 15 | 1.99e+07 | 3 |
| sizes_03_s2 | {"conditioning": "collinear", "dimension": 6, "n": 10000, "order": 8, "scale": false, "severity": "mild"} | 10000 | 15 | 2.04e+07 | 3 |
| sizes_04_s0 | {"conditioning": "collinear", "dimension": 6, "n": 1000, "order": 2, "scale": true, "severity": "mild"} | 1000 | 10 | 2.11e+07 | 5 |
| sizes_04_s1 | {"conditioning": "collinear", "dimension": 6, "n": 1000, "order": 2, "scale": true, "severity": "mild"} | 1000 | 10 | 2.01e+07 | 5 |
| sizes_04_s2 | {"conditioning": "collinear", "dimension": 6, "n": 1000, "order": 2, "scale": true, "severity": "mild"} | 1000 | 10 | 2.03e+07 | 5 |
| sizes_05_s0 | {"conditioning": "mild", "dimension": 1, "n": 10000, "order": 4, "scale": false, "severity": "heavy"} | 10000 | 6 | 36 | 5 |
| sizes_05_s1 | {"conditioning": "mild", "dimension": 1, "n": 10000, "order": 4, "scale": false, "severity": "heavy"} | 10000 | 6 | 35.9 | 5 |
| sizes_05_s2 | {"conditioning": "mild", "dimension": 1, "n": 10000, "order": 4, "scale": false, "severity": "heavy"} | 10000 | 6 | 36.5 | 5 |
| sizes_06_s0 | {"conditioning": "collinear", "dimension": 1, "n": 1000, "order": 4, "scale": false, "severity": "mild"} | 1000 | 6 | 9.87e+06 | 5 |
| sizes_06_s1 | {"conditioning": "collinear", "dimension": 1, "n": 1000, "order": 4, "scale": false, "severity": "mild"} | 1000 | 6 | 9.82e+06 | 5 |
| sizes_06_s2 | {"conditioning": "collinear", "dimension": 1, "n": 1000, "order": 4, "scale": false, "severity": "mild"} | 1000 | 6 | 9.5e+06 | 5 |
| sizes_07_s0 | {"conditioning": "mild", "dimension": 6, "n": 10000, "order": 2, "scale": true, "severity": "heavy"} | 10000 | 10 | 14.6 | 5 |
| sizes_07_s1 | {"conditioning": "mild", "dimension": 6, "n": 10000, "order": 2, "scale": true, "severity": "heavy"} | 10000 | 10 | 14.4 | 5 |
| sizes_07_s2 | {"conditioning": "mild", "dimension": 6, "n": 10000, "order": 2, "scale": true, "severity": "heavy"} | 10000 | 10 | 14.6 | 5 |
| sizes_08_s0 | {"conditioning": "mild", "dimension": 1, "n": 100, "order": 8, "scale": false, "severity": "mild"} | 100 | 10 | 3.07e+03 | 3 |
| sizes_08_s1 | {"conditioning": "mild", "dimension": 1, "n": 100, "order": 8, "scale": false, "severity": "mild"} | 100 | 10 | 1.55e+03 | 3 |
| sizes_08_s2 | {"conditioning": "mild", "dimension": 1, "n": 100, "order": 8, "scale": false, "severity": "mild"} | 100 | 10 | 2.58e+03 | 3 |
| interactions_00_s0 | {"dimension": 2, "n": 100, "order": 2, "scale": false, "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| interactions_00_s1 | {"dimension": 2, "n": 100, "order": 2, "scale": false, "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| interactions_00_s2 | {"dimension": 2, "n": 100, "order": 2, "scale": false, "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| interactions_01_s0 | {"dimension": 4, "n": 100, "order": 4, "scale": true, "xbasis": "categorical"} | 100 | 21 | 124 | 3 |
| interactions_01_s1 | {"dimension": 4, "n": 100, "order": 4, "scale": true, "xbasis": "categorical"} | 100 | 21 | 108 | 3 |
| interactions_01_s2 | {"dimension": 4, "n": 100, "order": 4, "scale": true, "xbasis": "categorical"} | 100 | 21 | 140 | 3 |
| interactions_02_s0 | {"dimension": 2, "n": 1000, "order": 8, "scale": false, "xbasis": "categorical"} | 1000 | 18 | 1.15e+03 | 3 |
| interactions_02_s1 | {"dimension": 2, "n": 1000, "order": 8, "scale": false, "xbasis": "categorical"} | 1000 | 18 | 1.22e+03 | 3 |
| interactions_02_s2 | {"dimension": 2, "n": 1000, "order": 8, "scale": false, "xbasis": "categorical"} | 1000 | 18 | 1.63e+03 | 3 |
| interactions_03_s0 | {"dimension": 4, "n": 10000, "order": 8, "scale": true, "xbasis": "bernstein"} | 10000 | 37 | 4.64e+03 | 1 |
| interactions_03_s1 | {"dimension": 4, "n": 10000, "order": 8, "scale": true, "xbasis": "bernstein"} | 10000 | 37 | 4.72e+03 | 1 |
| interactions_03_s2 | {"dimension": 4, "n": 10000, "order": 8, "scale": true, "xbasis": "bernstein"} | 10000 | 37 | 4.69e+03 | 1 |
| interactions_04_s0 | {"dimension": 4, "n": 1000, "order": 2, "scale": true, "xbasis": "bernstein"} | 1000 | 13 | 43 | 5 |
| interactions_04_s1 | {"dimension": 4, "n": 1000, "order": 2, "scale": true, "xbasis": "bernstein"} | 1000 | 13 | 48.9 | 5 |
| interactions_04_s2 | {"dimension": 4, "n": 1000, "order": 2, "scale": true, "xbasis": "bernstein"} | 1000 | 13 | 43.7 | 5 |
| interactions_05_s0 | {"dimension": 2, "n": 10000, "order": 4, "scale": false, "xbasis": "bernstein"} | 10000 | 10 | 60 | 3 |
| interactions_05_s1 | {"dimension": 2, "n": 10000, "order": 4, "scale": false, "xbasis": "bernstein"} | 10000 | 10 | 59.6 | 3 |
| interactions_05_s2 | {"dimension": 2, "n": 10000, "order": 4, "scale": false, "xbasis": "bernstein"} | 10000 | 10 | 61.9 | 3 |
| interactions_06_s0 | {"dimension": 2, "n": 10000, "order": 2, "scale": true, "xbasis": "categorical"} | 10000 | 7 | 6.94 | 5 |
| interactions_06_s1 | {"dimension": 2, "n": 10000, "order": 2, "scale": true, "xbasis": "categorical"} | 10000 | 7 | 7.07 | 5 |
| interactions_06_s2 | {"dimension": 2, "n": 10000, "order": 2, "scale": true, "xbasis": "categorical"} | 10000 | 7 | 7 | 5 |
| interactions_07_s0 | {"dimension": 4, "n": 100, "order": 8, "scale": false, "xbasis": "bernstein"} | 100 | 36 | 1.63e+05 | 1 |
| interactions_07_s1 | {"dimension": 4, "n": 100, "order": 8, "scale": false, "xbasis": "bernstein"} | 100 | 36 | 9.76e+04 | 1 |
| interactions_07_s2 | {"dimension": 4, "n": 100, "order": 8, "scale": false, "xbasis": "bernstein"} | 100 | 36 | 7.62e+04 | 1 |
| interactions_08_s0 | {"dimension": 2, "n": 1000, "order": 4, "scale": false, "xbasis": "bernstein"} | 1000 | 10 | 66.2 | 3 |
| interactions_08_s1 | {"dimension": 2, "n": 1000, "order": 4, "scale": false, "xbasis": "bernstein"} | 1000 | 10 | 64.3 | 3 |
| interactions_08_s2 | {"dimension": 2, "n": 1000, "order": 4, "scale": false, "xbasis": "bernstein"} | 1000 | 10 | 58.2 | 3 |
| contract_scale_trunc_left | {"observation": "trunc_left", "path": "scale"} | 100 | 8 | 32.7 | 4 |
| contract_scale_trunc_right | {"observation": "trunc_right", "path": "scale"} | 100 | 8 | 32.7 | 4 |
| contract_scale_trunc_two | {"observation": "trunc_two", "path": "scale"} | 100 | 8 | 32.7 | 4 |
| contract_interaction_trunc_left | {"observation": "trunc_left", "path": "interaction"} | 100 | 10 | 95.6 | 3 |
| contract_interaction_trunc_right | {"observation": "trunc_right", "path": "interaction"} | 100 | 10 | 95.6 | 3 |
| contract_interaction_trunc_two | {"observation": "trunc_two", "path": "interaction"} | 100 | 10 | 95.6 | 3 |
| interaction_exp_offset_cubic | {} | 200 | 12 | 359 | 3 |
| interaction_normal_bernstein | {} | 300 | 15 | 175 | 3 |
| joint_shift_00_s0 | {"conditioning": "none", "design": "none", "dimension": 1, "link": "min_extreme_value", "n": 1000, "observation": "left", "offset": "neg", "order": 8, "severity": "heavy", "weights": "nonuniform"} | 1000 | 9 | 995 | 3 |
| joint_shift_00_s1 | {"conditioning": "none", "design": "none", "dimension": 1, "link": "min_extreme_value", "n": 1000, "observation": "left", "offset": "neg", "order": 8, "severity": "heavy", "weights": "nonuniform"} | 1000 | 9 | 759 | 3 |
| joint_shift_00_s2 | {"conditioning": "none", "design": "none", "dimension": 1, "link": "min_extreme_value", "n": 1000, "observation": "left", "offset": "neg", "order": 8, "severity": "heavy", "weights": "nonuniform"} | 1000 | 9 | 851 | 3 |
| joint_shift_01_s0 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "max_extreme_value", "n": 10000, "observation": "trunc_right", "offset": "pos", "order": 2, "severity": "none", "weights": "nonuniform"} | 10000 | 9 | 2.01e+07 | 5 |
| joint_shift_01_s1 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "max_extreme_value", "n": 10000, "observation": "trunc_right", "offset": "pos", "order": 2, "severity": "none", "weights": "nonuniform"} | 10000 | 9 | 1.99e+07 | 5 |
| joint_shift_01_s2 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "max_extreme_value", "n": 10000, "observation": "trunc_right", "offset": "pos", "order": 2, "severity": "none", "weights": "nonuniform"} | 10000 | 9 | 2.05e+07 | 5 |
| joint_shift_02_s0 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "logistic", "n": 10000, "observation": "left", "offset": "varying", "order": 2, "severity": "heavy", "weights": "unit"} | 10000 | 9 | 2.01e+07 | 5 |
| joint_shift_02_s1 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "logistic", "n": 10000, "observation": "left", "offset": "varying", "order": 2, "severity": "heavy", "weights": "unit"} | 10000 | 9 | 1.99e+07 | 5 |
| joint_shift_02_s2 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "logistic", "n": 10000, "observation": "left", "offset": "varying", "order": 2, "severity": "heavy", "weights": "unit"} | 10000 | 9 | 2.05e+07 | 5 |
| joint_shift_03_s0 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "laplace", "n": 1000, "observation": "exact", "offset": "pos", "order": 8, "severity": "none", "weights": "unit"} | 1000 | 15 | 2.08e+07 | 3 |
| joint_shift_03_s1 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "laplace", "n": 1000, "observation": "exact", "offset": "pos", "order": 8, "severity": "none", "weights": "unit"} | 1000 | 15 | 1.98e+07 | 3 |
| joint_shift_03_s2 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "laplace", "n": 1000, "observation": "exact", "offset": "pos", "order": 8, "severity": "none", "weights": "unit"} | 1000 | 15 | 2.01e+07 | 3 |
| joint_shift_04_s0 | {"conditioning": "collinear", "design": "shift_scale", "dimension": 6, "link": "min_extreme_value", "n": 10000, "observation": "interval", "offset": "neg", "order": 2, "severity": "none", "weights": "unit"} | 10000 | 10 | 2.04e+07 | 5 |
| joint_shift_04_s1 | {"conditioning": "collinear", "design": "shift_scale", "dimension": 6, "link": "min_extreme_value", "n": 10000, "observation": "interval", "offset": "neg", "order": 2, "severity": "none", "weights": "unit"} | 10000 | 10 | 2.02e+07 | 5 |
| joint_shift_04_s2 | {"conditioning": "collinear", "design": "shift_scale", "dimension": 6, "link": "min_extreme_value", "n": 10000, "observation": "interval", "offset": "neg", "order": 2, "severity": "none", "weights": "unit"} | 10000 | 10 | 2.08e+07 | 5 |
| joint_shift_05_s0 | {"conditioning": "none", "design": "none", "dimension": 1, "link": "exponential", "n": 10000, "observation": "trunc_left", "offset": "neg", "order": 2, "severity": "none", "weights": "unit"} | 10000 | 3 | 6.78 | 5 |
| joint_shift_05_s1 | {"conditioning": "none", "design": "none", "dimension": 1, "link": "exponential", "n": 10000, "observation": "trunc_left", "offset": "neg", "order": 2, "severity": "none", "weights": "unit"} | 10000 | 3 | 6.89 | 5 |
| joint_shift_05_s2 | {"conditioning": "none", "design": "none", "dimension": 1, "link": "exponential", "n": 10000, "observation": "trunc_left", "offset": "neg", "order": 2, "severity": "none", "weights": "unit"} | 10000 | 3 | 6.81 | 5 |
| joint_shift_06_s0 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "exponential", "n": 1000, "observation": "trunc_two", "offset": "varying", "order": 8, "severity": "none", "weights": "nonuniform"} | 1000 | 15 | 2.08e+07 | 3 |
| joint_shift_06_s1 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "exponential", "n": 1000, "observation": "trunc_two", "offset": "varying", "order": 8, "severity": "none", "weights": "nonuniform"} | 1000 | 15 | 1.98e+07 | 3 |
| joint_shift_06_s2 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "exponential", "n": 1000, "observation": "trunc_two", "offset": "varying", "order": 8, "severity": "none", "weights": "nonuniform"} | 1000 | 15 | 2.01e+07 | 3 |
| joint_shift_07_s0 | {"conditioning": "collinear", "design": "scale", "dimension": 1, "link": "laplace", "n": 10000, "observation": "right", "offset": "pos", "order": 2, "severity": "heavy", "weights": "unit"} | 10000 | 4 | 4.48e+07 | 5 |
| joint_shift_07_s1 | {"conditioning": "collinear", "design": "scale", "dimension": 1, "link": "laplace", "n": 10000, "observation": "right", "offset": "pos", "order": 2, "severity": "heavy", "weights": "unit"} | 10000 | 4 | 4.51e+07 | 5 |
| joint_shift_07_s2 | {"conditioning": "collinear", "design": "scale", "dimension": 1, "link": "laplace", "n": 10000, "observation": "right", "offset": "pos", "order": 2, "severity": "heavy", "weights": "unit"} | 10000 | 4 | 4.47e+07 | 5 |
| joint_shift_08_s0 | {"conditioning": "collinear", "design": "scale", "dimension": 1, "link": "max_extreme_value", "n": 1000, "observation": "interval", "offset": "neg", "order": 8, "severity": "none", "weights": "unit"} | 1000 | 10 | 2.95e+07 | 3 |
| joint_shift_08_s1 | {"conditioning": "collinear", "design": "scale", "dimension": 1, "link": "max_extreme_value", "n": 1000, "observation": "interval", "offset": "neg", "order": 8, "severity": "none", "weights": "unit"} | 1000 | 10 | 2.94e+07 | 3 |
| joint_shift_08_s2 | {"conditioning": "collinear", "design": "scale", "dimension": 1, "link": "max_extreme_value", "n": 1000, "observation": "interval", "offset": "neg", "order": 8, "severity": "none", "weights": "unit"} | 1000 | 10 | 2.81e+07 | 3 |
| joint_shift_09_s0 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "logistic", "n": 1000, "observation": "trunc_left", "offset": "neg", "order": 8, "severity": "none", "weights": "unit"} | 1000 | 15 | 2.08e+07 | 3 |
| joint_shift_09_s1 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "logistic", "n": 1000, "observation": "trunc_left", "offset": "neg", "order": 8, "severity": "none", "weights": "unit"} | 1000 | 15 | 1.98e+07 | 3 |
| joint_shift_09_s2 | {"conditioning": "collinear", "design": "shift", "dimension": 6, "link": "logistic", "n": 1000, "observation": "trunc_left", "offset": "neg", "order": 8, "severity": "none", "weights": "unit"} | 1000 | 15 | 2.01e+07 | 3 |
| joint_shift_10_s0 | {"conditioning": "collinear", "design": "shift_scale", "dimension": 1, "link": "logistic", "n": 10000, "observation": "exact", "offset": "varying", "order": 2, "severity": "none", "weights": "nonuniform"} | 10000 | 5 | 1.45e+08 | 5 |
| joint_shift_10_s1 | {"conditioning": "collinear", "design": "shift_scale", "dimension": 1, "link": "logistic", "n": 10000, "observation": "exact", "offset": "varying", "order": 2, "severity": "none", "weights": "nonuniform"} | 10000 | 5 | 1.43e+08 | 5 |
| joint_shift_10_s2 | {"conditioning": "collinear", "design": "shift_scale", "dimension": 1, "link": "logistic", "n": 10000, "observation": "exact", "offset": "varying", "order": 2, "severity": "none", "weights": "nonuniform"} | 10000 | 5 | 1.46e+08 | 5 |
| joint_shift_11_s0 | {"conditioning": "mild", "design": "shift", "dimension": 6, "link": "exponential", "n": 1000, "observation": "trunc_right", "offset": "zero", "order": 8, "severity": "none", "weights": "nonuniform"} | 1000 | 15 | 1.14e+03 | 1 |
| joint_shift_11_s1 | {"conditioning": "mild", "design": "shift", "dimension": 6, "link": "exponential", "n": 1000, "observation": "trunc_right", "offset": "zero", "order": 8, "severity": "none", "weights": "nonuniform"} | 1000 | 15 | 1.33e+03 | 1 |
| joint_shift_11_s2 | {"conditioning": "mild", "design": "shift", "dimension": 6, "link": "exponential", "n": 1000, "observation": "trunc_right", "offset": "zero", "order": 8, "severity": "none", "weights": "nonuniform"} | 1000 | 15 | 1.24e+03 | 1 |
| joint_shift_12_s0 | {"conditioning": "mild", "design": "shift", "dimension": 1, "link": "min_extreme_value", "n": 10000, "observation": "trunc_two", "offset": "varying", "order": 2, "severity": "none", "weights": "unit"} | 10000 | 4 | 6.78 | 5 |
| joint_shift_12_s1 | {"conditioning": "mild", "design": "shift", "dimension": 1, "link": "min_extreme_value", "n": 10000, "observation": "trunc_two", "offset": "varying", "order": 2, "severity": "none", "weights": "unit"} | 10000 | 4 | 6.89 | 5 |
| joint_shift_12_s2 | {"conditioning": "mild", "design": "shift", "dimension": 1, "link": "min_extreme_value", "n": 10000, "observation": "trunc_two", "offset": "varying", "order": 2, "severity": "none", "weights": "unit"} | 10000 | 4 | 6.81 | 5 |
| joint_shift_13_s0 | {"conditioning": "collinear", "design": "shift", "dimension": 1, "link": "exponential", "n": 10000, "observation": "right", "offset": "pos", "order": 2, "severity": "heavy", "weights": "nonuniform"} | 10000 | 4 | 1.19e+07 | 5 |
| joint_shift_13_s1 | {"conditioning": "collinear", "design": "shift", "dimension": 1, "link": "exponential", "n": 10000, "observation": "right", "offset": "pos", "order": 2, "severity": "heavy", "weights": "nonuniform"} | 10000 | 4 | 1.19e+07 | 5 |
| joint_shift_13_s2 | {"conditioning": "collinear", "design": "shift", "dimension": 1, "link": "exponential", "n": 10000, "observation": "right", "offset": "pos", "order": 2, "severity": "heavy", "weights": "nonuniform"} | 10000 | 4 | 1.18e+07 | 5 |
| joint_shift_14_s0 | {"conditioning": "collinear", "design": "shift_scale", "dimension": 6, "link": "max_extreme_value", "n": 10000, "observation": "left", "offset": "zero", "order": 4, "severity": "heavy", "weights": "nonuniform"} | 10000 | 12 | 2.04e+07 | 5 |
| joint_shift_14_s1 | {"conditioning": "collinear", "design": "shift_scale", "dimension": 6, "link": "max_extreme_value", "n": 10000, "observation": "left", "offset": "zero", "order": 4, "severity": "heavy", "weights": "nonuniform"} | 10000 | 12 | 2.02e+07 | 5 |
| joint_shift_14_s2 | {"conditioning": "collinear", "design": "shift_scale", "dimension": 6, "link": "max_extreme_value", "n": 10000, "observation": "left", "offset": "zero", "order": 4, "severity": "heavy", "weights": "nonuniform"} | 10000 | 12 | 2.08e+07 | 5 |
| joint_interaction_00_s0 | {"design": "none", "dimension": 2, "link": "logistic", "n": 100, "observation": "exact", "offset": "pos", "order": 2, "scale": false, "weights": "nonuniform", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_00_s1 | {"design": "none", "dimension": 2, "link": "logistic", "n": 100, "observation": "exact", "offset": "pos", "order": 2, "scale": false, "weights": "nonuniform", "xbasis": "bernstein"} | 100 | 6 | 13.4 | 5 |
| joint_interaction_00_s2 | {"design": "none", "dimension": 2, "link": "logistic", "n": 100, "observation": "exact", "offset": "pos", "order": 2, "scale": false, "weights": "nonuniform", "xbasis": "bernstein"} | 100 | 6 | 14.8 | 5 |
| joint_interaction_01_s0 | {"design": "scale", "dimension": 4, "link": "min_extreme_value", "n": 1000, "observation": "exact", "offset": "neg", "order": 4, "scale": true, "weights": "nonuniform", "xbasis": "categorical"} | 1000 | 21 | 47.6 | 3 |
| joint_interaction_01_s1 | {"design": "scale", "dimension": 4, "link": "min_extreme_value", "n": 1000, "observation": "exact", "offset": "neg", "order": 4, "scale": true, "weights": "nonuniform", "xbasis": "categorical"} | 1000 | 21 | 58.9 | 3 |
| joint_interaction_01_s2 | {"design": "scale", "dimension": 4, "link": "min_extreme_value", "n": 1000, "observation": "exact", "offset": "neg", "order": 4, "scale": true, "weights": "nonuniform", "xbasis": "categorical"} | 1000 | 21 | 42.1 | 3 |
| joint_interaction_02_s0 | {"design": "none", "dimension": 2, "link": "max_extreme_value", "n": 10000, "observation": "exact", "offset": "varying", "order": 8, "scale": false, "weights": "nonuniform", "xbasis": "bernstein"} | 10000 | 18 | 1.39e+03 | 3 |
| joint_interaction_02_s1 | {"design": "none", "dimension": 2, "link": "max_extreme_value", "n": 10000, "observation": "exact", "offset": "varying", "order": 8, "scale": false, "weights": "nonuniform", "xbasis": "bernstein"} | 10000 | 18 | 1.48e+03 | 3 |
| joint_interaction_02_s2 | {"design": "none", "dimension": 2, "link": "max_extreme_value", "n": 10000, "observation": "exact", "offset": "varying", "order": 8, "scale": false, "weights": "nonuniform", "xbasis": "bernstein"} | 10000 | 18 | 1.43e+03 | 3 |
| joint_interaction_03_s0 | {"design": "scale", "dimension": 4, "link": "logistic", "n": 1000, "observation": "exact", "offset": "varying", "order": 4, "scale": true, "weights": "unit", "xbasis": "categorical"} | 1000 | 21 | 48 | 3 |
| joint_interaction_03_s1 | {"design": "scale", "dimension": 4, "link": "logistic", "n": 1000, "observation": "exact", "offset": "varying", "order": 4, "scale": true, "weights": "unit", "xbasis": "categorical"} | 1000 | 21 | 45.4 | 3 |
| joint_interaction_03_s2 | {"design": "scale", "dimension": 4, "link": "logistic", "n": 1000, "observation": "exact", "offset": "varying", "order": 4, "scale": true, "weights": "unit", "xbasis": "categorical"} | 1000 | 21 | 41.8 | 3 |
| joint_interaction_04_s0 | {"design": "scale", "dimension": 4, "link": "max_extreme_value", "n": 1000, "observation": "exact", "offset": "pos", "order": 4, "scale": true, "weights": "unit", "xbasis": "categorical"} | 1000 | 21 | 48 | 3 |
| joint_interaction_04_s1 | {"design": "scale", "dimension": 4, "link": "max_extreme_value", "n": 1000, "observation": "exact", "offset": "pos", "order": 4, "scale": true, "weights": "unit", "xbasis": "categorical"} | 1000 | 21 | 45.4 | 3 |
| joint_interaction_04_s2 | {"design": "scale", "dimension": 4, "link": "max_extreme_value", "n": 1000, "observation": "exact", "offset": "pos", "order": 4, "scale": true, "weights": "unit", "xbasis": "categorical"} | 1000 | 21 | 41.8 | 3 |
| joint_interaction_05_s0 | {"design": "none", "dimension": 2, "link": "exponential", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_05_s1 | {"design": "none", "dimension": 2, "link": "exponential", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_05_s2 | {"design": "none", "dimension": 2, "link": "exponential", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| joint_interaction_06_s0 | {"design": "none", "dimension": 2, "link": "min_extreme_value", "n": 10000, "observation": "exact", "offset": "pos", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.53e+03 | 3 |
| joint_interaction_06_s1 | {"design": "none", "dimension": 2, "link": "min_extreme_value", "n": 10000, "observation": "exact", "offset": "pos", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.37e+03 | 3 |
| joint_interaction_06_s2 | {"design": "none", "dimension": 2, "link": "min_extreme_value", "n": 10000, "observation": "exact", "offset": "pos", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.51e+03 | 3 |
| joint_interaction_07_s0 | {"design": "none", "dimension": 2, "link": "laplace", "n": 10000, "observation": "exact", "offset": "neg", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.53e+03 | 3 |
| joint_interaction_07_s1 | {"design": "none", "dimension": 2, "link": "laplace", "n": 10000, "observation": "exact", "offset": "neg", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.37e+03 | 3 |
| joint_interaction_07_s2 | {"design": "none", "dimension": 2, "link": "laplace", "n": 10000, "observation": "exact", "offset": "neg", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.51e+03 | 3 |
| joint_interaction_08_s0 | {"design": "scale", "dimension": 4, "link": "laplace", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": true, "weights": "nonuniform", "xbasis": "categorical"} | 100 | 13 | 12.7 | 5 |
| joint_interaction_08_s1 | {"design": "scale", "dimension": 4, "link": "laplace", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": true, "weights": "nonuniform", "xbasis": "categorical"} | 100 | 13 | 11.6 | 5 |
| joint_interaction_08_s2 | {"design": "scale", "dimension": 4, "link": "laplace", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": true, "weights": "nonuniform", "xbasis": "categorical"} | 100 | 13 | 16.2 | 5 |
| joint_interaction_09_s0 | {"design": "none", "dimension": 4, "link": "exponential", "n": 1000, "observation": "exact", "offset": "zero", "order": 4, "scale": false, "weights": "nonuniform", "xbasis": "categorical"} | 1000 | 20 | 47.5 | 2 |
| joint_interaction_09_s1 | {"design": "none", "dimension": 4, "link": "exponential", "n": 1000, "observation": "exact", "offset": "zero", "order": 4, "scale": false, "weights": "nonuniform", "xbasis": "categorical"} | 1000 | 20 | 58.8 | 2 |
| joint_interaction_09_s2 | {"design": "none", "dimension": 4, "link": "exponential", "n": 1000, "observation": "exact", "offset": "zero", "order": 4, "scale": false, "weights": "nonuniform", "xbasis": "categorical"} | 1000 | 20 | 42.1 | 2 |
| joint_interaction_10_s0 | {"design": "none", "dimension": 2, "link": "logistic", "n": 10000, "observation": "exact", "offset": "zero", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.53e+03 | 3 |
| joint_interaction_10_s1 | {"design": "none", "dimension": 2, "link": "logistic", "n": 10000, "observation": "exact", "offset": "zero", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.37e+03 | 3 |
| joint_interaction_10_s2 | {"design": "none", "dimension": 2, "link": "logistic", "n": 10000, "observation": "exact", "offset": "zero", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.51e+03 | 3 |
| joint_interaction_11_s0 | {"design": "none", "dimension": 2, "link": "min_extreme_value", "n": 100, "observation": "exact", "offset": "zero", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_11_s1 | {"design": "none", "dimension": 2, "link": "min_extreme_value", "n": 100, "observation": "exact", "offset": "zero", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_11_s2 | {"design": "none", "dimension": 2, "link": "min_extreme_value", "n": 100, "observation": "exact", "offset": "zero", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| joint_interaction_12_s0 | {"design": "none", "dimension": 2, "link": "max_extreme_value", "n": 100, "observation": "exact", "offset": "zero", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_12_s1 | {"design": "none", "dimension": 2, "link": "max_extreme_value", "n": 100, "observation": "exact", "offset": "zero", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_12_s2 | {"design": "none", "dimension": 2, "link": "max_extreme_value", "n": 100, "observation": "exact", "offset": "zero", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| joint_interaction_13_s0 | {"design": "none", "dimension": 2, "link": "exponential", "n": 10000, "observation": "exact", "offset": "pos", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.53e+03 | 3 |
| joint_interaction_13_s1 | {"design": "none", "dimension": 2, "link": "exponential", "n": 10000, "observation": "exact", "offset": "pos", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.37e+03 | 3 |
| joint_interaction_13_s2 | {"design": "none", "dimension": 2, "link": "exponential", "n": 10000, "observation": "exact", "offset": "pos", "order": 8, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 10000 | 18 | 1.51e+03 | 3 |
| joint_interaction_14_s0 | {"design": "none", "dimension": 2, "link": "laplace", "n": 1000, "observation": "exact", "offset": "zero", "order": 4, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 1000 | 10 | 66.2 | 3 |
| joint_interaction_14_s1 | {"design": "none", "dimension": 2, "link": "laplace", "n": 1000, "observation": "exact", "offset": "zero", "order": 4, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 1000 | 10 | 64.3 | 3 |
| joint_interaction_14_s2 | {"design": "none", "dimension": 2, "link": "laplace", "n": 1000, "observation": "exact", "offset": "zero", "order": 4, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 1000 | 10 | 58.2 | 3 |
| joint_interaction_15_s0 | {"design": "none", "dimension": 2, "link": "normal", "n": 100, "observation": "exact", "offset": "pos", "order": 2, "scale": false, "weights": "nonuniform", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_15_s1 | {"design": "none", "dimension": 2, "link": "normal", "n": 100, "observation": "exact", "offset": "pos", "order": 2, "scale": false, "weights": "nonuniform", "xbasis": "bernstein"} | 100 | 6 | 13.4 | 5 |
| joint_interaction_15_s2 | {"design": "none", "dimension": 2, "link": "normal", "n": 100, "observation": "exact", "offset": "pos", "order": 2, "scale": false, "weights": "nonuniform", "xbasis": "bernstein"} | 100 | 6 | 14.8 | 5 |
| joint_interaction_16_s0 | {"design": "none", "dimension": 2, "link": "normal", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_16_s1 | {"design": "none", "dimension": 2, "link": "normal", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_16_s2 | {"design": "none", "dimension": 2, "link": "normal", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| joint_interaction_17_s0 | {"design": "none", "dimension": 2, "link": "normal", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_17_s1 | {"design": "none", "dimension": 2, "link": "normal", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_17_s2 | {"design": "none", "dimension": 2, "link": "normal", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| joint_interaction_18_s0 | {"design": "none", "dimension": 2, "link": "logistic", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_18_s1 | {"design": "none", "dimension": 2, "link": "logistic", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_18_s2 | {"design": "none", "dimension": 2, "link": "logistic", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| joint_interaction_19_s0 | {"design": "none", "dimension": 2, "link": "min_extreme_value", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_19_s1 | {"design": "none", "dimension": 2, "link": "min_extreme_value", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_19_s2 | {"design": "none", "dimension": 2, "link": "min_extreme_value", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| joint_interaction_20_s0 | {"design": "none", "dimension": 2, "link": "max_extreme_value", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_20_s1 | {"design": "none", "dimension": 2, "link": "max_extreme_value", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_20_s2 | {"design": "none", "dimension": 2, "link": "max_extreme_value", "n": 100, "observation": "exact", "offset": "neg", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| joint_interaction_21_s0 | {"design": "none", "dimension": 2, "link": "exponential", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_21_s1 | {"design": "none", "dimension": 2, "link": "exponential", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_21_s2 | {"design": "none", "dimension": 2, "link": "exponential", "n": 100, "observation": "exact", "offset": "varying", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
| joint_interaction_22_s0 | {"design": "none", "dimension": 2, "link": "laplace", "n": 100, "observation": "exact", "offset": "pos", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.7 | 5 |
| joint_interaction_22_s1 | {"design": "none", "dimension": 2, "link": "laplace", "n": 100, "observation": "exact", "offset": "pos", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.8 | 5 |
| joint_interaction_22_s2 | {"design": "none", "dimension": 2, "link": "laplace", "n": 100, "observation": "exact", "offset": "pos", "order": 2, "scale": false, "weights": "unit", "xbasis": "bernstein"} | 100 | 6 | 13.3 | 5 |
