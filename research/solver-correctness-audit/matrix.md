# Solver/path validity matrix (#174)

Cell = raw solver status (✓ converged / ✗ not) + independent verdict (A accepted / R rejected / I inconclusive) under the #172 gates; `rN` = N restart attempts used; † = an earlier attempt was independently accepted but a different one was returned. R0 = `max_restarts=0`, R3 = package default (3). `random_state=0`, package default start.

| case | auglag R0 | auglag R3 | slsqp R0 | slsqp R3 | trust-constr R0 | trust-constr R3 |
|---|---|---|---|---|---|---|
| `161_exponential_literal` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `161_exponential_corrected` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `162_normal_literal` | ✗R | ✗Rr3 | ✓R | ✓R | ✓R | ✓R |
| `162_normal_corrected` | ✓A | ✓A | ✓R | ✓R | ✓A | ✓A |
| `162_logistic_literal` | ✗R | ✗Rr3 | ✗R | ✗Rr3 | ✗R | ✗Rr3 |
| `162_logistic_corrected` | ✓A | ✓A | ✓R | ✓R | ✓A | ✓A |
| `163_NONE` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `163_LEFT` | ✓A | ✓A | ✓R | ✓R | ✓I | ✓I |
| `163_INTERVAL` | ✓A | ✓A | ✓R | ✓R | ✓I | ✓I |
| `160_offset_-0.5` | ✓A | ✓A | ✗A | ✗R†r3 | ✓A | ✓A |
| `160_offset_+0.5` | ✓A | ✓A | ✗R | ✗R†r3 | ✓A | ✓A |
| `165_unscaled` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `165_scaled` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `coverage_interval_shift_False_offset_-0.2` | ✗R | ✗Rr3 | ✓A | ✓A | ✓I | ✓I |
| `coverage_interval_shift_False_offset_+0.2` | ✗R | ✗Rr3 | ✓R | ✓R | ✗R | ✓Ir1 |
| `coverage_interval_shift_True_offset_-0.2` | ✗R | ✗Rr3 | ✓A | ✓A | ✗R | ✓Ir1 |
| `coverage_interval_shift_True_offset_+0.2` | ✗R | ✗Rr3 | ✓A | ✓A | ✓I | ✓I |
| `family_normal_exact` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `family_logistic_exact` | ✓R | ✓R | ✓R | ✓R | ✓A | ✓A |
| `family_min_extreme_value_exact` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `family_max_extreme_value_exact` | ✓A | ✓A | ✓A | ✓A | ✓I | ✓I |
| `family_laplace_exact` | ✗R | ✗Rr3 | ✓I | ✓I | ✗I | ✗Ir3 |
| `family_exponential_exact` | ✓R | ✓R | ✓A | ✓A | ✓A | ✓A |
| `family_normal_right` | ✓R | ✓R | ✓R | ✓R | ✓I | ✓I |
| `family_min_extreme_value_right` | ✓R | ✓R | ✓A | ✓A | ✓I | ✓I |
| `family_exponential_right` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `family_normal_interval` | ✓I | ✓I | ✓A | ✓A | ✓R | ✓R |
| `weights_global_1e-08` | ✓R | ✓R | ✓A | ✓A | ✓R | ✓R |
| `weights_global_1e+08` | ✗R | ✗Rr1 | ✓A | ✓A | ✓A | ✓A |
| `weights_nonuniform` | ✓I | ✓I | ✓A | ✓A | ✓A | ✓A |
| `weights_zero_rows` | ✓R | ✓R | ✓A | ✓A | ✓A | ✓A |
| `pin_beta0` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `lower_upper` | ✓A | ✓A | ✓R | ✓R | ✓A | ✓A |
| `160_offset_-0.5_weights_1e-08` | ✓R | ✓R | ✗A | ✗Ar1 | ✓R | ✓R |
| `160_offset_-0.5_weights_1e+08` | ✗R | ✗Rr3 | ✗A | ✗Ar1 | ✓A | ✓A |
| `165_scaled_pin_beta` | ✓A | ✓A | ✓A | ✓A | ✓A | ✓A |
| `interaction_exp_offset_cubic` | ✗R | ✗Rr3 | ✓A | ✓A | ✓R | ✓R |
| `interaction_normal_bernstein` | ✓A | ✓A | ✓A | ✓A | ✓I | ✓I |
| `coxph_scaled_R_parity` | ✓R | ✓R | ✓R | ✓R | ✓I | ✓I |

## Raw status versus independent verdict

| solver | budget | ✓A | ✓R (false success) | ✓I | ✗A (false failure) | ✗R | ✗I | other |
|---|---|---|---|---|---|---|---|---|
| auglag | R0 | 19 | 8 | 2 | 0 | 10 | 0 | 0 |
| auglag | R3 | 19 | 8 | 2 | 0 | 10 | 0 | 0 |
| slsqp | R0 | 23 | 10 | 1 | 3 | 2 | 0 | 0 |
| slsqp | R3 | 23 | 10 | 1 | 2 | 3 | 0 | 0 |
| trust-constr | R0 | 21 | 5 | 9 | 0 | 3 | 1 | 0 |
| trust-constr | R3 | 21 | 5 | 11 | 0 | 1 | 1 | 0 |

## Restart selection (R3 runs)

- `162_normal_literal` auglag: attempts ✗R(viol 0.0e+00, F -1.488763993), ✗R(viol 1.1e-01, F -1.433447985), ✗R(viol 2.1e-01, F -1.413869383), ✗R(viol 1.0e+00, F -1.343692180); returned attempt None, final ✗Rr3
- `162_logistic_literal` auglag: attempts ✗R(viol 0.0e+00, F -1.642359599), ✗R(viol 0.0e+00, F -1.512960522), ✗R(viol 0.0e+00, F -1.580331640), ✗R(viol 0.0e+00, F -1.495247837); returned attempt None, final ✗Rr3
- `162_logistic_literal` slsqp: attempts ✗R(viol 0.0e+00, F 438761576341705762959291742652222466665172294047969593273756527349565279175443050918157633880738241334442399039488050411282150507731650472868829543440101852957937098034821886918856560395478829995344002747747832032215867256341107929544643084942530333114368.000000000), ✗R(viol 1.6e-06, F 1634463497750658165594892440860808831669448498151643003003421582446948233222899491854696751886630515122618117785450946049997829315742034938110656265017802239461814954517556827199617020009891250884098306080768.000000000), ✗R(viol 0.0e+00, F 39365652414799770846951671046503813746204407932291476050507925840484506796032.000000000), ✗R(viol 3.5e-07, F 1228048871210039228157218679003394417807885062682494361183185174417405736845707299459511971562960187180853277840719740928.000000000); returned attempt 0, final ✗Rr3
- `162_logistic_literal` trust-constr: attempts ✗R(viol 0.0e+00, F -1.386021618), ✗R(viol 0.0e+00, F -1.348792990), ✗R(viol 0.0e+00, F -1.375886218), ✗R(viol 0.0e+00, F -1.417495954); returned attempt 3, final ✗Rr3
- `160_offset_-0.5` slsqp: attempts ✗A(viol 4.4e-10, F 0.025662826), ✗A(viol 9.7e-10, F 0.025662826), ✗R(viol 1.8e-09, F 0.025662825), ✗A(viol 8.3e-10, F 0.025662826); returned attempt 2, final ✗R†r3
- `160_offset_+0.5` slsqp: attempts ✗R(viol 9.7e-09, F 0.025662817), ✗R(viol 2.4e-09, F 0.025662824), ✗A(viol 9.3e-09, F 0.025662817), ✗R(viol 3.9e-08, F 0.025662786); returned attempt 3, final ✗R†r3
- `coverage_interval_shift_False_offset_-0.2` auglag: attempts ✗R(viol 2.4e-15, F 1.681440485), ✗R(viol 5.7e-02, F 1.581926165), ✗R(viol 5.7e-02, F 1.581921172), ✗R(viol 5.7e-02, F 1.581901329); returned attempt 3, final ✗Rr3
- `coverage_interval_shift_False_offset_+0.2` auglag: attempts ✗R(viol 6.9e-04, F 1.609322438), ✗R(viol 7.0e-04, F 1.609322338), ✗R(viol 7.0e-04, F 1.609322187), ✗R(viol 7.0e-04, F 1.609321967); returned attempt 3, final ✗Rr3
- `coverage_interval_shift_False_offset_+0.2` trust-constr: attempts ✗R(viol 0.0e+00, F 1.995446182), ✓I(viol 0.0e+00, F 1.609487108); returned attempt 1, final ✓Ir1
- `coverage_interval_shift_True_offset_-0.2` auglag: attempts ✗R(viol 8.2e-17, F 1.681440485), ✗R(viol 1.5e-02, F 1.601613254), ✗R(viol 1.5e-02, F 1.601613254), ✗R(viol 1.5e-02, F 1.601613254); returned attempt 2, final ✗Rr3
- `coverage_interval_shift_True_offset_-0.2` trust-constr: attempts ✗R(viol 0.0e+00, F 2.265821214), ✓I(viol 0.0e+00, F 1.609487309); returned attempt 1, final ✓Ir1
- `coverage_interval_shift_True_offset_+0.2` auglag: attempts ✗R(viol 7.6e-07, F 1.609488336), ✗R(viol 4.1e-02, F 1.599358802), ✗R(viol 4.1e-02, F 1.599361789), ✗R(viol 4.1e-02, F 1.599364478); returned attempt 1, final ✗Rr3
- `family_laplace_exact` auglag: attempts ✗R(viol 1.8e-02, F 0.825733028), ✗R(viol 1.4e-02, F 0.825714627), ✗R(viol 7.3e-02, F 0.823515651), ✗R(viol 2.4e-04, F 0.826212733); returned attempt 2, final ✗Rr3
- `family_laplace_exact` trust-constr: attempts ✗I(viol 0.0e+00, F 0.833407388), ✗I(viol 0.0e+00, F 0.832232927), ✗I(viol 0.0e+00, F 0.833255640), ✓I(viol 0.0e+00, F 0.832815583); returned attempt 1, final ✗Ir3
- `weights_global_1e+08` auglag: attempts ✗R(viol 3.1e-02, F 0.886824008), ✓I(viol 0.0e+00, F 0.892498456); returned attempt 0, final ✗Rr1
- `160_offset_-0.5_weights_1e-08` slsqp: attempts ✗A(viol 1.8e-09, F 0.025662825), ✓R(viol 0.0e+00, F 0.025662827); returned attempt 0, final ✗Ar1
- `160_offset_-0.5_weights_1e+08` auglag: attempts ✗R(viol nan, F nan), ✗R(viol nan, F nan), ✗R(viol nan, F nan), ✗R(viol nan, F nan); returned attempt 3, final ✗Rr3
- `160_offset_-0.5_weights_1e+08` slsqp: attempts ✗A(viol 1.8e-09, F 0.025662825), ✓R(viol 0.0e+00, F 0.025662827); returned attempt 0, final ✗Ar1
- `interaction_exp_offset_cubic` auglag: attempts ✗R(viol 1.6e-10, F 0.016037036), ✗R(viol 7.3e-10, F 0.016037036), ✗R(viol 1.7e-08, F 0.016037043), ✗R(viol 1.2e-09, F 0.016037034); returned attempt 3, final ✗Rr3

## Five-start diagnostic (zero internal restarts)

| case | solver | starts: status+verdict | accepted F range |
|---|---|---|---|
| `160_offset_+0.5` | auglag | ✓A ✓A ✓A ✓A ✓A | 0.025662827 – 0.025662829 |
| `160_offset_+0.5` | slsqp | ✗R ✗R ✗A ✗R ✗A | 0.025662822 – 0.025662824 |
| `160_offset_+0.5` | trust-constr | ✓A ✓A ✓A ✓A ✓A | 0.025662827 – 0.025662841 |
| `160_offset_-0.5` | auglag | ✓A ✓A ✓A ✓A n/r | 0.025662827 – 0.025662827 |
| `160_offset_-0.5` | slsqp | ✗A ✗A ✗A ✗R n/r | 0.025662824 – 0.025662826 |
| `160_offset_-0.5` | trust-constr | ✓A ✓A ✓A ✓I n/r | 0.025662829 – 0.025662829 |
| `160_offset_-0.5_weights_1e+08` | auglag | ✗R ✗R ✗R ✗R n/r | none accepted |
| `160_offset_-0.5_weights_1e+08` | slsqp | ✗A ✗A ✓A ✓A n/r | 0.025662821 – 0.025662827 |
| `160_offset_-0.5_weights_1e+08` | trust-constr | ✓A ✓A ✓I ✓A n/r | 0.025662827 – 0.025662827 |
| `160_offset_-0.5_weights_1e-08` | auglag | ✓R ✓R ✓R ✓R n/r | none accepted |
| `160_offset_-0.5_weights_1e-08` | slsqp | ✗A ✗A ✓A ✓A n/r | 0.025662821 – 0.025662827 |
| `160_offset_-0.5_weights_1e-08` | trust-constr | ✓R ✓R ✓R ✓R n/r | none accepted |
| `162_logistic_corrected` | auglag | ✓A ✓A ✓A ✓A ✓A | 0.438756707 – 0.438756708 |
| `162_logistic_corrected` | slsqp | ✓R ✓A ✓A ✓A ✓A | 0.438756707 – 0.438756707 |
| `162_logistic_corrected` | trust-constr | ✓A ✓A ✓A ✓A ✓A | 0.438756707 – 0.438756707 |
| `162_logistic_literal` | auglag | ✗R ✗R ✗R ✗R ✗R | none accepted |
| `162_logistic_literal` | slsqp | ✗R ✗R ✗R ✗R ✗R | none accepted |
| `162_logistic_literal` | trust-constr | ✗R ✗R ✗R ✗R ✗R | none accepted |
| `162_normal_corrected` | auglag | ✓A ✓A ✓A ✓R ✓A | 0.422769051 – 0.422769052 |
| `162_normal_corrected` | slsqp | ✓R ✓A ✓A ✓A ✓R | 0.422769052 – 0.422769052 |
| `162_normal_corrected` | trust-constr | ✓A ✓A ✓A ✓A ✓A | 0.422769052 – 0.422769052 |
| `162_normal_literal` | auglag | ✗R ✗R ✗R ✗R ✗R | none accepted |
| `162_normal_literal` | slsqp | ✓R ✗R ✗R ✗R ✓R | none accepted |
| `162_normal_literal` | trust-constr | ✓R ✓R ✓R ✓R ✓R | none accepted |
| `163_INTERVAL` | auglag | ✓A ✓A ✓A ✓A ✓A | 1.564749029 – 1.564749029 |
| `163_INTERVAL` | slsqp | ✓R ✓R ✓A ✓R ✓A | 1.564749029 – 1.564749029 |
| `163_INTERVAL` | trust-constr | ✓I ✓I ✓I ✓R ✓I | none accepted |
| `163_LEFT` | auglag | ✓A ✓A ✓A ✓A ✓A | 0.858079637 – 0.858079637 |
| `163_LEFT` | slsqp | ✓R ✓R ✓A ✓R ✓R | 0.858079637 – 0.858079637 |
| `163_LEFT` | trust-constr | ✓I ✓A ✓I ✓I ✓A | 0.858079637 – 0.858079637 |
| `coverage_interval_shift_False_offset_+0.2` | auglag | ✗R ✗R ✗R ✗R ✗R | none accepted |
| `coverage_interval_shift_False_offset_+0.2` | slsqp | ✓R ✓R ✓R ✓R ✓R | none accepted |
| `coverage_interval_shift_False_offset_+0.2` | trust-constr | ✗R ✓I ✓I ✓I ✓I | none accepted |
| `coverage_interval_shift_False_offset_-0.2` | auglag | ✗R ✗R ✗R ✗R n/r | none accepted |
| `coverage_interval_shift_False_offset_-0.2` | slsqp | ✓A ✓R ✓A ✓R n/r | 1.609487057 – 1.609487057 |
| `coverage_interval_shift_False_offset_-0.2` | trust-constr | ✓I ✓I ✓I ✓I n/r | none accepted |
| `coverage_interval_shift_True_offset_+0.2` | auglag | ✗R ✗R ✗R n/r n/r | none accepted |
| `coverage_interval_shift_True_offset_+0.2` | slsqp | ✓A ✓A ✓A n/r n/r | 1.609487057 – 1.609487057 |
| `coverage_interval_shift_True_offset_+0.2` | trust-constr | ✓I ✓I ✓I n/r n/r | none accepted |
| `coverage_interval_shift_True_offset_-0.2` | auglag | ✗R ✗R ✗R n/r n/r | none accepted |
| `coverage_interval_shift_True_offset_-0.2` | slsqp | ✓A ✓A ✓A n/r n/r | 1.609487057 – 1.609487057 |
| `coverage_interval_shift_True_offset_-0.2` | trust-constr | ✗R ✓I ✓I n/r n/r | none accepted |
| `coxph_scaled_R_parity` | auglag | ✓R ✓R ✓R n/r n/r | none accepted |
| `coxph_scaled_R_parity` | slsqp | ✓R ✓R ✓A n/r n/r | 0.920980836 – 0.920980836 |
| `coxph_scaled_R_parity` | trust-constr | ✓I ✓A ✓A n/r n/r | 0.920980836 – 0.920980836 |
| `family_exponential_exact` | auglag | ✓R ✓R ✓A n/r n/r | 1.009691969 – 1.009691969 |
| `family_exponential_exact` | slsqp | ✓A ✗A ✗A n/r n/r | 1.009691966 – 1.009691968 |
| `family_exponential_exact` | trust-constr | ✓A ✓A ✓A n/r n/r | 1.009691969 – 1.009691969 |
| `family_laplace_exact` | auglag | ✗R ✗I ✗I n/r n/r | none accepted |
| `family_laplace_exact` | slsqp | ✓I ✓I ✓I n/r n/r | none accepted |
| `family_laplace_exact` | trust-constr | ✗I ✗I ✗I n/r n/r | none accepted |
| `family_logistic_exact` | auglag | ✓R ✓R ✓R n/r n/r | none accepted |
| `family_logistic_exact` | slsqp | ✓R ✓A ✓A n/r n/r | 0.838613661 – 0.838613661 |
| `family_logistic_exact` | trust-constr | ✓A ✓A ✓I n/r n/r | 0.838613661 – 0.838613661 |
| `family_max_extreme_value_exact` | auglag | ✓A ✓A ✓A n/r n/r | 0.789786600 – 0.789786601 |
| `family_max_extreme_value_exact` | slsqp | ✓A ✓R ✓A n/r n/r | 0.789786600 – 0.789786600 |
| `family_max_extreme_value_exact` | trust-constr | ✓I ✓A ✓A n/r n/r | 0.789786601 – 0.789786601 |
| `family_min_extreme_value_right` | auglag | ✓R ✓R ✓R n/r n/r | none accepted |
| `family_min_extreme_value_right` | slsqp | ✓A ✓R ✓A n/r n/r | 0.475720912 – 0.475720912 |
| `family_min_extreme_value_right` | trust-constr | ✓I ✓I ✓I n/r n/r | none accepted |
| `family_normal_interval` | auglag | ✓I ✓R ✓A ✓A ✓R | 1.500535979 – 1.500535979 |
| `family_normal_interval` | slsqp | ✓A ✓R ✓A ✓A ✓A | 1.500535979 – 1.500535979 |
| `family_normal_interval` | trust-constr | ✓R ✓I ✓R ✓R ✓R | none accepted |
| `family_normal_right` | auglag | ✓R ✓A ✓I n/r n/r | 0.396416265 – 0.396416265 |
| `family_normal_right` | slsqp | ✓R ✓R ✓R n/r n/r | none accepted |
| `family_normal_right` | trust-constr | ✓I ✓I ✓I n/r n/r | none accepted |
| `lower_upper` | auglag | ✓A ✓A ✓A ✓A ✓A | 1.720194927 – 1.720194928 |
| `lower_upper` | slsqp | ✓R ✓A ✓R ✓A ✓A | 1.720194920 – 1.720194926 |
| `lower_upper` | trust-constr | ✓A ✓A ✓A ✓A ✓A | 1.720194928 – 1.720194930 |
| `weights_global_1e+08` | auglag | ✗R ✗R ✗R n/r n/r | none accepted |
| `weights_global_1e+08` | slsqp | ✓A ✓A ✓A n/r n/r | 0.892498315 – 0.892498315 |
| `weights_global_1e+08` | trust-constr | ✓A ✓A ✓A n/r n/r | 0.892498315 – 0.892498315 |
| `weights_global_1e-08` | auglag | ✓R ✓R ✓R n/r n/r | none accepted |
| `weights_global_1e-08` | slsqp | ✓A ✓A ✓A n/r n/r | 0.892498315 – 0.892498315 |
| `weights_global_1e-08` | trust-constr | ✓R ✓R ✓R n/r n/r | none accepted |
| `weights_nonuniform` | auglag | ✓I ✓A ✓R n/r n/r | 0.973469098 – 0.973469098 |
| `weights_nonuniform` | slsqp | ✓A ✓R ✓A n/r n/r | 0.973469098 – 0.973469098 |
| `weights_nonuniform` | trust-constr | ✓A ✓A ✓A n/r n/r | 0.973469098 – 0.973469098 |
| `weights_zero_rows` | auglag | ✓R ✓A ✓A n/r n/r | 1.007121090 – 1.007121090 |
| `weights_zero_rows` | slsqp | ✓A ✓A ✓A n/r n/r | 1.007121089 – 1.007121090 |
| `weights_zero_rows` | trust-constr | ✓A ✓A ✓A n/r n/r | 1.007121090 – 1.007121090 |

## Non-accepted reasons (coverage pass)

- `162_normal_literal` auglag R0: rejected — stationarity 0.134 / complementarity 0 at every slack threshold; grad_err 0.04355969043384936, dF(lib vs ind) 1.8947806286936006e-16, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `162_normal_literal` auglag R3: rejected — stationarity 0.134 / complementarity 0 at every slack threshold; grad_err 0.04355969043384936, dF(lib vs ind) 1.8947806286936006e-16, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `162_normal_literal` slsqp R0: rejected — stationarity 6.8e+12 / complementarity 0 at every slack threshold; grad_err 4949423558789.911, dF(lib vs ind) 3.789561257387201e-16, msg: Optimization terminated successfully
- `162_normal_literal` slsqp R3: rejected — stationarity 6.8e+12 / complementarity 0 at every slack threshold; grad_err 4949423558789.911, dF(lib vs ind) 3.789561257387201e-16, msg: Optimization terminated successfully
- `162_normal_literal` trust-constr R0: rejected — stationarity 48.5 / complementarity 0 at every slack threshold; grad_err 0.009856548272011878, dF(lib vs ind) 1.8947806286936006e-16, msg: `xtol` termination condition is satisfied.
- `162_normal_literal` trust-constr R3: rejected — stationarity 48.5 / complementarity 0 at every slack threshold; grad_err 0.009856548272011878, dF(lib vs ind) 1.8947806286936006e-16, msg: `xtol` termination condition is satisfied.
- `162_normal_corrected` slsqp R0: rejected — stationarity 1.07e-06 / complementarity 1.64e-16 at every slack threshold; grad_err 8.71070576780042e-13, dF(lib vs ind) 4.7369515717340015e-17, msg: Optimization terminated successfully
- `162_normal_corrected` slsqp R3: rejected — stationarity 1.07e-06 / complementarity 1.64e-16 at every slack threshold; grad_err 8.71070576780042e-13, dF(lib vs ind) 4.7369515717340015e-17, msg: Optimization terminated successfully
- `162_logistic_literal` auglag R0: rejected — stationarity 0.0347 / complementarity 0 at every slack threshold; grad_err 28.737481692510197, dF(lib vs ind) 3.846404676248009e-14, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `162_logistic_literal` auglag R3: rejected — stationarity 0.0347 / complementarity 0 at every slack threshold; grad_err 28.737481692510197, dF(lib vs ind) 3.846404676248009e-14, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `162_logistic_literal` slsqp R0: rejected — stationarity 7.32e+254 / complementarity 0 at every slack threshold; grad_err 1.327018222323502e+247, dF(lib vs ind) 4.3876157634170576e+254, msg: Singular matrix E in LSQ subproblem
- `162_logistic_literal` slsqp R3: rejected — stationarity 7.32e+254 / complementarity 0 at every slack threshold; grad_err 1.327018222323502e+247, dF(lib vs ind) 4.3876157634170576e+254, msg: Singular matrix E in LSQ subproblem
- `162_logistic_literal` trust-constr R0: rejected — stationarity 0.0352 / complementarity 0 at every slack threshold; grad_err 73.96655258709391, dF(lib vs ind) 3.334813906500737e-14, msg: The maximum number of function evaluations is exceeded.
- `162_logistic_literal` trust-constr R3: rejected — stationarity 0.0348 / complementarity 0 at every slack threshold; grad_err 62.91392965194158, dF(lib vs ind) 3.467448550509289e-14, msg: The maximum number of function evaluations is exceeded.
- `162_logistic_corrected` slsqp R0: rejected — stationarity 2.57e-06 / complementarity 7.08e-18 at every slack threshold; grad_err 1.0613628032007938e-12, dF(lib vs ind) 1.8947806286936006e-16, msg: Optimization terminated successfully
- `162_logistic_corrected` slsqp R3: rejected — stationarity 2.57e-06 / complementarity 7.08e-18 at every slack threshold; grad_err 1.0613628032007938e-12, dF(lib vs ind) 1.8947806286936006e-16, msg: Optimization terminated successfully
- `163_LEFT` slsqp R0: rejected — stationarity 1.84e-06 / complementarity 0 at every slack threshold; grad_err 3.5518847122189786e-12, dF(lib vs ind) 0.0, msg: Optimization terminated successfully
- `163_LEFT` slsqp R3: rejected — stationarity 1.84e-06 / complementarity 0 at every slack threshold; grad_err 3.5518847122189786e-12, dF(lib vs ind) 0.0, msg: Optimization terminated successfully
- `163_LEFT` trust-constr R0: inconclusive — pass/fail depends on the activity threshold; grad_err 9.7223153473322e-13, dF(lib vs ind) 3.789561257387201e-16, msg: `gtol` termination condition is satisfied.
- `163_LEFT` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 9.7223153473322e-13, dF(lib vs ind) 3.789561257387201e-16, msg: `gtol` termination condition is satisfied.
- `163_INTERVAL` slsqp R0: rejected — stationarity 1.14e-06 / complementarity 2.23e-10 at every slack threshold; grad_err 7.681058011854702e-10, dF(lib vs ind) 1.8947806286936006e-16, msg: Optimization terminated successfully
- `163_INTERVAL` slsqp R3: rejected — stationarity 1.14e-06 / complementarity 2.23e-10 at every slack threshold; grad_err 7.681058011854702e-10, dF(lib vs ind) 1.8947806286936006e-16, msg: Optimization terminated successfully
- `163_INTERVAL` trust-constr R0: inconclusive — pass/fail depends on the activity threshold; grad_err 6.8625073072065e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `163_INTERVAL` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 6.8625073072065e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `160_offset_-0.5` slsqp R3: rejected — stationarity 1.5e-06 / complementarity 2.28e-09 at every slack threshold; grad_err 2.8996989983036837e-13, dF(lib vs ind) 5.329070518200751e-17, msg: Positive directional derivative for linesearch
- `160_offset_+0.5` slsqp R0: rejected — stationarity 4.08e-06 / complementarity 1.02e-08 at every slack threshold; grad_err 2.0733192977539323e-13, dF(lib vs ind) 5.329070518200751e-17, msg: Positive directional derivative for linesearch
- `160_offset_+0.5` slsqp R3: rejected — primal violation 3.89e-08 > 1e-8; grad_err 2.517985819849855e-13, dF(lib vs ind) 9.769962616701378e-17, msg: Positive directional derivative for linesearch
- `coverage_interval_shift_False_offset_-0.2` auglag R0: rejected — stationarity 0.26 / complementarity 3.11e-15 at every slack threshold; grad_err 4.489728033796325e-12, dF(lib vs ind) 1.8947806286936006e-16, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `coverage_interval_shift_False_offset_-0.2` auglag R3: rejected — primal violation 0.0569 > 1e-8; grad_err 0.5089662033990576, dF(lib vs ind) 1.8947806286936006e-16, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `coverage_interval_shift_False_offset_-0.2` trust-constr R0: inconclusive — pass/fail depends on the activity threshold; grad_err 5.081560823169684e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `coverage_interval_shift_False_offset_-0.2` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 5.081560823169684e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `coverage_interval_shift_False_offset_+0.2` auglag R0: rejected — primal violation 0.000695 > 1e-8; grad_err 0.5037368315980004, dF(lib vs ind) 0.0, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `coverage_interval_shift_False_offset_+0.2` auglag R3: rejected — primal violation 0.000697 > 1e-8; grad_err 0.5037373356633066, dF(lib vs ind) 1.8947806286936006e-16, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `coverage_interval_shift_False_offset_+0.2` slsqp R0: rejected — stationarity 2.87e-06 / complementarity 3.65e-12 at every slack threshold; grad_err 2.480127214710137e-12, dF(lib vs ind) 1.8947806286936006e-16, msg: Optimization terminated successfully
- `coverage_interval_shift_False_offset_+0.2` slsqp R3: rejected — stationarity 2.87e-06 / complementarity 3.65e-12 at every slack threshold; grad_err 2.480127214710137e-12, dF(lib vs ind) 1.8947806286936006e-16, msg: Optimization terminated successfully
- `coverage_interval_shift_False_offset_+0.2` trust-constr R0: rejected — stationarity 4.63 / complementarity 0 at every slack threshold; grad_err 6.9128591739797685e-12, dF(lib vs ind) 0.0, msg: The maximum number of function evaluations is exceeded.
- `coverage_interval_shift_False_offset_+0.2` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 4.5447892411260016e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `coverage_interval_shift_True_offset_-0.2` auglag R0: rejected — stationarity 0.26 / complementarity 1.23e-16 at every slack threshold; grad_err 4.4903941676111e-12, dF(lib vs ind) 1.8947806286936006e-16, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `coverage_interval_shift_True_offset_-0.2` auglag R3: rejected — primal violation 0.0146 > 1e-8; grad_err 0.26968736287822537, dF(lib vs ind) 1.8947806286936006e-16, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `coverage_interval_shift_True_offset_-0.2` trust-constr R0: rejected — stationarity 1.01 / complementarity 0 at every slack threshold; grad_err 7.093214904330125e-12, dF(lib vs ind) 3.789561257387201e-16, msg: The maximum number of function evaluations is exceeded.
- `coverage_interval_shift_True_offset_-0.2` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 3.1382108283545262e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `coverage_interval_shift_True_offset_+0.2` auglag R0: rejected — primal violation 7.62e-07 > 1e-8; grad_err 0.4358731656046535, dF(lib vs ind) 0.0, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `coverage_interval_shift_True_offset_+0.2` auglag R3: rejected — primal violation 0.041 > 1e-8; grad_err 0.6755760143574752, dF(lib vs ind) 0.0, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `coverage_interval_shift_True_offset_+0.2` trust-constr R0: inconclusive — pass/fail depends on the activity threshold; grad_err 3.3630667695128125e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `coverage_interval_shift_True_offset_+0.2` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 3.3630667695128125e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `family_logistic_exact` auglag R0: rejected — primal violation 3.92e-08 > 1e-8; grad_err 2.4545694058349415e-13, dF(lib vs ind) 1.4210854715202004e-16, msg: Converged: feasible and parameter change below tolerance (KKT residual 1.15e-06; projected stationarity 1.15e-
- `family_logistic_exact` auglag R3: rejected — primal violation 3.92e-08 > 1e-8; grad_err 2.4545694058349415e-13, dF(lib vs ind) 1.4210854715202004e-16, msg: Converged: feasible and parameter change below tolerance (KKT residual 1.15e-06; projected stationarity 1.15e-
- `family_logistic_exact` slsqp R0: rejected — stationarity 1.3e-06 / complementarity 8.88e-18 at every slack threshold; grad_err 1.6294950379039467e-12, dF(lib vs ind) 1.4210854715202004e-16, msg: Optimization terminated successfully
- `family_logistic_exact` slsqp R3: rejected — stationarity 1.3e-06 / complementarity 8.88e-18 at every slack threshold; grad_err 1.6294950379039467e-12, dF(lib vs ind) 1.4210854715202004e-16, msg: Optimization terminated successfully
- `family_max_extreme_value_exact` trust-constr R0: inconclusive — pass/fail depends on the activity threshold; grad_err 1.8836578796515703e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `family_max_extreme_value_exact` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 1.8836578796515703e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `family_laplace_exact` auglag R0: rejected — primal violation 0.018 > 1e-8; grad_err 0.011729040366293363, dF(lib vs ind) 0.0, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `family_laplace_exact` auglag R3: rejected — primal violation 0.0731 > 1e-8; grad_err 0.00882488207670095, dF(lib vs ind) 4.263256414560601e-16, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `family_laplace_exact` slsqp R0: inconclusive — stationarity 0.00733 / complementarity 1.93e-17 at every slack threshold; nonsmooth objective (Laplace kink): smooth KKT/oracle gates do not apply; subgradient analysis not performed; grad_err 0.01109343794452212, dF(lib vs ind) 2.842170943040401e-16, msg: Optimization terminated successfully
- `family_laplace_exact` slsqp R3: inconclusive — stationarity 0.00733 / complementarity 1.93e-17 at every slack threshold; nonsmooth objective (Laplace kink): smooth KKT/oracle gates do not apply; subgradient analysis not performed; grad_err 0.01109343794452212, dF(lib vs ind) 2.842170943040401e-16, msg: Optimization terminated successfully
- `family_laplace_exact` trust-constr R0: inconclusive — stationarity 0.0182 / complementarity 0 at every slack threshold; nonsmooth objective (Laplace kink): smooth KKT/oracle gates do not apply; subgradient analysis not performed; grad_err 0.003755512818291651, dF(lib vs ind) 0.0, msg: The maximum number of function evaluations is exceeded.
- `family_laplace_exact` trust-constr R3: inconclusive — stationarity 0.0151 / complementarity 0 at every slack threshold; nonsmooth objective (Laplace kink): smooth KKT/oracle gates do not apply; subgradient analysis not performed; grad_err 0.011629156570984504, dF(lib vs ind) 1.4210854715202004e-16, msg: The maximum number of function evaluations is exceeded.
- `family_exponential_exact` auglag R0: rejected — primal violation 1.54e-08 > 1e-8; grad_err 1.8334223028659835e-12, dF(lib vs ind) 1.4210854715202004e-16, msg: Converged: feasible and parameter change below tolerance (KKT residual 1.96e-05; projected stationarity 1.60e-
- `family_exponential_exact` auglag R3: rejected — primal violation 1.54e-08 > 1e-8; grad_err 1.8334223028659835e-12, dF(lib vs ind) 1.4210854715202004e-16, msg: Converged: feasible and parameter change below tolerance (KKT residual 1.96e-05; projected stationarity 1.60e-
- `family_normal_right` auglag R0: rejected — primal violation 1.07e-08 > 1e-8; grad_err 3.6944114434343196e-13, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 5.45e-07; projected stationarity 2.77e-
- `family_normal_right` auglag R3: rejected — primal violation 1.07e-08 > 1e-8; grad_err 3.6944114434343196e-13, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 5.45e-07; projected stationarity 2.77e-
- `family_normal_right` slsqp R0: rejected — stationarity 2.15e-06 / complementarity 3.62e-17 at every slack threshold; grad_err 5.693334693003782e-13, dF(lib vs ind) 0.0, msg: Optimization terminated successfully
- `family_normal_right` slsqp R3: rejected — stationarity 2.15e-06 / complementarity 3.62e-17 at every slack threshold; grad_err 5.693334693003782e-13, dF(lib vs ind) 0.0, msg: Optimization terminated successfully
- `family_normal_right` trust-constr R0: inconclusive — pass/fail depends on the activity threshold; grad_err 1.0295941876847792e-12, dF(lib vs ind) 7.105427357601002e-17, msg: `gtol` termination condition is satisfied.
- `family_normal_right` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 1.0295941876847792e-12, dF(lib vs ind) 7.105427357601002e-17, msg: `gtol` termination condition is satisfied.
- `family_min_extreme_value_right` auglag R0: rejected — primal violation 3.74e-08 > 1e-8; grad_err 8.037030300537626e-13, dF(lib vs ind) 1.4210854715202004e-16, msg: KKT conditions satisfied.
- `family_min_extreme_value_right` auglag R3: rejected — primal violation 3.74e-08 > 1e-8; grad_err 8.037030300537626e-13, dF(lib vs ind) 1.4210854715202004e-16, msg: KKT conditions satisfied.
- `family_min_extreme_value_right` trust-constr R0: inconclusive — pass/fail depends on the activity threshold; grad_err 2.1564317923920368e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `family_min_extreme_value_right` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 2.1564317923920368e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `family_normal_interval` auglag R0: inconclusive — pass/fail depends on the activity threshold; grad_err 7.1921165319585174e-12, dF(lib vs ind) 2.842170943040401e-16, msg: Converged: feasible and parameter change below tolerance (KKT residual 7.52e-07; projected stationarity 7.52e-
- `family_normal_interval` auglag R3: inconclusive — pass/fail depends on the activity threshold; grad_err 7.1921165319585174e-12, dF(lib vs ind) 2.842170943040401e-16, msg: Converged: feasible and parameter change below tolerance (KKT residual 7.52e-07; projected stationarity 7.52e-
- `family_normal_interval` trust-constr R0: rejected — stationarity 1.73e-06 / complementarity 3.68e-11 at every slack threshold; grad_err 6.061491678958457e-12, dF(lib vs ind) 2.842170943040401e-16, msg: `gtol` termination condition is satisfied.
- `family_normal_interval` trust-constr R3: rejected — stationarity 1.73e-06 / complementarity 3.68e-11 at every slack threshold; grad_err 6.061491678958457e-12, dF(lib vs ind) 2.842170943040401e-16, msg: `gtol` termination condition is satisfied.
- `weights_global_1e-08` auglag R0: rejected — stationarity 0.0997 / complementarity 0 at every slack threshold; grad_err 1.4412221416293391e-12, dF(lib vs ind) 1.0587911840678754e-16, msg: Converged: feasible and parameter change below tolerance (KKT residual 1.99e-07; projected stationarity 1.99e-
- `weights_global_1e-08` auglag R3: rejected — stationarity 0.0997 / complementarity 0 at every slack threshold; grad_err 1.4412221416293391e-12, dF(lib vs ind) 1.0587911840678754e-16, msg: Converged: feasible and parameter change below tolerance (KKT residual 1.99e-07; projected stationarity 1.99e-
- `weights_global_1e-08` trust-constr R0: rejected — stationarity 0.0294 / complementarity 0 at every slack threshold; grad_err 4.2373504878512325e-13, dF(lib vs ind) 1.0587911840678754e-16, msg: `gtol` termination condition is satisfied.
- `weights_global_1e-08` trust-constr R3: rejected — stationarity 0.0294 / complementarity 0 at every slack threshold; grad_err 4.2373504878512325e-13, dF(lib vs ind) 1.0587911840678754e-16, msg: `gtol` termination condition is satisfied.
- `weights_global_1e+08` auglag R0: rejected — primal violation 0.0313 > 1e-8; grad_err 1.3538695048514416e-12, dF(lib vs ind) 1.9073486328125e-16, msg: Maximum outer iterations reached without convergence.
- `weights_global_1e+08` auglag R3: rejected — primal violation 0.0313 > 1e-8; grad_err 1.3538695048514416e-12, dF(lib vs ind) 1.9073486328125e-16, msg: Maximum outer iterations reached without convergence.
- `weights_nonuniform` auglag R0: inconclusive — pass/fail depends on the activity threshold; grad_err 9.508345534046488e-13, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 3.93e-06; projected stationarity 8.80e-
- `weights_nonuniform` auglag R3: inconclusive — pass/fail depends on the activity threshold; grad_err 9.508345534046488e-13, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 3.93e-06; projected stationarity 8.80e-
- `weights_zero_rows` auglag R0: rejected — primal violation 2.5e-08 > 1e-8; grad_err 2.739410553978809e-12, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 3.38e-06; projected stationarity 3.38e-
- `weights_zero_rows` auglag R3: rejected — primal violation 2.5e-08 > 1e-8; grad_err 2.739410553978809e-12, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 3.38e-06; projected stationarity 3.38e-
- `lower_upper` slsqp R0: rejected — stationarity 1.87e-06 / complementarity 2.62e-09 at every slack threshold; grad_err 1.0634156333289013e-08, dF(lib vs ind) 0.0, msg: Optimization terminated successfully
- `lower_upper` slsqp R3: rejected — stationarity 1.87e-06 / complementarity 2.62e-09 at every slack threshold; grad_err 1.0634156333289013e-08, dF(lib vs ind) 0.0, msg: Optimization terminated successfully
- `160_offset_-0.5_weights_1e-08` auglag R0: rejected — stationarity 1.6e-05 / complementarity 9.9e-10 at every slack threshold; grad_err 5.726530361016557e-13, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 1.59e-07; projected stationarity 3.21e-
- `160_offset_-0.5_weights_1e-08` auglag R3: rejected — stationarity 1.6e-05 / complementarity 9.9e-10 at every slack threshold; grad_err 5.726530361016557e-13, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 1.59e-07; projected stationarity 3.21e-
- `160_offset_-0.5_weights_1e-08` trust-constr R0: rejected — stationarity 1.08 / complementarity 0 at every slack threshold; grad_err 4.1300296516055823e-13, dF(lib vs ind) 1.3234889800848443e-17, msg: `gtol` termination condition is satisfied.
- `160_offset_-0.5_weights_1e-08` trust-constr R3: rejected — stationarity 1.08 / complementarity 0 at every slack threshold; grad_err 4.1300296516055823e-13, dF(lib vs ind) 1.3234889800848443e-17, msg: `gtol` termination condition is satisfied.
- `160_offset_-0.5_weights_1e+08` auglag R0: rejected — independent NLL not finite at returned θ; grad_err None, dF(lib vs ind) None, msg: Maximum outer iterations reached without convergence.
- `160_offset_-0.5_weights_1e+08` auglag R3: rejected — independent NLL not finite at returned θ; grad_err None, dF(lib vs ind) None, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `interaction_exp_offset_cubic` auglag R0: rejected — stationarity 1.78e-06 / complementarity 1.22e-10 at every slack threshold; grad_err 4.543004861190525e-12, dF(lib vs ind) 0.0, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `interaction_exp_offset_cubic` auglag R3: rejected — stationarity 1.15e-06 / complementarity 9.13e-10 at every slack threshold; grad_err 3.164962736419745e-12, dF(lib vs ind) 0.0, msg: Inner solver stalled: parameters stopped moving at a feasible point whose gradient the active constraints do n
- `interaction_exp_offset_cubic` trust-constr R0: rejected — stationarity 0.000216 / complementarity 1.53e-10 at every slack threshold; grad_err 2.889376515671972e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `interaction_exp_offset_cubic` trust-constr R3: rejected — stationarity 0.000216 / complementarity 1.53e-10 at every slack threshold; grad_err 2.889376515671972e-12, dF(lib vs ind) 0.0, msg: `gtol` termination condition is satisfied.
- `interaction_normal_bernstein` trust-constr R0: inconclusive — pass/fail depends on the activity threshold; grad_err 6.73465146497354e-12, dF(lib vs ind) 0.0, msg: `xtol` termination condition is satisfied.
- `interaction_normal_bernstein` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 6.73465146497354e-12, dF(lib vs ind) 0.0, msg: `xtol` termination condition is satisfied.
- `coxph_scaled_R_parity` auglag R0: rejected — stationarity 0.0242 / complementarity 0 at every slack threshold; grad_err 1.8587006933579175e-12, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 2.68e-02; projected stationarity 1.13e-
- `coxph_scaled_R_parity` auglag R3: rejected — stationarity 0.0242 / complementarity 0 at every slack threshold; grad_err 1.8587006933579175e-12, dF(lib vs ind) 0.0, msg: Converged: feasible and parameter change below tolerance (KKT residual 2.68e-02; projected stationarity 1.13e-
- `coxph_scaled_R_parity` slsqp R0: rejected — stationarity 4.31e-06 / complementarity 5.04e-16 at every slack threshold; grad_err 2.266458872437208e-12, dF(lib vs ind) 0.0, msg: Optimization terminated successfully
- `coxph_scaled_R_parity` slsqp R3: rejected — stationarity 4.31e-06 / complementarity 5.04e-16 at every slack threshold; grad_err 2.266458872437208e-12, dF(lib vs ind) 0.0, msg: Optimization terminated successfully
- `coxph_scaled_R_parity` trust-constr R0: inconclusive — pass/fail depends on the activity threshold; grad_err 1.1607312333516973e-12, dF(lib vs ind) 1.4210854715202004e-16, msg: `gtol` termination condition is satisfied.
- `coxph_scaled_R_parity` trust-constr R3: inconclusive — pass/fail depends on the activity threshold; grad_err 1.1607312333516973e-12, dF(lib vs ind) 1.4210854715202004e-16, msg: `gtol` termination condition is satisfied.
