# Direct matched-quality comparisons

Ratios are numerator / denominator; below 1 means the numerator used less time. Both points must pass acceptance, the best-known mean-NLL gate and direct pairwise CDF/survival/log-density gates. Matching the best point's entire distribution is a separate diagnostic in timings.md. Intervals are descriptive paired-bootstrap 95% intervals for fit plus independent validation, only for ten admitted repetitions.

| Case | Population | Numerator / denominator | Admitted / 10 | Median fit ratio | Median fit + checks ratio [95%] | Exclusions |
|---|---|---|---:|---:|---|---|
| 160_offset_-0.5 | prepared | auglag / slsqp | 10/10 | 1.63 | 1.07 [1.06, 1.09] | none |
| 160_offset_-0.5 | prepared | auglag / trust-constr | 0/10 | — | — | {'zero/infinite or undefined probability behavior': 10} |
| 160_offset_-0.5 | optimizer_zero | auglag / slsqp | 10/10 | 1.6 | 1.07 [1.06, 1.09] | none |
| 160_offset_-0.5 | optimizer_zero | auglag / trust-constr | 0/10 | — | — | {'zero/infinite or undefined probability behavior': 10} |
| 160_offset_-0.5 | optimizer | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.5e-06 / complementarity 2.28e-09 at every slack threshold': 10} |
| 160_offset_-0.5 | optimizer | auglag / trust-constr | 0/10 | — | — | {'zero/infinite or undefined probability behavior': 10} |
| 160_offset_-0.5 | public | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.5e-06 / complementarity 2.28e-09 at every slack threshold': 10} |
| 160_offset_-0.5 | public | auglag / trust-constr | 0/10 | — | — | {'zero/infinite or undefined probability behavior': 10} |
| 162_normal_corrected | prepared | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.07e-06 / complementarity 1.64e-16 at every slack threshold': 10} |
| 162_normal_corrected | prepared | auglag / trust-constr | 10/10 | 1.63 | 1.11 [1.1, 1.11] | none |
| 162_normal_corrected | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.07e-06 / complementarity 1.64e-16 at every slack threshold': 10} |
| 162_normal_corrected | optimizer_zero | auglag / trust-constr | 10/10 | 1.61 | 1.1 [1.09, 1.12] | none |
| 162_normal_corrected | optimizer | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.07e-06 / complementarity 1.64e-16 at every slack threshold': 10} |
| 162_normal_corrected | optimizer | auglag / trust-constr | 10/10 | 1.63 | 1.11 [1.1, 1.12] | none |
| 162_normal_corrected | public | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.07e-06 / complementarity 1.64e-16 at every slack threshold': 10} |
| 162_normal_corrected | public | auglag / trust-constr | 10/10 | 1.61 | 1.1 [1.1, 1.11] | none |
| 165_scaled | prepared | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: active nonlinear support curvature not certified': 10} |
| 165_scaled | prepared | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: active nonlinear support curvature not certified': 10} |
| 165_scaled | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: active nonlinear support curvature not certified': 10} |
| 165_scaled | optimizer_zero | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: active nonlinear support curvature not certified': 10} |
| 165_scaled | optimizer | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: active nonlinear support curvature not certified': 10} |
| 165_scaled | optimizer | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: active nonlinear support curvature not certified': 10} |
| 165_scaled | public | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: active nonlinear support curvature not certified': 10} |
| 165_scaled | public | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: active nonlinear support curvature not certified': 10} |
| 165_scaled | prepared | R r_prepared / auglag | 0/10 | — | — | {'numerator rejected: stationarity 3.19e-06 / complementarity 6.8e-12 at every slack threshold': 10} |
| 165_scaled | prepared | R r_prepared / slsqp | 0/10 | — | — | {'numerator rejected: stationarity 3.19e-06 / complementarity 6.8e-12 at every slack threshold': 10} |
| 165_scaled | prepared | R r_prepared / trust-constr | 0/10 | — | — | {'numerator rejected: stationarity 3.19e-06 / complementarity 6.8e-12 at every slack threshold': 10} |
| 165_scaled | public | R r_public / auglag | 0/10 | — | — | {'numerator inconclusive: native R solves a different feasible set': 10} |
| 165_scaled | public | R r_public / slsqp | 0/10 | — | — | {'numerator inconclusive: native R solves a different feasible set': 10} |
| 165_scaled | public | R r_public / trust-constr | 0/10 | — | — | {'numerator inconclusive: native R solves a different feasible set': 10} |
| family_normal_exact | prepared | auglag / slsqp | 0/10 | — | — | {'finite log-density gate': 10} |
| family_normal_exact | prepared | auglag / trust-constr | 10/10 | 0.766 | 0.958 [0.956, 0.961] | none |
| family_normal_exact | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'finite log-density gate': 10} |
| family_normal_exact | optimizer_zero | auglag / trust-constr | 10/10 | 0.769 | 0.959 [0.958, 0.96] | none |
| family_normal_exact | optimizer | auglag / slsqp | 0/10 | — | — | {'finite log-density gate': 10} |
| family_normal_exact | optimizer | auglag / trust-constr | 10/10 | 0.771 | 0.962 [0.96, 0.966] | none |
| family_normal_exact | public | auglag / slsqp | 0/10 | — | — | {'finite log-density gate': 10} |
| family_normal_exact | public | auglag / trust-constr | 10/10 | 0.768 | 0.96 [0.959, 0.963] | none |
| family_normal_exact | prepared | R r_prepared / auglag | 10/10 | 2.92 | 1.25 [1.23, 1.27] | none |
| family_normal_exact | prepared | R r_prepared / slsqp | 0/10 | — | — | {'finite log-density gate': 10} |
| family_normal_exact | prepared | R r_prepared / trust-constr | 10/10 | 2.22 | 1.2 [1.19, 1.21] | none |
| family_normal_exact | public | R r_public / auglag | 0/10 | — | — | {'numerator rejected: primal violation 2.62e-08 > 1e-8': 10} |
| family_normal_exact | public | R r_public / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 2.62e-08 > 1e-8': 10} |
| family_normal_exact | public | R r_public / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 2.62e-08 > 1e-8': 10} |
| family_normal_interval | prepared | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_interval | prepared | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_interval | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_interval | optimizer_zero | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_interval | optimizer | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_interval | optimizer | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_interval | public | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_interval | public | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_right | prepared | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 1.07e-08 > 1e-8': 10} |
| family_normal_right | prepared | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 1.07e-08 > 1e-8': 10} |
| family_normal_right | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 1.07e-08 > 1e-8': 10} |
| family_normal_right | optimizer_zero | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 1.07e-08 > 1e-8': 10} |
| family_normal_right | optimizer | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 1.07e-08 > 1e-8': 10} |
| family_normal_right | optimizer | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 1.07e-08 > 1e-8': 10} |
| family_normal_right | public | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 1.07e-08 > 1e-8': 10} |
| family_normal_right | public | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 1.07e-08 > 1e-8': 10} |
| family_normal_right | prepared | R r_prepared / auglag | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_right | prepared | R r_prepared / slsqp | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_right | prepared | R r_prepared / trust-constr | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| family_normal_right | public | R r_public / auglag | 0/10 | — | — | {'numerator rejected: primal violation 1.46e-08 > 1e-8': 10} |
| family_normal_right | public | R r_public / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 1.46e-08 > 1e-8': 10} |
| family_normal_right | public | R r_public / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 1.46e-08 > 1e-8': 10} |
| features_27_s1 | prepared | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 0.0108 > 1e-8': 10} |
| features_27_s1 | prepared | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 0.0108 > 1e-8': 10} |
| features_27_s1 | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 0.0108 > 1e-8': 10} |
| features_27_s1 | optimizer_zero | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 0.0108 > 1e-8': 10} |
| features_27_s1 | optimizer | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 2.25e-05 > 1e-8': 10} |
| features_27_s1 | optimizer | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 2.25e-05 > 1e-8': 10} |
| features_27_s1 | public | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 2.25e-05 > 1e-8': 10} |
| features_27_s1 | public | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 2.25e-05 > 1e-8': 10} |
| interactions_00_s0 | prepared | auglag / slsqp | 0/10 | — | — | {'finite log-density gate': 10} |
| interactions_00_s0 | prepared | auglag / trust-constr | 10/10 | 0.0307 | 0.557 [0.554, 0.56] | none |
| interactions_00_s0 | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'finite log-density gate': 10} |
| interactions_00_s0 | optimizer_zero | auglag / trust-constr | 10/10 | 0.0607 | 0.571 [0.562, 0.581] | none |
| interactions_00_s0 | optimizer | auglag / slsqp | 0/10 | — | — | {'finite log-density gate': 10} |
| interactions_00_s0 | optimizer | auglag / trust-constr | 10/10 | 0.0609 | 0.569 [0.56, 0.579] | none |
| interactions_00_s0 | public | auglag / slsqp | 0/10 | — | — | {'finite log-density gate': 10} |
| interactions_00_s0 | public | auglag / trust-constr | 10/10 | 0.0787 | 0.574 [0.567, 0.579] | none |
| interactions_08_s0 | prepared | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 2.04e-08 > 1e-8': 10} |
| interactions_08_s0 | prepared | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 2.04e-08 > 1e-8': 10} |
| interactions_08_s0 | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 2.04e-08 > 1e-8': 10} |
| interactions_08_s0 | optimizer_zero | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 2.04e-08 > 1e-8': 10} |
| interactions_08_s0 | optimizer | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 2.04e-08 > 1e-8': 10} |
| interactions_08_s0 | optimizer | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 2.04e-08 > 1e-8': 10} |
| interactions_08_s0 | public | auglag / slsqp | 0/10 | — | — | {'numerator rejected: primal violation 2.04e-08 > 1e-8': 10} |
| interactions_08_s0 | public | auglag / trust-constr | 0/10 | — | — | {'numerator rejected: primal violation 2.04e-08 > 1e-8': 10} |
| sizes_00_s0 | prepared | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.81e-06 / complementarity 0 at every slack threshold': 10} |
| sizes_00_s0 | prepared | auglag / trust-constr | 10/10 | 0.273 | 0.829 [0.821, 0.833] | none |
| sizes_00_s0 | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.81e-06 / complementarity 0 at every slack threshold': 10} |
| sizes_00_s0 | optimizer_zero | auglag / trust-constr | 10/10 | 0.335 | 0.833 [0.821, 0.85] | none |
| sizes_00_s0 | optimizer | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.81e-06 / complementarity 0 at every slack threshold': 10} |
| sizes_00_s0 | optimizer | auglag / trust-constr | 10/10 | 0.34 | 0.836 [0.819, 0.845] | none |
| sizes_00_s0 | public | auglag / slsqp | 0/10 | — | — | {'denominator rejected: stationarity 1.81e-06 / complementarity 0 at every slack threshold': 10} |
| sizes_00_s0 | public | auglag / trust-constr | 10/10 | 0.361 | 0.842 [0.829, 0.851] | none |
| sizes_05_s0 | prepared | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| sizes_05_s0 | prepared | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| sizes_05_s0 | optimizer_zero | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| sizes_05_s0 | optimizer_zero | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| sizes_05_s0 | optimizer | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| sizes_05_s0 | optimizer | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| sizes_05_s0 | public | auglag / slsqp | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
| sizes_05_s0 | public | auglag / trust-constr | 0/10 | — | — | {'numerator inconclusive: pass/fail depends on the activity threshold': 10} |
