# Gated reproduction matrix (#189)

Cell = solver status (✓ converged / ✗ not) + independent verdict at the case's common package-default anchor (A accepted / R rejected / I inconclusive) + mean-NLL gap to the case's best accepted point (`≈best` within 1e-9) + `ρ` = largest SciPy merit penalty over the trust-constr calls. `timeout` = 90 s audit cap; `n/r` = dense trust-constr above n = 2,000 (the resource contract's case).

| case | tc_sparse_R0 | tc_sparse_R3 | tc_dense_R0 | tc_sparse_bfgs_R0 | tc_sparse_spread_R0 | auglag_R0 | slsqp_R0 | peak RSS MiB |
|---|---|---|---|---|---|---|---|---|
| `linear_zero_n1000_s0` | ✓A ≈best ρ8e+12 | ✓A ≈best ρ8e+12 | ✓A ≈best ρ8e+12 | ✓R +4.0e-01 ρ2e+15 | ✓A ≈best ρ6e+01 | ✓I ≈best | ✗R -9.2e-08 | 182 |
| `linear_zero_n1000_s1` | ✓A ≈best ρ2e+13 | ✓A ≈best ρ2e+13 | ✓A ≈best ρ2e+13 | ✓R +3.2e-01 ρ7e+14 | ✓A ≈best ρ5e+01 | ✓I ≈best | ✗R ≈best | 189 |
| `linear_zero_n1000_s2` | ✓A ≈best ρ3e+12 | ✓A ≈best ρ3e+12 | ✓A ≈best ρ3e+12 | ✓R +5.5e-05 ρ1e+14 | ✓A ≈best ρ5e+01 | ✓I ≈best | ✗R -1.6e-07 | 181 |
| `scaled_neg_n1000_s0` | ✗R +6.8e-01 ρ3e+12 | ✗R +6.8e-01 ρ8e+17 | ✗R +6.8e-01 ρ3e+12 | ✓R +3.1e+00 ρ4e+14 | ✓A ≈best ρ9e+01 | ✓A ≈best | ✗R -3.1e-08 | 227 |
| `scaled_neg_n1000_s1` | ✗R +1.1e+00 ρ6e+12 | ✗R +1.1e+00 ρ6e+12 | ✗R +1.1e+00 ρ6e+12 | ✓R +2.1e+00 ρ3e+14 | ✓A ≈best ρ5e+01 | ✓A ≈best | ✗R -3.5e-08 | 223 |
| `scaled_neg_n1000_s2` | ✗R +1.6e+00 ρ4e+12 | ✗R +1.1e+00 ρ6e+12 | ✗R +1.6e+00 ρ4e+12 | ✓R +2.1e+00 ρ3e+14 | ✓A +1.2e-09 ρ5e+01 | ✓A ≈best | ✗R -2.1e-08 | 227 |
| `scaled_pos_n1000_s0` | ✓A ≈best ρ1e+02 | ✓A ≈best ρ1e+02 | ✓I ≈best ρ1e+02 | ✓I ≈best ρ1e+02 | ✓A +1.1e-09 ρ1e+02 | ✓A ≈best | ✗R -3.0e-08 | 185 |
| `scaled_pos_n1000_s1` | ✓A +2.1e-09 ρ1e+02 | ✓A +2.1e-09 ρ1e+02 | ✓A ≈best ρ1e+02 | ✓A ≈best ρ2e+02 | ✓I +6.8e-09 ρ5e+01 | ✓R +1.8e-09 | ✗R ≈best | 186 |
| `scaled_pos_n1000_s2` | ✓A +3.1e-09 ρ1e+02 | ✓A +3.1e-09 ρ1e+02 | ✓A ≈best ρ2e+05 | ✓A ≈best ρ1e+02 | ✓A +2.9e-09 ρ5e+01 | ✓A ≈best | ✓A ≈best | 189 |
| `scaled_varying_n1000_s0` | ✓I ≈best ρ3e+07 | ✓I ≈best ρ3e+07 | ✗R +4.8e-01 ρ2e+08 | ✓R +2.3e+00 ρ1e+14 | ✓I ≈best ρ6e+01 | ✓A ≈best | ✗R -9.1e-08 | 196 |
| `scaled_varying_n1000_s1` | ✓I +3.5e-09 ρ1e+02 | ✓I +3.5e-09 ρ1e+02 | ✓I +3.5e-09 ρ1e+02 | ✓A +3.4e-09 ρ1e+02 | ✓A +3.5e-09 ρ6e+01 | ✓A ≈best | ✗R -2.0e-07 | 182 |
| `scaled_varying_n1000_s2` | ✓A ≈best ρ1e+02 | ✓A ≈best ρ1e+02 | ✓A ≈best ρ1e+02 | ✓A ≈best ρ2e+02 | ✓A ≈best ρ6e+01 | ✓A ≈best | ✓R -2.3e-08 | 184 |
| `scaled_zero_n10000_s0` | ✗R +1.0e+00 ρ1e+12 | ✗R +1.0e+00 ρ2e+19 | n/r | ✗R +2.1e+00 ρ1e+14 | ✓A ≈best ρ3e+03 | ✓A ≈best | ✗R -2.3e-05 | 495 |
| `scaled_zero_n10000_s1` | ✗R +1.0e+00 ρ3e+12 | ✗R +1.0e+00 ρ2e+19 | n/r | ✗R +2.0e+00 ρ1e+14 | ✓A +1.9e-09 ρ2e+03 | ✓A ≈best | ✗R -2.1e-06 | 504 |
| `scaled_zero_n10000_s2` | ✗R +1.1e+00 ρ7e+12 | ✗R +1.0e+00 ρ2e+13 | n/r | ✗R +2.4e+00 ρ2e+14 | ✓A ≈best ρ9e+03 | ✓A +1.7e-09 | ✗R -8.1e-06 | 502 |
| `scaled_zero_n1000_s0` | ✗R +1.1e+00 ρ3e+12 | ✗R +1.1e+00 ρ8e+17 | ✗R +1.1e+00 ρ3e+12 | ✓R +3.0e+00 ρ4e+14 | ✓A ≈best ρ6e+02 | ✓A ≈best | ✗A ≈best | 214 |
| `scaled_zero_n1000_s1` | ✗R +1.3e+00 ρ7e+12 | ✗R +1.3e+00 ρ7e+12 | ✗R +1.3e+00 ρ7e+12 | ✓R +2.3e+00 ρ3e+14 | ✓A +1.6e-09 ρ2e+17 | ✓A +1.0e-09 | ✗A ≈best | 224 |
| `scaled_zero_n1000_s2` | ✗R +1.7e+00 ρ3e+12 | ✗R +1.2e+00 ρ1e+13 | ✗R +1.7e+00 ρ3e+12 | ✓R +3.4e+00 ρ5e+15 | ✓A ≈best ρ9e+01 | ✓A ≈best | ✓A ≈best | 223 |
| `scaled_zero_n2000_s0` | ✗R +6.6e-01 ρ2e+12 | ✗R +6.6e-01 ρ6e+12 | timeout | ✓R +2.7e+00 ρ1e+15 | ✓A ≈best ρ2e+05 | ✓A ≈best | ✗R -5.4e-08 | 462 |
| `scaled_zero_n2000_s1` | ✗R +1.2e+00 ρ3e+12 | ✗R +1.1e+00 ρ1e+19 | timeout | ✗R +2.4e+00 ρ4e+13 | ✓A ≈best ρ3e+04 | ✓A ≈best | ✗R +1.8e-08 | 461 |
| `scaled_zero_n2000_s2` | ✗R +1.1e+00 ρ4e+12 | ✗R +1.1e+00 ρ5e+12 | timeout | ✓R +2.6e+00 ρ5e+14 | ✓I +2.3e-09 ρ7e+03 | ✓A ≈best | ✗R -3.6e-09 | 462 |

## Outcome counts per fit

- `tc_sparse_R0`: conv/accepted 7, conv/inconclusive 2, noconv/rejected 12
- `tc_sparse_R3`: conv/accepted 7, conv/inconclusive 2, noconv/rejected 12
- `tc_dense_R0`: conv/accepted 6, conv/inconclusive 2, noconv/rejected 7, not run: dense suppo 3, timeout 3
- `tc_sparse_bfgs_R0`: conv/accepted 4, conv/inconclusive 1, conv/rejected 12, noconv/rejected 4
- `tc_sparse_spread_R0`: conv/accepted 18, conv/inconclusive 3
- `auglag_R0`: conv/accepted 17, conv/inconclusive 3, conv/rejected 1
- `slsqp_R0`: conv/accepted 2, conv/rejected 1, noconv/accepted 2, noconv/rejected 16

## One-factor mechanism probes (n = 1,000)

Base: scaled rows, zero offset, sparse CSR route, exact Hessian, analytic constraint Hessian, `initial_barrier_parameter = tol`, package start. Each row changes the listed factor(s). `gap@jump` = smallest θ_b difference at the first SQP step whose penalty exceeds 1e6 (negative: first monotonicity row violated).

| variant | seed | status / verdict | F_ind | SQP its | rejected | max ρ | gap@jump |
|---|---|---|---|---|---|---|---|
| base | 0 | ✗R (status 0) | 2.104049328 | 998 | 958 | 3.1e+12 | -1.8e-05 |
| rows=linear | 0 | ✓A (status 1) | 1.083834909 | 116 | 39 | 7.9e+12 | -1.8e-05 |
| jac=dense | 0 | ✗R (status 0) | 2.107118086 | 998 | 958 | 3.1e+12 | -1.8e-05 |
| hess=bfgs | 0 | ✓R (status 2) | 4.078342221 | 696 | 658 | 3.7e+14 | -1.8e-05 |
| con_hess=zero | 0 | ✗R (status 0) | 2.132258224 | 998 | 958 | 4.6e+12 | -1.8e-05 |
| barrier=default | 0 | ✗R (status 0) | 2.078264489 | 998 | 955 | 2.2e+12 | -1.8e-05 |
| lift=0.0001 | 0 | ✗R (status 0) | 2.099373462 | 998 | 958 | 2.6e+12 | -1.8e-05 |
| lift=0.01 | 0 | ✗R (status 0) | 2.295896280 | 998 | 954 | 4.6e+12 | -1.8e-05 |
| lift=0.3 | 0 | ✗R (status 0) | 1.766760944 | 998 | 960 | 1.4e+08 | -1.8e-05 |
| lift=1.0 | 0 | ✓A (status 1) | 1.043407681 | 38 | 0 | 1.3e+02 | — |
| lift=3.0 | 0 | ✗R (status 0) | 6.693891237 | 998 | 958 | 2.9e+18 | -1.6e-05 |
| rows=linear, lift=1.0 | 0 | ✓A (status 1) | 1.083834909 | 27 | 0 | 1.3e+02 | — |
| spread=3.0 | 0 | ✓I (status 2) | 1.043407680 | 55 | 25 | 1.4e+02 | — |
| spread=6.0 | 0 | ✓A (status 2) | 1.043407679 | 53 | 18 | 6.1e+02 | — |
| spread=12.0 | 0 | ✓A (status 1) | 1.043407679 | 44 | 1 | 6e+02 | — |
| lift=3.0, spread=6.0 | 0 | ✓A (status 2) | 1.043407679 | 81 | 32 | 7.5e+03 | — |
| hess=bfgs, spread=6.0 | 0 | ✓A (status 1) | 1.043407680 | 82 | 0 | 1e+03 | — |
| offset=pos | 0 | ✓A (status 1) | 1.083834909 | 49 | 1 | 1.3e+02 | — |
| offset=neg | 0 | ✗R (status 0) | 1.761130902 | 998 | 963 | 2.9e+12 | -1.7e-05 |
| offset=varying | 0 | ✓I (status 1) | 2.107825116 | 978 | 926 | 2.9e+07 | -1.8e-05 |
| rows=linear, offset=pos | 0 | ✓I (status 1) | 1.083834910 | 27 | 0 | 1.3e+02 | — |
| rows=linear, offset=neg | 0 | ✓A (status 1) | 1.083834909 | 116 | 39 | 7.9e+12 | -1.8e-05 |
| rows=linear, offset=varying | 0 | ✓I (status 1) | 2.114886098 | 102 | 37 | 2.6e+07 | -1.8e-05 |
| offset=neg, spread=6.0 | 0 | ✓A (status 1) | 1.083834909 | 44 | 19 | 87 | — |
| offset=varying, spread=6.0 | 0 | ✓I (status 1) | 2.107825116 | 23 | 0 | 59 | — |
| base | 1 | ✗R (status 0) | 2.306930720 | 998 | 958 | 7.2e+12 | -2.1e-05 |
| rows=linear | 1 | ✓A (status 2) | 1.081369123 | 105 | 46 | 1.6e+13 | -2.1e-05 |
| jac=dense | 1 | ✗R (status 0) | 2.322600394 | 998 | 958 | 7.2e+12 | -2.1e-05 |
| hess=bfgs | 1 | ✓R (status 2) | 3.347887004 | 609 | 577 | 3e+14 | -2.1e-05 |
| con_hess=zero | 1 | ✗R (status 0) | 2.236363722 | 998 | 961 | 3.9e+12 | -2.1e-05 |
| barrier=default | 1 | ✗R (status 0) | 2.241085792 | 998 | 964 | 3.9e+12 | -2.1e-05 |
| lift=0.0001 | 1 | ✗R (status 0) | 2.211367494 | 998 | 958 | 2.9e+12 | -2.1e-05 |
| lift=0.01 | 1 | ✗R (status 0) | 2.698569157 | 998 | 961 | 3.3e+12 | -2.1e-05 |
| lift=0.3 | 1 | ✗R (status 0) | 1.996104129 | 998 | 957 | 1e+08 | -2.1e-05 |
| lift=1.0 | 1 | ✓A (status 1) | 1.041074915 | 68 | 1 | 2.3e+03 | — |
| lift=3.0 | 1 | ✗R (status 0) | 5.424361930 | 998 | 959 | 7.2e+12 | -2.1e-05 |
| rows=linear, lift=1.0 | 1 | ✓A (status 2) | 1.081369127 | 35 | 17 | 1.2e+02 | — |
| spread=3.0 | 1 | ✓A (status 2) | 1.041074915 | 49 | 20 | 1.1e+02 | — |
| spread=6.0 | 1 | ✓A (status 1) | 1.041074915 | 64 | 20 | 2.4e+17 | 0.014 |
| spread=12.0 | 1 | ✓A (status 2) | 1.041074914 | 160 | 41 | 8.8e+08 | 4e-05 |
| lift=3.0, spread=6.0 | 1 | ✓A (status 1) | 1.041074916 | 62 | 0 | 69 | — |
| hess=bfgs, spread=6.0 | 1 | ✓A (status 1) | 1.041074914 | 94 | 16 | 7.6e+03 | — |
| offset=pos | 1 | ✓A (status 1) | 1.081369125 | 48 | 0 | 1.3e+02 | — |
| offset=neg | 1 | ✗R (status 0) | 2.204486781 | 998 | 957 | 5.6e+12 | -2.1e-05 |
| offset=varying | 1 | ✓I (status 1) | 1.808194542 | 19 | 0 | 1.5e+02 | — |
| rows=linear, offset=pos | 1 | ✓A (status 2) | 1.081369123 | 47 | 21 | 1.3e+02 | — |
| rows=linear, offset=neg | 1 | ✓A (status 2) | 1.081369123 | 110 | 51 | 1.6e+13 | -2.1e-05 |
| rows=linear, offset=varying | 1 | ✓I (status 1) | 1.864882194 | 19 | 0 | 1.5e+02 | — |
| offset=neg, spread=6.0 | 1 | ✓A (status 1) | 1.081369123 | 44 | 16 | 52 | — |
| offset=varying, spread=6.0 | 1 | ✓A (status 1) | 1.808194542 | 21 | 0 | 57 | — |
| base | 2 | ✗R (status 0) | 2.716738173 | 998 | 961 | 2.8e+12 | -1.1e-05 |
| rows=linear | 2 | ✓A (status 2) | 1.040447897 | 141 | 60 | 3.4e+12 | -1.1e-05 |
| jac=dense | 2 | ✗R (status 0) | 2.716271562 | 998 | 961 | 2.8e+12 | -1.1e-05 |
| hess=bfgs | 2 | ✓R (status 2) | 4.450057136 | 93 | 61 | 5.3e+15 | -1.1e-05 |
| con_hess=zero | 2 | ✗R (status 0) | 2.780725585 | 998 | 964 | 6.3e+12 | -1.1e-05 |
| barrier=default | 2 | ✗R (status 0) | 2.716773880 | 998 | 965 | 2.9e+12 | -1.1e-05 |
| lift=0.0001 | 2 | ✗R (status 0) | 2.738882537 | 998 | 961 | 3.4e+12 | -1.1e-05 |
| lift=0.01 | 2 | ✗R (status 0) | 2.746047957 | 998 | 958 | 3.4e+12 | -1.1e-05 |
| lift=0.3 | 2 | ✗R (status 0) | 2.095319784 | 998 | 961 | 2.8e+08 | -1.1e-05 |
| lift=1.0 | 2 | ✓A (status 1) | 1.012006135 | 35 | 0 | 1.3e+02 | — |
| lift=3.0 | 2 | ✗R (status 0) | 6.420174054 | 998 | 957 | 7e+12 | -1.1e-05 |
| rows=linear, lift=1.0 | 2 | ✓A (status 2) | 1.040447896 | 49 | 21 | 1.3e+02 | — |
| spread=3.0 | 2 | ✓A (status 2) | 1.012006135 | 54 | 18 | 4e+03 | — |
| spread=6.0 | 2 | ✓A (status 1) | 1.012006134 | 33 | 0 | 93 | — |
| spread=12.0 | 2 | ✓A (status 1) | 1.012006135 | 62 | 22 | 1.4e+04 | — |
| lift=3.0, spread=6.0 | 2 | ✓A (status 1) | 1.012006137 | 31 | 0 | 2.2e+02 | — |
| hess=bfgs, spread=6.0 | 2 | ✓A (status 2) | 1.012006134 | 93 | 18 | 3.7e+02 | — |
| offset=pos | 2 | ✓A (status 1) | 1.040447899 | 51 | 1 | 1.3e+02 | — |
| offset=neg | 2 | ✗R (status 0) | 2.631725284 | 998 | 954 | 3.7e+12 | -1.1e-05 |
| offset=varying | 2 | ✓A (status 1) | 1.849618768 | 18 | 0 | 1.5e+02 | — |
| rows=linear, offset=pos | 2 | ✓A (status 1) | 1.040447896 | 44 | 18 | 1.3e+02 | — |
| rows=linear, offset=neg | 2 | ✓A (status 2) | 1.040447897 | 139 | 56 | 3.4e+12 | -1.1e-05 |
| rows=linear, offset=varying | 2 | ✓A (status 1) | 1.887969269 | 19 | 0 | 1.5e+02 | — |
| offset=neg, spread=6.0 | 2 | ✓A (status 1) | 1.040447897 | 27 | 0 | 55 | — |
| offset=varying, spread=6.0 | 2 | ✓A (status 2) | 1.849618768 | 40 | 18 | 57 | — |
