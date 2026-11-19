## Provenance

- evidence_checkout: `2cecbac23c59f3340aa7a6847058b2ceb2064c93`
- library_source_sha256: `0de06e114f3290c661afc5f9c1325119437826cd513755e8d8cf2b684f6ab4e3`
- design_data_sha256: `0cde4b872d106326ff1f26b3ddb5a8835bf982c031e1241b3cefe12d36875343`
- src dirty: False
- Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, BLAS accelerate
- macOS-26.6.2-arm64-arm-64bit-Mach-O (arm64), threads {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
- seeds: {'start_draws': 172, 'random_state': 0, 'radii': [0.1, 0.1, 1.0, 1.0]}

## Starts

- `shift_False_offset_-0.2`: common; perturbed_1_r0.1 (draw 1); perturbed_2_r0.1 (draw 0); perturbed_3_r1 (draw 79); perturbed_4_r1: no feasible draw in 100
- `shift_False_offset_+0.2`: common; perturbed_1_r0.1 (draw 0); perturbed_2_r0.1 (draw 0); perturbed_3_r1 (draw 80); perturbed_4_r1 (draw 61)
- `shift_True_offset_-0.2`: common; perturbed_1_r0.1 (draw 1); perturbed_2_r0.1 (draw 1); perturbed_3_r1: no feasible draw in 100; perturbed_4_r1: no feasible draw in 100
- `shift_True_offset_+0.2`: common; perturbed_1_r0.1 (draw 0); perturbed_2_r0.1 (draw 0); perturbed_3_r1: no feasible draw in 100; perturbed_4_r1: no feasible draw in 100

## Verdicts per start

Ported checker verdict (A/R/I), then raw `converged` (✓/✗); n/r = no feasible draw in 100.

| design | solver | common | perturbed_1_r0.1 | perturbed_2_r0.1 | perturbed_3_r1 | perturbed_4_r1 | package default | accepted | at best F (≤1e-9) |
|---|---|---|---|---|---|---|---|---|---|
| `shift_False_offset_-0.2` | auglag | I ✗ | I ✗ | I ✗ | I ✗ | n/r | I ✗ | 0/5 | 5/5 |
| `shift_False_offset_-0.2` | slsqp | I ✗ | I ✗ | I ✗ | I ✗ | n/r | I ✗ | 0/5 | 5/5 |
| `shift_False_offset_-0.2` | trust-constr | I ✗ | I ✗ | I ✗ | I ✗ | n/r | I ✗ | 0/5 | 5/5 |
| `shift_False_offset_+0.2` | auglag | I ✗ | I ✗ | I ✗ | I ✗ | I ✗ | I ✗ | 0/6 | 6/6 |
| `shift_False_offset_+0.2` | slsqp | I ✗ | I ✗ | I ✗ | I ✗ | I ✗ | I ✗ | 0/6 | 6/6 |
| `shift_False_offset_+0.2` | trust-constr | I ✗ | I ✗ | I ✗ | R ✗ | I ✗ | I ✗ | 0/6 | 5/6 |
| `shift_True_offset_-0.2` | auglag | I ✗ | I ✗ | I ✗ | n/r | n/r | I ✗ | 0/4 | 4/4 |
| `shift_True_offset_-0.2` | slsqp | I ✗ | I ✗ | I ✗ | n/r | n/r | I ✗ | 0/4 | 4/4 |
| `shift_True_offset_-0.2` | trust-constr | I ✗ | I ✗ | I ✗ | n/r | n/r | I ✗ | 0/4 | 4/4 |
| `shift_True_offset_+0.2` | auglag | I ✗ | I ✗ | I ✗ | n/r | n/r | I ✗ | 0/4 | 4/4 |
| `shift_True_offset_+0.2` | slsqp | I ✗ | I ✗ | I ✗ | n/r | n/r | I ✗ | 0/4 | 4/4 |
| `shift_True_offset_+0.2` | trust-constr | I ✗ | I ✗ | I ✗ | n/r | n/r | I ✗ | 0/4 | 4/4 |

## Best feasible objective per design

- `shift_False_offset_-0.2`: F = 1.609487056763; 15 feasible points within 1e-6, spread 2.3e-14
- `shift_False_offset_+0.2`: F = 1.609487056763; 17 feasible points within 1e-6, spread 3.7e-13
- `shift_True_offset_-0.2`: F = 1.609487056763; 12 feasible points within 1e-6, spread 4.2e-13
- `shift_True_offset_+0.2`: F = 1.609487056763; 12 feasible points within 1e-6, spread 4.9e-13

## Why nothing is accepted

- 56/57 returned points have every support row active (normalised slack ≤ 1e-8); the remaining 1: shift_False_offset_+0.2 trust-constr perturbed_3_r1 (F − best 1.95, `The maximum number of function evaluations is exce`)
- On those points max(|θ₀ + offset|, |β|, |γ|) = 3.0e-13.
- Active Jacobian at τ = 1e-7 (shift, rank, columns): (False, 3, 151): 32, (True, 4, 151): 24
- Lowest-bin rows at h ≤ 0 → ported-oracle gradient error: 0→0, 2→0.0671, 3→0.1007, 7→0.235, 8→0.2685, 9→0.3021, 11→0.3692, 12→0.4028, 16→0.5371, 17→0.5706, 20→0.6713, 24→0.8056, 25→0.8392, 27→0.9063, 29→0.9734, 30→1.007
- Feasible-side oracle: max gradient error 1.0e-14.
- Feasible-side oracle: 56/56 points pass every residual gate (stationarity ≤ 1e-6, dual ≤ 1e-8, complementarity ≤ 1e-6) at all three activity thresholds; verdicts: {'inconclusive': 56}
- Worst stationarity over thresholds: 4.1e-07.

## Status against the checker

| solver | ✓A | ✓I | ✓R | ✗A | ✗I | ✗R |
|---|---|---|---|---|---|---|
| auglag | 0 | 0 | 0 | 0 | 19 | 0 |
| slsqp | 0 | 0 | 0 | 0 | 19 | 0 |
| trust-constr | 0 | 0 | 0 | 0 | 18 | 1 |

Library gate: 56× inconclusive (rank-deficient or rank-sensitive active Jacobian); 1× rejected (first-order gates fail at every activity threshold)
Raw backend success: auglag False: 16, auglag True: 3, slsqp True: 19, trust-constr False: 1, trust-constr True: 18
Warnings on the package-default fits: 2× UserWarning: delta_grad == 0.0. Check if the approximated function is linear. If the function is linear better results can be obtaine

## Before and after

| design | solver | before: accepted | before: feasible at best F | now: accepted | now: feasible at best F |
|---|---|---|---|---|---|
| `shift_False_offset_-0.2` | auglag | 0/6 | 0/6 | 0/5 | 5/5 |
| `shift_False_offset_-0.2` | slsqp | 4/6 | 6/6 | 0/5 | 5/5 |
| `shift_False_offset_-0.2` | trust-constr | 0/6 | 0/6 | 0/5 | 5/5 |
| `shift_False_offset_+0.2` | auglag | 0/7 | 0/7 | 0/6 | 6/6 |
| `shift_False_offset_+0.2` | slsqp | 0/7 | 7/7 | 0/6 | 6/6 |
| `shift_False_offset_+0.2` | trust-constr | 0/7 | 0/7 | 0/6 | 5/6 |
| `shift_True_offset_-0.2` | auglag | 0/5 | 0/5 | 0/4 | 4/4 |
| `shift_True_offset_-0.2` | slsqp | 5/5 | 5/5 | 0/4 | 4/4 |
| `shift_True_offset_-0.2` | trust-constr | 0/5 | 0/5 | 0/4 | 4/4 |
| `shift_True_offset_+0.2` | auglag | 0/5 | 0/5 | 0/4 | 4/4 |
| `shift_True_offset_+0.2` | slsqp | 5/5 | 5/5 | 0/4 | 4/4 |
| `shift_True_offset_+0.2` | trust-constr | 0/5 | 0/5 | 0/4 | 4/4 |

Before = audit #174 at `3e67ae9` (7 runs per cell: R0, R3, common, 4 perturbed; R0 equals common). Now = 6 runs per cell (common, 4 perturbed, package default R3). Best accepted F before: shift_False_offset_-0.2 1.609487056762, shift_False_offset_+0.2 none, shift_True_offset_-0.2 1.609487056763, shift_True_offset_+0.2 1.609487056772

## Acceptance (#212)

- Every design has an accepted solution: False
- auglag (package default) accepted on each design: False
- Close with the table: False → otherwise a diagnosis issue is required.
