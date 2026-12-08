# Scaled support rows bound the feasible range and force β and γ (#272)

Implementation evidence for ADR 0010 Decision 12
([#272](https://github.com/RMKruse/mltpy/issues/272), decided in
[#269](https://github.com/RMKruse/mltpy/issues/269)). Base tree `e8be328`
(`v0.6.0`); Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, arm64 macOS; R 4.6.1,
`mlt` 1.8.4.

## Implementation decisions taken with RMKruse on 2026-12-08

1. **auglag boxes pinned θ0, β and γ in the scaled increment solve.** With
   `fixed_params={0: -0.2}` on the scaled vertex, β and γ are forced to 0,
   every scaled support row becomes constant and is dropped, and γ was held
   only by its PHR equality row. Along γ the likelihood grows exponentially,
   so the subproblem was unbounded and auglag raised "no usable candidate".
   The base tree raises the same for the three pins written out by hand. Each
   pinned identity coordinate of the increment solve is now boxed at its
   value. Its equality row stays, and the bound multiplier `ν_lo − ν_up` is
   folded into that row's `λ_eq`. `test_auglag_boxed_pins_carry_their_multipliers`
   checks stationarity with those multipliers.
2. **SLSQP's θ is compared with R at rtol 1e-5.** On the forced fit SLSQP's
   θ6 differs from R's by 1.37e-6 relative, along a flat direction, while
   its ℓ agrees to 4e-14. ℓ, df and AIC are checked at 1e-6 on every solver,
   and θ at 1e-6 on auglag and trust-constr.

## R reference

`reference/write_forced_scaled_coef_data.py` writes the scaled vertex's
response (`default_rng(1)`, n = 1000). With β and γ forced to 0 no
covariate enters the likelihood, so the reference is the unconditional fit:
`reference/generate_reference.R` fits `mlt(fixed = c("Bs1(y)" = -0.2))`
with order 6 and offset 0.2. R's auglag
stops 6e-6 short in ℓ, with θ off by 3e-5, so the script polishes the fit
by active-set Newton steps (coefficients tied within 1e-6 grouped),
asserts KKT and a gain in ℓ, and writes `forced_scaled_coef_theta.txt` and
`forced_scaled_coef_loglik.txt` (ℓ = −1053.8940921458363, df 6, AIC
2119.7881842916727).

| solver | verdict | ℓ | max rel. θ error vs R |
|---|---|---|---|
| auglag | verified | −1053.894092145838 | 3.8e-15 |
| slsqp | verified | −1053.894092145882 | 1.4e-6 |
| trust-constr | verified | −1053.894092145838 | 1.0e-11 |

The base tree gives `inconclusive` on every solver here.

## Acceptance

- **A1, the scaled vertex profile** (`vertex_profile.py`,
  `vertex_profile.json`, `vertex_profile.out`). θ0's interval is
  [−0.2, −0.198059006387…] on all three solvers. The upper ends agree to
  3.7e-13, every refit pinned there is verified, and the oracle's likelihood
  ratio there is 3.841458 against χ²₁ = 3.841459, inside brentq's `xtol`.
  θ1–θ6, β and γ equal #266's intervals
  (`research/profile-refused-seed/implementation_after.json`) to 2.7e-16.
  No lower side moved, and no warning was raised over 288 refits per
  solver. Before this change θ0 was `nan` on both sides on every solver.
- **A2, the forced fit**: the table above, with `_fixed_idx_` = [0, 7, 8, 9]
  and df 6.
- **A3, the slack-floor witness** (`TestScaledProfileWitnesses`). The
  relaxed floor lies 1.55e-4 below the true one. The refit there and at the
  inward bisection point both fail, so the side is `nan`. Every finite
  endpoint lies in the true range (the convex programme, certified by an
  NNLS KKT multiplier) and comes from a verified refit.
- **A4, the positive-floor witness** (offset ≡ −0.2): θ0's range end is 0,
  every finite endpoint is at or above the true floor 0.2, and the sides
  that cannot reach it are `nan`.
- **A5** (`test_exact_floor_pin_with_gamma_fixed_forces_beta`): with γ
  pinned, the range end equals the closed form, a pin there forces β, and
  the refit verifies on all three solvers.
- **A6** (`test_relaxed_floor_is_below_the_true_floor`, 12 seeds): the
  relaxed floor never lies above the convex floor, nor above θ0 at sampled
  feasible points.
- **A7, replay** (`replay.py`, `replay_compare.out`). 39 fits replay bit
  for bit: #262's 24 seeded fits without scaled support rows or without
  pins, plus unpinned scaled fits (shift, shift with offset, offset only,
  right-censored shift, and the vertex) on three solvers. The suite was run
  on both trees with `research/kink-certificate/suite_log.py`. Outside the
  new tests, library verdict multisets moved only on these:
  - `test_exponential_scaling_no_shift.py::TestCensoredOnlyRegion::test_fixed_params_reproduce_fit[5]`
  - `test_exponential_scaling_shift.py::TestComposition::test_fixed_beta_at_optimum_reproduces_fit`
  - `test_exponential_scaling_shift.py::TestComposition::test_fixed_gamma_zero_equals_unscaled_fit`
  - `test_optimizer_start_sensitivity.py::test_theta_matches_r_from_every_start[scaling_shift_beta_pinned]`
  - `test_vcov.py::TestProfileWhereVcovIsRefusedOrRidged::test_refused_vertex_gives_finite_intervals[auglag]`
  - `test_vcov.py::…::test_refused_vertex_theta0_is_still_an_inner_fit_failure`,
    rewritten as `test_refused_vertex_theta0_ends_at_the_floor`.

  The first five are auglag fits with a pinned β or γ in the scaled
  increment solve (decision 1). All stay verified and pass. The other
  tests whose verdicts differ are unseeded, and they differ just as much
  between two runs of the base tree. No shared point left `verified`, and
  the test-side strict and acceptance verdicts are identical.
- **A8, LP cost** (`lp_cost.py`; median of 5).

  | pins | n | forced set | budget |
  |---|---|---|---|
  | θ6 = 8 | 10⁴ | 0.11 s | 0.40 s |
  | θ6 = 8 | 10⁵ | 1.06 s | 4.30 s |
  | θ0 = −0.1 | 10⁴ | 0.17 s | 0.40 s |
  | θ0 = −0.1 | 10⁵ | 1.67 s | 4.30 s |

  With the θ6 pin θ0 is unbounded above, so β and γ get no range LP. With
  the θ0 pin β, δ and γ all run.

## Reproduce

    PYTHONPATH=src python research/scaled-support-range/vertex_profile.py out.json
    PYTHONPATH=src python research/scaled-support-range/vertex_profile.py --check out.json
    PYTHONPATH=<base>/src python research/scaled-support-range/replay.py base.json
    PYTHONPATH=src python research/scaled-support-range/replay.py change.json
    python research/scaled-support-range/replay.py --compare base.json change.json
    PYTHONPATH=src python research/scaled-support-range/lp_cost.py
