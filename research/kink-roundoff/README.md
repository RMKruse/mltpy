# Kink certificate: the library's sign at roundoff (#275)

Evidence for [Kink certificate: take sign(h) at roundoff consistently with the
library](https://github.com/RMKruse/mltpy/issues/275) on map #176, under ADR
0017's amendment of 2026-12-09. The rule, decided with RMKruse: where the
oracle's sign fails the kink certificate's gradient-agreement gate, the
library may carry any `np.sign` value σᵢ ∈ {−1, 0, 1} on a *roundoff row*
(`|hᵢ| ≤ 2γ_m (|∇hᵢ|·|θ| + |cᵢ|)`), chosen by one HiGHS MILP. The change is
test-side only; the library is unchanged.

Measured on `v0.6.0` at `1a3a755` plus this change (`src` unchanged;
`optimizer.py` sha256 `b2b9d563…`, the tree #274's fresh run measured).
Apple M5 Pro, macOS 26.6.2 arm64, Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1,
`VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`, `random_state=0`.

## #274's fresh holdout, rejudged

```
PYTHONPATH=src python research/kink-polish/holdout.py --seeds fresh \
    --out research/kink-roundoff/results/fresh_rejudge_i.jsonl --shard i/4
python research/kink-roundoff/rejudge.py \
    "research/kink-polish/results/fresh_change_*" \
    "research/kink-roundoff/results/fresh_rejudge_*"   # results/rejudge.txt
```

`rejudge.py` checks that every fit replays (raise, θ hash, F, library verdict,
lowest held point) and lists every checker verdict that moves.

- All 354 fits (118 designs × 3 solvers) replay bit for bit.
- The moves are exactly the 20 returned and 20 lowest-held points that #274's
  `sign_aligned` diagnostic predicted (auglag 7, SLSQP 7, trust-constr 6, all
  in the interaction stratum, with 1 or 2 flipped rows each). Each moves
  `kink: not certified → certified` and `accepted: False → True`. No strict,
  convex or MFCQ verdict moves, and no other point moves.
- Kink-certified returned points go from 105 / 103 / 70 to 112 / 110 / 76
  (auglag, SLSQP, trust-constr); interaction is now 12/12 on every solver.
  Lowest held points go from 107 / 109 / 93 to 114 / 116 / 99.

## The suite

`research/kink-certificate/suite_log.py` + `suite_diff.py` on the base tree
(`git archive 1a3a755`) and the change: `results/suite_diff.txt`.

- Both runs pass: 7,775 tests on the base, 7,782 on the change (six
  roundoff unit tests, and two adversaries in place of the old
  `sign_at_zero` one, which now certifies with σ = 1 on purpose).
- No shared key's strict or `accept` verdict moves (618 strict keys, 435
  `accept` keys). Keys in one run only are the reparametrised
  `test_kink_oracle_agreement_gates`, the new
  `test_library_sign_on_a_roundoff_row_is_unresolved`, and the scaled and
  interaction tests of `test_optimizer_kink_polish.py`, which now call
  `accept`: all six of their points are kink-certified.
- Library-side differences are the run-to-run noise of unseeded and
  hypothesis tests (`test_trust_constr_objective_hessian`, the unseeded-search
  replays, `test_cdf_is_monotone_hypothesis`); the library is unchanged and no
  shared key leaves `verified`.
