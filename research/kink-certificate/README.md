# Kink certificate: K1–K3 and power (#271)

Evidence for [Kink certificate in the test checker, with the near-kink library
label and a pre-registered holdout](https://github.com/RMKruse/mltpy/issues/271)
on map #176, under ADR 0017. The calibration (K1), the holdout corpus and
criteria K2–K3 were pre-registered in the
[resolution of #268](https://github.com/RMKruse/mltpy/issues/268#issuecomment-7494954391).
**K1, K2 and K3 pass**, so the certificate is adopted test-side (ADR 0017,
Decision 8). Power is recorded below; it is not a gate.

Measured on `v0.6.0` at `fa10eee` plus this change (src as committed with this
directory), Apple M5 Pro, macOS 26.6.2 arm64, Python 3.13.13, NumPy 2.5.4,
SciPy 1.18.1, `VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`, four shards in
parallel, `random_state=0` at library defaults. References: R 4.6.1, mlt 1.8.4,
basefun 1.2.6. The base tree is `fa10eee`'s `src`.

## Scripts

- `holdout.py`: the 118 pre-registered designs × {auglag, SLSQP,
  trust-constr}. It captures every candidate the restart ranking scores (through
  `_candidate_rank`, with its point through `_verify_point`). It judges the
  returned point and the lowest usable candidate with the checker's `accept`,
  and logs every candidate's library verdict by θ hash. `--no-checker` gives
  the library-only run used on the base tree. `--export-r` writes the
  convex stratum's exact cells for #259's `r_reference.R`.
- `summarise.py`: K2, K3 on the holdout, and power (`results/summary.txt`).
- `details.py`: not-certified points by their gap to the best F on the convex
  stratum, and every smooth-gradient disagreement (`results/details.txt`).
- `probe.py`: two causes of not-certified points (`results/probe.txt`).
- `suite_log.py` + `suite_diff.py`: K3 on the test suite, a pytest plugin that
  logs every `_verify_point`, `check` and `accept` call on the base tree and
  on the change, and their diff (`results/suite_diff.txt`).

```
python research/kink-certificate/holdout.py --out results/holdout_i.jsonl --shard i/4
PYTHONPATH=<base src> python research/kink-certificate/holdout.py --no-checker \
    --out results/base_i.jsonl --shard i/4
python research/kink-certificate/holdout.py --export-r DIR
Rscript research/laplace-shift-trust-constr-hessian/r_reference.R DIR results/r_reference.json
python research/kink-certificate/summarise.py results/holdout_*.jsonl \
    --base results/base_*.jsonl --r results/r_reference.json
```

Designs: #265's generator (`research/laplace-kink-trust-constr-bfgs/measure.py`,
which runs #259's for untruncated designs) with fresh seeds. The weighted
truncated cells draw integer weights 0–3 after #265's truncated draws, as #259
draws them. Interaction designs use #259's latent model on one covariate with
`h(y|x) = a(y)ᵀ Θ b(x)` (Bernstein order 4 in y, order 1 in x on (−1, 1)), from
their own stream `SeedSequence([271, 1, seed, n])`. Seeds 6–8, 6–11 and 13–27
are unused by #259 (0–2) and #265 (3–12). One design per stratum was fitted
before the run to check the harness (no results examined).

## K1, calibration (`tests/test_solver_checker.py`)

| case | verdict |
|---|---|
| `|t| + 0.5t` at 0 | certified, s = −0.5 at every τ (W = 1e-8, 1, 1e8) |
| `|t| + 1.5t` at 0 | not certified (s = −1, residual 0.5) |
| `|t| + 0.5t` at ±5e-7 / ±5e-9 | not certified (τ = 1e-8, 1e-7) / certified |
| duplicate kink rows; p + 1 = 3 rows through a vertex of R² | certified, s-set of dimension 1 |
| Laplace LAD design, one exact row forced to h = 0 off the MLE (3 rows tried) | not certified |
| the same convex design's exact MLE (closed form: an LP vertex, then δ = n / min L) | certified, 2 kink rows, s strictly inside (−1, 1) |

## K2, soundness on the convex stratum: pass

On the 18 unscaled, untruncated designs, 36 points are kink-certified
(returned points and lowest held candidates, counted separately, which often
coincide), and none lies more than 1e-6 per unit weight above the lowest F that
any solver or mlt 1.8.4 reaches on its design. On the 6 exact cells the best
mltpy point is 1.3e-9 to 2.6e-7 below mlt 1.8.4.

## K3, the library label: pass

- **Holdout:** every fit is bit-identical across the two trees (returned θ and
  the sequence of every scored candidate). 3,523 candidate labels and 216
  returned labels move, all `rejected` → `inconclusive` with the near-kink
  reason, at returned points with smallest |h| ≤ 6.7e-7. No point leaves
  `verified`. No returned point leaves `accept`, since the strict, convex and
  MFCQ verdicts are unchanged code and acceptance can only gain the kink
  certificate.
- **Suite:** 91 gate calls at 91 shared points move, all `rejected` →
  `inconclusive` with `near_kink=True`, in two tests:
  `test_profile_laplace_kink_refits_fail_before_interval` (77) and
  `TestThetaStart::test_laplace_refit_at_infeasible_pin_keeps_exact_hessian`
  (14). No shared point leaves `verified`, and no strict or `accept` verdict
  moves on any of 580 / 426 shared points. The other differences are call
  counts and points in one run only, in the tests known to vary from run to run
  (hypothesis, unseeded searches, `test_trust_constr_objective_hessian`), plus
  the new tests.

## Power (recorded, not a gate)

**Lower held candidates.** On 41 truncated fits the search held a usable point
more than 1e-6 per unit weight below the returned one (auglag 6, SLSQP 11,
trust-constr 24), as #267 found. 31 of those lower points have a row within 1e-8
of the kink. **14 of 41 certify** (auglag 0/6, SLSQP 5/11, trust-constr 9/24).
The other 27:

| cause | count | evidence |
|---|---|---|
| no row within 1e-6: out of class | 9 (all trust-constr) | the fog patch "trust-constr kink fits that stop short of the kink" |
| gates fail at every threshold | 11 (auglag 6, SLSQP 1, trust-constr 4) | residuals 1.2e-6 to 4.6e-3 |
| gates fail only at the tighter thresholds | 6 | a row between 1e-8 and 1e-6 |
| smooth gradient disagrees | 1 | the oracle's Richardson step (below) |

**Returned points** (`results/summary.txt`), kink-certified of those in class:
auglag 14/112, SLSQP 67/107, trust-constr 28/60. On the convex stratum, where
the optimum is known, every certified returned point is within 1e-9 of the best
F. Of the not-certified ones, 10 are also within 1e-9 (`results/details.txt`).
They fail because the solver stops short of the vertex: a further row at |h| of
1.1e-6 to 1.1e-5, just outside the widest threshold, or between thresholds
(`results/probe.txt`). Such a point is not stationary, so refusing it is
correct, and the loss is the solver's precision at the vertex, on SLSQP and
trust-constr as well as auglag.

**Oracle step.** 27 points (13 returned, 14 held) fail the smooth-gradient gate
by 1.1e-7 to 1.1e-6, all on truncated designs. `probe.py` shows this is the
oracle's Richardson error at its default step 1e-3: at step 1e-4 the
disagreement falls from 3.7e-7 to 6.6e-12, 1.1e-6 to 4.3e-8 and 1.2e-7 to
1.6e-9. The truncation and censored Laplace terms are C¹ but not C² at h = 0,
which a 1e-3 stencil crosses. The gate fails safe; the step is ADR 0017,
Decision 5's `grad_richardson` as calibrated, and is not changed here.

## Limitations

First-order evidence only, as ADR 0017, Decision 7 rules: no second-order or
uniqueness gate, and no objective-gap bound. K2 is the only check against a
known optimum. On the nonconvex strata a certified point is a directional
stationary point, which may lie above a lower one.
