# Mandatory-corpus extension of the mathematics audit (#183)

Evidence only. No production code, defaults, tolerances or tests were changed.
Part of [Audit optimizer correctness, R parity, and performance](https://github.com/RMKruse/mltpy/issues/168).
It extends [Audit likelihood, derivative, and constraint mathematics](https://github.com/RMKruse/mltpy/issues/173)
(`research/likelihood-math-audit/`) to the parts of the agreed corpus that
audit did not run. It uses the gates, calibration rule and provenance of
[the agreed protocol](https://github.com/RMKruse/mltpy/issues/172#issuecomment-6563332662).

## Answer

**The #173 verdicts hold on the unexercised corpus, and F1 does reach the
ordinal path, both in principle and during real fits.**

- **Interaction × scale and the categorical x-bases.** Value, per-row,
  gradient and score are exact to the gates on all 3,600 records (OneHot and
  Ordinal x-bases included) and agree with R mlt at the same parameters. The
  finite-difference interaction Hessian (F7) fails the Hessian gate broadly,
  and the failure extends to the γ blocks.
- **Dataset seeds 0, 1 and 2.** The shift-path verdicts are seed-invariant
  except where a seed changes F1 exposure or Laplace-kink proximity. No new
  failure mechanism appears.
- **Polr / ordinal.** Faithful and R-equal wherever no two-sided row's lower
  end lies in the upper tail. F1 breaks value, gradient and Hessian for every
  Polr link once one does. In practice, SLSQP trajectories enter that region
  in 15 of 17 fits, including the existing cloglog R fixture, and auglag in
  2 of 17. No returned solution was affected.

New beyond F1–F8 / L1–L3:

- **N1**, a trust-constr crash on binary (K = 2) ordinal models;
- **R1** and **R2**, two R-reference limitations that the remediation
  acceptance tests must avoid.

## Provenance and rerun

- **Library source.** sha256 `47fbb2b7…` (sorted `src/mltpy/*.py`), identical
  to the #171/#173/#174 baseline `2659daca`. The checkout is `cec61c2` plus
  this directory.
- **Python.** 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS 26.6.2 arm64,
  single-threaded.
- **R.** 4.6.1 with mlt 1.8.4, tram 1.4.7, basefun 1.2.6 and variables 1.1.2,
  the pinned R contract.
- **Script hashes** are recorded under `results.json → provenance`.
- **Reuse.** The #173 oracle (`../likelihood-math-audit/oracle.py`, which
  never imports mltpy) and the #173 case machinery (`probe.py`: gates,
  `make_design`, `base_theta`, `check_case`) are imported unchanged.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  PYTHONPATH=src .venv/bin/python research/likelihood-math-corpus/corpus.py \
  --out research/likelihood-math-corpus/results.json            # ~4 min
Rscript research/likelihood-math-corpus/r_corpus.R \
  research/likelihood-math-corpus/results.json research/likelihood-math-corpus/r_results.json
.venv/bin/python research/likelihood-math-corpus/analyse.py     # writes matrix.md
```

`--section <name>` reruns one section and merges it into the existing output.
The files are:

- `results.json`: raw records;
- `r_results.json`: R at the same parameters;
- `matrix.md`: every table this report cites.

## Method and oracle calibration

**Gates (per unit weight).**

| Quantity | Gate |
|---|---|
| F and per-row | 1e-9 |
| Gradient | atol 1e-7, rtol 1e-6 |
| Hessian, componentwise (coordinate directions; every case is small) | atol 1e-6, rtol 1e-5 |

Calibration must resolve at least 10× below the relevant gate. Each oracle
was calibrated as follows (`calibration` in `results.json`).

- **Scaled interaction Hessian (γ blocks).** For the normal link the
  per-row NLL is h²/2 − log g′ − ½ s·γ, with h = g·f + o and
  f = exp(½ s·γ). Its closed-form Hessian is:
  - ΘΘ: f² t tᵀ + d dᵀ/g′²
  - Θγ: ½ f (g f + h) t sᵀ
  - γγ: ¼ g f (g f + h) s sᵀ

  The cs + Richardson oracle matches it to **6.2e-13** over the three
  x-bases, q_s ∈ {1, 2}, both offsets and three points.
- **Exponential, exact interaction rows.** The full-line log f = −h is
  analytic, so the complex-step oracle applies directly. #173's coarse
  Richardson² route is not needed.
- **Laplace, exact interaction rows.** The oracle uses the branch formula:
  the signs of h are frozen at θ₀, which makes the function analytic on that
  branch. A record is flagged kink-near, and its Hessian verdict counted as
  inconclusive, when min |h| < 1e-2. Below that the oracle's reach (1e-3)
  could cross the kink.
- **Categorical bases.** The `OneHotBasis` and `OrdinalBasis` evaluations
  equal exact one-hot integer matrices bit for bit.
- **Ordinal oracle.** The oracle reads level codes, never `CensoredData`:
  ℓ_i = log P(θ_{k−1} + η_i < Z ≤ θ_k + η_i), with η = xβ + offset and
  tail-selecting intervals. Its complex-step and Richardson gradients agree to
  ≤ 4.1e-13.
- **Interval reference for the practice monitor.** The tail-selecting
  difference loses about ε/(w·rate) relative accuracy, so it is *not*
  calibrated for widths of a few ulps. Such widths occur when an SLSQP iterate
  collapses two cutpoints to about 2e-14 apart. There the reference switches
  to 5-point Gauss–Legendre quadrature, whenever w·(1 + |ψ|) < 1e-2. Against
  exact truth over widths 1e-14 … 2 and lower ends −8 … 12 it agrees to
  ≤ 9.1e-12, about 110× below the row gate. The truth is the closed forms in
  the realised width w for logistic and min-EV, and quadrature or the
  curvature-corrected midpoint rule for normal.
- **R maps.** Both are verified, not assumed.
  - *Interaction.* R's coefficient vector is y-fastest (column-major on the
    (p, q) matrix), then γ. This is checked as R's tensor `model.matrix`
    times the mapped Θ (× exp(½ s γ)) against the independent h, to
    ≤ 5.1e-15.
  - *Polr.* R parm = [cutpoints | −β] (tram's negative shift). The trafo at
    the observed levels matches exactly. The offset enters with a + sign in
    both: R's logLik equals the oracle with varying offsets to ≤ 1.5e-15.

## Results

### 1. Interaction × supported scale × categorical x-bases

The design is a full factorial. Most factors were crossed at all three
seeds; the weight multipliers ran at seed 0 only.

| Factor | Levels |
|---|---|
| Link | normal, logistic, min/max-EV, Cauchy, exponential, Laplace |
| x-basis | Bernstein (order 2), OneHot (K = 3), Ordinal (K = 4) |
| q_s | 0, 1, 2 |
| Offset | zero, varying |
| Weights | unit, nonuniform |
| Weight multiplier | 1, 1e4, 1e8 (seed 0); 1 (seeds 1 and 2) |
| Point | start, perturbed, tail (Θ × 4) |

That gives 3,600 records, with n = 60 and θ of size 12–14.

| Gate | Result |
|---|---|
| F, per-row, gradient | **3600/3600** pass. Max F error 7.1e-15, max row error 4.4e-15, max gradient ratio 1.2e-8 |
| `score_matrix` column sums vs −gradient | ≤ 1.2e-14 |
| Hessian (FD, F7), non-kink records | **647/3332 pass**; ratio up to 5.9 at start, 6.7 perturbed, 82 at tail |
| …ΘΘ block | fails 2595/3332, max ratio 82 |
| …Θγ block (new) | fails 1435/2230, max ratio 17 |
| …γγ block (new) | fails 269/2230, max ratio 4.5 |
| SE effect (√diag H⁻¹, where both H are PD) | max relative error 3.5e-3 at start, 4.5e-3 perturbed, **0.16** at tail |

- **x-basis.** OneHot and Ordinal x-bases behave identically: they produce
  the same one-hot design. Bernstein x-bases fail the Hessian gate somewhat
  more often. No categorical-specific mechanism exists.
- **Weight scale.** F7's per-unit-weight error does **not** grow with the
  weight multiplier: the pass rate rises from 102/662 at 1 to 242/662 at 1e8,
  and the max ratios are similar. It grows with the size and curvature of F
  (tail points). This refines #173's wording, "grows with translation and
  weight scale".
- **Data sensitivity.** Seeds 1 and 2 (multiplier 1) show the same picture:
  all value and gradient gates pass, with Hessian passes of 69/720 and
  127/720.

**At the MLE (existing R fixtures, R's fitted θ).** The FD Hessian is at the
gate:

| Fixture | Ratio | Gate | Max relative SE error |
|---|---|---|---|
| `interaction_bs_bs_normal` | 1.42 | fails | 1.0e-3 |
| `interaction_bs_bs_logistic` | 0.98 | passes | 1.1e-3 |
| `stram_bs_bs_normal` | 0.51 | passes | 2.6e-4 |
| `stram_onehot_lm` | 0.92 | passes | 1.0e-4 |

So vcov at a fitted point is affected only at about 1e-3 relative. The large
errors arise off the optimum, which is where the solvers consume the Hessian
(`optimizer.py:1532`, #173).

**R parity, same parameters.** There are 16 cases: 4 links × {Bernstein,
OneHot} × q_s ∈ {0, 1}, with varying offset and nonuniform weights.

- **F.** |py − R| ≤ 5.0e-15 and |R − oracle| ≤ 5.1e-15.
- **Gradient.** ≤ 3.9e-16 (R `estfun` column sums).
- **Hessian, unscaled.** R's analytic Hessian matches the oracle to ≤ 5.6e-14,
  while the library's FD Hessian is 7.3e-7 to 1.4e-6 off.
- **Hessian, scaled.** R is not a reference; see R1.

### 2. Shift-path case matrix at dataset seeds 0, 1 and 2

The #173 configurations (7 links × 7 censoring/truncation types × 4 rotated
design/offset/weight combinations × points) were rerun with each dataset seed,
for 1,680 records with unchanged gates.

| Seed | F | Row | Gradient | Hessian |
|---|---|---|---|---|
| 0 | 549/560 | 549/560 | 549/560 | 542/560 |
| 1 | 551/560 | 551/560 | 549/560 | 539/560 |
| 2 | 560/560 | 560/560 | 560/560 | 552/560 |

- **Attribution.** Every failure falls under one of two mechanisms. No
  failure is unexplained.
  - **F1, 20 records.** All are min-EV interval or right/two-sided truncated
    records at the tail point, with seeds 0 (11) and 1 (9). Among non-Laplace
    records, "fails a gate" and "has a window lower end ≥ 2.63" coincide
    exactly (0 exceptions either way). Seed 2's data never reach the
    threshold, which is why it passes.
  - **L2, 27 records.** All are Laplace records with the kink inside the
    oracle's reach. One seed-2 record lies outside #173's 1e-2 flag (min |h| =
    0.0111) but inside the coarse Richardson² oracle's 1e-2 outer step. With
    a 1e-3 step the library passes (ratio 0.008), so this is an oracle reach
    effect, not a defect (`laplace_recheck`).
- **Seed sensitivity.** 32 of 560 configurations change verdict with the
  seed, all through those two exposures: 11 min-EV, 21 Laplace.
- **Passing domain.** Errors stay at #173's order of magnitude for every
  seed: max F error ≤ 7.5e-13, gradient ratio ≤ 1.7e-5 and analytic-link
  Hessian ratio ≤ 1.3e-5.

### 3. Polr / ordinal likelihood (`OrdinalBasis`, INTERVAL)

The design crosses the following, giving 864 records with n = 200.

| Factor | Levels |
|---|---|
| Link | logistic, probit, cloglog (the three Polr links) |
| K | 2, 3, 5 |
| Covariates | none, 2 |
| Offset | zero, varying |
| Weights | unit, nonuniform |
| Seed | 0, 1, 2 |
| Point | true, perturbed, lower-tail mirror, upper-tail, beyond-clip |

The upper-tail point shifts all cutpoints so that the largest lower end over
the two-sided rows sits 1.5 above the link's narrow-branch threshold. The
lower-tail point is the mirror control.

- **Encoding.** The `CensoredData` endpoints are exactly (k−1, k], with ±∞
  at the end levels, in 864/864 records.
- **True, perturbed and lower-tail points.** 576/576 pass every gate: F ≤
  7.1e-15, gradient ratio ≤ 5.9e-9, Hessian ratio ≤ 2.5e-6, score sums ≤
  5.7e-15.
- **Upper-tail point, F1.** 0/144 pass any gate. Every record has ≥ 14
  affected rows.

  | Link | Max F error per unit weight | Gradient ratio |
  |---|---|---|
  | logistic | 0.079 | up to 1.5e5 |
  | probit | 3.1 | up to 1e6 |
  | cloglog | 93 | up to 1e6 |

  The error has a **constant direction**: library F > oracle F (the
  likelihood is understated) in 144/144 records. This is measured, not
  proven in general.
- **Beyond-clip point (F2 on the ordinal path).** All 144 records raise
  `InfeasibleParameterError`. Both clipped ends meet at 30 and the interval
  collapses, although the oracle F is finite.
- **R parity at the same parameters.** There are 18 cases: 3 links ×
  K ∈ {3, 5} × {true, perturbed, upper_tail}, with varying offset and
  nonuniform weights.
  - At true and perturbed points R, the library and the oracle agree:
    F ≤ 1.5e-15, gradient ≤ 2.1e-14, Hessian ≤ 1.4e-12.
  - At upper-tail points R is itself not a valid reference; see R2.

**Does F1 reach the ordinal path in practice?** `polr_practice` fits 17
designs with all three solvers (seed 0) and instruments `_log_diff_ndtr`
against the calibrated reference:

- the R fixture `polr_*` (n = 300, K = 3, three links);
- the `tests/test_polr.py` designs (K = 4 synthetic and K = 2);
- constructed stress designs: n = 1000, K = 6, strong covariate effects,
  normal, logistic, min-EV and Cauchy latent responses, each fitted with all
  three links, so they include misspecified heavy upper tails.

| Solver | Fits entering the F1 region | Calls over gate | Worst single-call error | Lower end hit the ±30 clip | F1 rows at returned θ |
|---|---|---|---|---|---|
| SLSQP | 15/17 | 13/17 | 2.7e12 nats (cloglog) | 12/17 | 0 |
| auglag (default) | 2/17 (cloglog on stress data) | 2/17 | 5.1 nats | 0 | 0 |
| trust-constr | 0/17 | 0/17 | 2.6e-13 | 0 | 0 (1 crash, N1) |

So yes: F1 is reached during real Polr fits. On the existing R fixture, the
SLSQP cloglog trajectory makes one call with a 5.1e5-nat error. The probit
and logistic trajectories reach lower ends of 9.1 (above probit's 4.75
threshold) and 12.4 without an over-gate call. auglag reaches the region only
on strong-effect cloglog data.

- **Fitted points.** Every returned θ has no affected row. The final F
  matches the oracle to ≤ 4.4e-16, and the oracle gradient norm is
  ≤ 2.6e-6 (SLSQP) or ≤ 1e-8 (auglag/trust-constr).
- **R fixture parity.** The fits equal R's to |ΔF| ≤ 1e-11 per unit weight,
  with coefficients within 5e-6.
- **Interpretation.** The understated upper-tail likelihood plausibly
  repels the solvers from the region, which is consistent with clean
  returned points. This is a hypothesis; the line searches were not traced.

## Findings: changes to #173 severity and confidence

| # | Change |
|---|---|
| F1 | **Scope widened, confidence raised; severity stays high.** Now confirmed on the Polr path for all three Polr links (value, gradient, Hessian) and observed in real SLSQP and auglag trajectories, including an existing R fixture. Its effect on returned solutions was not observed in this corpus. Seed sensitivity is entirely F1 exposure for min-EV. |
| F2 | Confirmed on the ordinal path (beyond-clip `InfeasibleParameterError` with a finite oracle). SLSQP trajectories reach the clip in 12/17 Polr fits. Already decided by [Decide the likelihood evaluation-domain contract](https://github.com/RMKruse/mltpy/issues/182#issuecomment-6612981653); that decision covers `predict_proba`'s own ±30 η clip (`tram.py:1696`) as a "shared prediction/Polr distribution call". |
| F7 | **Extended; severity stays medium, with a sharper description.** The failure covers the Θγ and γγ blocks of the scaled interaction Hessian, and OneHot/Ordinal x-bases equally. Per unit weight it does not grow with the weight multiplier. It is about 1e-3 relative in SE at fitted points, and up to 0.16 at tail points that solvers visit. Acceptance must use the analytic oracle, not R (R1). |
| L2 | Unchanged in substance. The kink-proximity flag must follow the oracle's reach: a coarse Richardson² oracle needs a wider flag than 1e-2. |
| F3–F6, F8, L1, L3 | Not re-exercised beyond #173 and unchanged. The practice monitor shows that `_log_diff_ndtr`'s narrow branch is the *accurate* rule for genuinely ulp-narrow intervals (collapsed cutpoints at a tight monotonicity row). The F1 rework must keep a width-based narrow rule, as #173 proposed. |

## New mechanisms

### N1. trust-constr crashes on models with no monotonicity rows (medium, confirmed)

- **Mechanism.** `build_constraints(..., solver="trust-constr")` always
  emits `LinearConstraint(D, 0, inf)` (`constraints.py:1539`). For a single
  ordinal cutpoint (K = 2, `OrdinalBasis(K=2)`), D has shape (0, p). SciPy
  1.18.1's `update_state_sqp` then takes `np.max` of an empty array and raises
  a raw `ValueError: zero-size array to reduction operation maximum`.
- **Reach.** `Polr(K=2)`, a binary cloglog/logit/probit regression, fails
  with `solver="trust-constr"` with or without covariates, and so does a
  `CTM(OrdinalBasis(K=2), INTERVAL)`. auglag and SLSQP fit the same models
  correctly.
- **Smallest scope.** Omit empty constraint blocks for trust-constr, or
  route a constraint-free problem without them.
- **Acceptance test.** `Polr(K=2)` under all three solvers returns the same
  accepted solution.
- **Owner.** It sits at the solver/constraint interface, so it belongs with
  the solver findings in the remediation plan.

### R1. R `Hessian()` is not a same-parameter reference for scaled models (reference limitation)

- **Mechanism.** In mlt 1.8.4, `.mlt_setup` builds `ret$hessian(beta,
  weights)` for location-scale models as
  `stats::optimHess(ret$par, loglikfct, scorefct, …)`. It evaluates at the
  *fitted* `ret$par` and ignores `beta`, because an analytical Hessian is
  "not available for location-scale models".
- **Evidence.**
  - Against central differences of R's own `estfun`, the error per unit
    weight is 0.07–0.20 at our parameters, and about 1e-8 at the fitted
    coefficients.
  - The same holds for plain shift + scale and scale-only models: 3.7e-3 and
    7.7e-4 at a perturbed point. The cause is not interaction-specific.
- **Consequences.**
  - R cannot validate F7's γ blocks or any scaled-model Hessian away from
    the fit.
  - Even at the fit, R's scaled-model Hessian/vcov is itself a
    finite-difference approximation.
  - The existing γ-vcov parity test (`tests/test_interaction_scaling.py`,
    rtol 1e-4) therefore compares two finite-difference Hessians.

### R2. R mlt/tram ordinal likelihood is not a valid reference in the upper tail (reference limitation)

At the Polr upper-tail points R behaves as follows:

- **logLik.** Accurate for logit/probit (≤ 1.3e-9 per unit weight), but
  **−Inf** for cloglog where the true log-likelihood is finite. R evaluates
  the min-EV interval in probability space.
- **Score.** R's `estfun` column sums are wrong by 0.2–1.2 per unit weight
  for logit/probit, and non-finite for cloglog.
- **Hessian.** R's Hessian is within 6.5e-5 of the oracle (logit/probit).

Under protocol §4 this is "reference invalid": F1's acceptance tests must use
the independent oracle, and R parity applies only at points where R is
valid.

## Not covered

- **Out of this ticket's scope.** LogBernstein, Polynomial, Legendre and Log
  y-bases, as the ticket states.
- **Not covered here.** Truncation with SLSQP/trust-constr nonlinear-constraint
  Jacobians beyond the scaled support block. That remains #173's open item.
- **Rejected combinations.** Censored, truncated and scaled-exponential
  interactions are rejected at the model level. They were not re-run here:
  rejection tests are owned by the solver audit, and F6/#182 cover
  truncation.
- **Interaction size.** Size and order were not varied (n = 60, p = 4,
  q = 3). F7's error terms scale with F and curvature, not n per unit weight,
  and that is what was measured.

## Remediation inputs (nothing implemented)

| Item | Smallest change | Acceptance evidence to reuse |
|---|---|---|
| F1 (ordinal) | Same as #173's F1, a tail-selecting interval with a width-based narrow rule. It already covers Polr because Polr routes through `_log_diff_ndtr`. | The `polr` upper-tail records (144) and the `polr_practice` monitor (calls over gate must reach 0 for every solver), against the oracle, not R (R2) |
| F7 | Analytic interaction Hessian including the γ blocks. The closed form for normal is above; general links use ψ, ψ′ as in `_add_scaled_gamma_blocks_h`. | The `interaction` section: Hessian gate on all non-kink records, all blocks and all multipliers, against the oracle, not R (R1) |
| N1 | Drop empty `LinearConstraint` blocks for trust-constr | `Polr(K=2)` under three solvers |
