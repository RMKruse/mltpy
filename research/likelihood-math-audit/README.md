# Likelihood, derivative and constraint mathematics audit (#173)

Evidence only. No production code, defaults, tolerances or tests were changed.
Part of [Audit optimizer correctness, R parity, and performance](https://github.com/RMKruse/mltpy/issues/168),
under the gates of [the agreed protocol](https://github.com/RMKruse/mltpy/issues/172#issuecomment-6563332662).
The companion solver audit is `research/solver-correctness-audit/`.

## Answer

**Largely yes on the exercised smooth domain, with seven confirmed defects at
the domain edges.**

Wherever |h| < 30, no interval lies in the upper tail, every row has positive
weight and the declared censoring matches the data, the shift-path
likelihood, gradient, Hessian, score matrix and constraints are faithful to
the model. They agree with an independent oracle and with R mlt at the
protocol gates. Those gates are 1e-9 per unit weight on F, 1e-7/1e-6 on the
gradient and 1e-6/1e-5 on the Hessian. The coverage is:

- normal, logistic, min/max extreme value, exponential and Cauchy (Laplace
  away from its kink);
- exact, right, left, interval and left/right/two-sided truncation;
- no scale, shift, scale, and shift + scale;
- zero, ±constant and varying offsets;
- unit and nonuniform weights.

Outside that domain the implementation departs from the model. In most cases
the departure is silent:

| # | Finding | Kind | Severity / confidence |
|---|---|---|---|
| F1 | Upper-tail interval and truncation-window log-probabilities are wrong | numerical evaluation error (implementation) | **high / confirmed** |
| F2 | Clipping h to ±30 changes the objective, breaks value/gradient consistency, and makes the exact-data objective unbounded below | model + evaluation error; deviates from R | **high / confirmed** |
| F3 | Zero-weight rows are not neutral: −∞ or NaN rows abort the whole likelihood | model/contract error | medium / confirmed |
| F4 | A declared RIGHT/LEFT censoring type silently drops the rows of other patterns | data-encoding error (contract) | medium-high / confirmed |
| F5 | Scaling × truncation: the value silently ignores γ in the truncation term; the gradient, Hessian and fit crash | unsupported combination, not rejected | medium / confirmed |
| F6 | Interaction × truncation is silently ignored | unsupported combination, not rejected | medium / confirmed |
| F7 | The interaction Hessian is a fixed-step finite difference that fails the Hessian gate; it feeds the solvers and vcov | numerical evaluation error | medium / confirmed |
| F8 | Narrow-interval midpoint rule and wide-branch cancellation exceed the per-row gate (≤ 8e-9) | numerical evaluation error | low / confirmed |
| L1 | Exponential support kink: values follow R `pexp`; the in-band gradient is the feasible-side derivative by design | limitation (ADR 0005) | — |
| L2 | Laplace: nonsmooth at h = 0; R mlt 1.8.4 cannot evaluate censored or truncated Laplace | limitation / reference unavailable | — |
| L3 | A zero-width interval (lower = upper, exact NaN) has log P = −∞ and is rejected | contract question | — |

None of these explains a fitted bad optimum on the regular regression corpus.
F2 is the mechanism behind the retained #162 literal-logistic extreme point:
reported NLL −2585, independent NLL ≈ 6.6e256. F1 explains why
min-extreme-value (Cox) designs with right or two-sided truncation fail every
gate at moderately extreme θ.

## Provenance and rerun

- **Library source.** sha256 `47fbb2b7…` (sorted `src/mltpy/*.py`), identical
  to the baseline `2659daca` hash recorded by #171 and #174.
- **Evidence checkout.** `07fc9a2` plus this directory.
- **Environment.** Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS 26.6.2 on
  arm64, single-threaded (`results.json` → `provenance`). No timing claims are
  made, so BLAS details do not bear on the results.
- **R.** 4.6.1 with mlt 1.8.4, basefun 1.2.6, variables 1.1.2 and sandwich.
  These match the pinned R contract.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  PYTHONPATH=src .venv/bin/python research/likelihood-math-audit/probe.py \
  --out research/likelihood-math-audit/results.json      # ~3 min
Rscript research/likelihood-math-audit/r_parity.R \
  research/likelihood-math-audit/results.json research/likelihood-math-audit/r_results.json
.venv/bin/python research/likelihood-math-audit/analyse.py   # writes matrix.md
```

`--section <name>` reruns one section and merges it into an existing output.
The files are:

- `results.json`: raw records, with every array, parameter and error string;
- `r_results.json`: R values at the same parameters;
- `matrix.md`: the generated tables.

## Method and oracle calibration

The oracle (`oracle.py`) never imports `mltpy`.

- **Basis.** A textbook Bernstein basis and its derivative.
  - The oracle agrees with exact `fractions.Fraction` arithmetic to 3.9e-16
    for orders 1–12 at points that include both support ends.
  - The library agrees with the same rationals to 4.4e-16. That is a direct
    proof-grade check of the basis, not a comparison against itself.
- **Likelihood.**
  - h = h₀(y)·exp(0.5·x_s·γ) + x_d·β + offset, and h′ = h₀′(y)·exp(0.5·x_s·γ).
  - No clipping. Zero-weight rows are excluded, never multiplied by −∞.
  - Interval probabilities take the survival route when the lower end is ≥ 0,
    the CDF route when the whole interval is below 0, and 1 − F(a) − S(b) when
    it straddles 0. No tail suffers cancellation.
  - Truncation subtracts log P(window) with the same rules.
  - Exponential follows R `pexp`/`dexp` for censored contributions and the
    documented full-line `log f = −h` for exact rows.
- **Gradient oracles.**
  - Analytic links use the complex step; it has no cancellation.
  - Richardson central differences (h = 1e-3) are an independent second route.
    Across all records the two agree within 8.1e-12, about 10⁴ below the
    gradient gate.
  - Non-analytic links (Laplace, exponential) use Richardson only.
- **Hessian oracle.** Richardson differences of the complex-step gradient.
  - For the normal interaction model it matches a closed-form Hessian
    T′WT + D′(W/h′²)D to 9.7e-14.
  - Laplace and exponential use a coarser Richardson² oracle. Its pass margins
    are ≤ 3.3e-4 of the gate.
- **Per-row errors.** Each row is evaluated alone through the library, so
  cancellation in the sum cannot hide a row error.
- **Case matrix.** 560 records cover:
  - 7 links × 7 censoring/truncation types × 4 rotated designs, at a smooth
    start, a seeded perturbation and a "tail" point (θ_b × 4, |h| up to about
    7);
  - every (design, offset), (design, weights), (offset, weights) and
    (censoring, design) pair.
  - Scaling × truncation is excluded from the matrix and tested in T5.
  - The exponential link has no tail point; the support kink is tested in T6.
- **R same-parameter parity (`r_parity.R`).** 54 cases with varying offset and
  nonuniform weights:
  - 6 links × {exact, right, left, interval, left-truncated} × {shift,
    shift + scale};
  - `mlt(..., dofit = FALSE)`, `logLik(fit, parm, w)` and
    `colSums(estfun(fit, parm, w))`.
- **The parameter map** is checked before any comparison.
  - R trafo equals the oracle h at the exact rows to ≤ 5e-15.
  - This verifies h = h₀·exp(0.5·x_s·γ) + x·β with a **+** shift sign in
    `mlt::ctm`; the offset enters only the likelihood.
  - The tram/Polr β negation is a separate wrapper convention and is not
    exercised here.

## What is verified correct

| Claim | Status | Evidence |
|---|---|---|
| Bernstein values and y-derivatives, ascending degree | numerical, exact-rational oracle | 4.4e-16, orders 1–12 |
| `DistOps` logpdf/logcdf/logsf, `_neg_score`, `_d2_logpdf` | closed forms derived; numerical | ≤ 3.6e-15 on [−29.5, 29.5]; score ≤ 3e-16 relative; curvature consistent to finite-difference accuracy |
| Same-parameter F and per-row values | numerical | all smooth records pass except F1 (6 min-EV records); max F error elsewhere 7.5e-13 |
| Analytical gradient (θ_b, β and the scaled γ chain, offsets, weights, truncation) | numerical | all smooth records pass; max ratio 8.7e-6 (min-EV interval near the F1 threshold), ≤ 2e-7 for the other analytic links, ≤ 1.2e-5 with the Richardson oracle (exponential/Laplace) |
| Analytical shift-path Hessian, including the scaled γ blocks, censored 2×2 endpoint blocks and truncation | numerical | all smooth records pass; max ratio 1.3e-5 (analytic links), 3.3e-4 (Richardson² oracle); Laplace near the kink is inconclusive |
| `score_matrix` column sums = −gradient | numerical | 1.4e-15 wherever the gradient is valid |
| R parity of logLik and score at the same parameters | numerical, external | 49/54 evaluable: F ≤ 1e-14 per unit weight; gradient ≤ 1.1e-15 (Python vs R) and ≤ 1.2e-12 (oracle vs R); 5 censored/truncated Laplace cases raise in R |
| Monotonicity: D θ_b ≥ 0 ⇒ h₀ is non-decreasing | **proof** | h₀′ = order/(b−a)·Σ_k Δθ_k B_k^{order−1} with B ≥ 0. Sufficient, not necessary; the same cone as basefun `ui = "increasing"` |
| Exponential support rule g_i = h(a ∣ x_i) = min_y h(y ∣ x_i) | **proof** | h₀(a) = θ_b[0] (endpoint interpolation), h₀ is non-decreasing and f_i > 0. Enforced at training rows only (ADR 0005) |
| Constraint builders: monotone rows, pins, support rows (−offset rhs; no covariates ⇒ max(−offset)), scaled nonlinear g/J/Σv∇²g | numerical | exact equality with the independent reconstruction; J against the complex step at 1.1e-16; Hessian action within gate |
| Interaction: the vec_C(Θ) row-major index j·q+k and (D⊗I_q) monotonicity | numerical + proof | tensor matches to 0.0. The x-basis whitelist holds: OneHot is a full one-hot and Ordinal a cutpoint one-hot, both non-negative partitions of unity, so the column-wise cone suffices |
| Interaction exact likelihood and analytic gradient | numerical | F 2.2e-16; gradient ratio ≤ 3.6e-10 |
| Likelihood-level weight validation (negative, NaN, all-zero) | contract | `ValueError` with a clear message |

The five regression seeds, at the mathematics level:

- **#160.** The offset enters the support rows as −offset; reconstructed
  exactly.
- **#161/#162.** The corrected censoring convention (`censored = ~event`) is
  the mask the oracle uses. The #162 clipping question is answered separately
  by F2, without reviving the rejected diagnosis.
- **#163.** Interval kink weights follow the documented feasible-side
  convention (L1).
- **#165.** A start/solver issue, owned by the solver audit.

## Findings

Every reproduction is a key in `results.json` (`targeted`, `interval`,
`cases`). Line numbers refer to the baseline source.

### F1. Upper-tail interval and truncation probabilities (high, confirmed)

**Mechanism.**

- `_log_diff_ndtr` (`likelihood.py:427`) chooses the midpoint rule
  f(mid)·(b − a) whenever log F(a) − log F(b) ≥ −1e-6
  (`_LOG_DIFF_NDTR_NARROW_THRESHOLD`, `:419`, selector at `:511`).
- That ratio tests F(a)/F(b) ≈ 1, which holds for *any* interval whose lower
  end has S(a) < 1e-6, however wide the interval is.
- The narrow branch then integrates a wide interval with a single midpoint
  value.
- The narrow branch takes over at:

  | Link | Threshold on a |
  |---|---|
  | min-EV (Cox) | 2.63 |
  | normal | 4.75 |
  | Laplace | 13.1 |
  | logistic, max-EV | 13.8 |

- The lower tail is unaffected.

**Measured errors.**

| Interval | Library | Truth | Error |
|---|---|---|---|
| normal (5, 10] | −27.43 | −15.065 | 12.4 nats |
| normal (12, 22] | | | 67.7 nats |
| min-EV (12, 22] | | | 2.4e7 nats |
| logistic, max-EV, Laplace, width 0.1 at a ≈ 12 | | | 4e-4 |

- Mirror check: the reflected normal interval (−10, −5] is exact (`T1`).
- In the case matrix, min-EV with right or two-sided truncation at the tail
  point fails every gate: F error up to 2.7 per unit weight, gradient ratio
  1e6. The censored rows there are intervals (y, t_u] with h(y) > 2.63.

**Callers affected.** Every both-finite interval or truncation window: the
interval NLL, gradient, Hessian, `score_matrix`, `intercept_score`, the
truncation correction and the Mills weights from `_pair_density_weights`. Polr
interval rows with a cloglog/min-EV link are also exposed whenever a cutpoint
exceeds 2.63; that path was not run here.

**Tests and fixtures.** `test_likelihood.py`, `test_gradient_verification.py`,
`test_exponential_interval_support.py` and `test_model.py` exercise
`_log_diff_ndtr`. None has a wide upper-tail interval.

**Smallest scope.** Evaluate the upper half-line through the survival
function, log S(a) + log1mexp(log S(b) − log S(a)), mirroring the lower-tail
route. Select the narrow rule on the width (or on the relative difference in
the chosen tail), not on the CDF ratio. The exponential `pexp` override stays.

**Acceptance test.** Grid comparison against quadrature and the tail-selecting
oracle for every link (`interval` section): every cell within 1e-9. Add the
min-EV truncated tail cases to the gradient verification.

### F2. Clipping at ±_H_CLIP = 30 (high, confirmed)

**Mechanism.**

- h is clipped before every distribution call (`:391`; clip sites at
  `:707, :1225, :1760, :2091, :2429, :2823, :2883, :3503, :3814`).
- The chain rule still multiplies the score at the *clipped* h by the
  *unclipped* ∂h/∂θ (`:1771`).

**Measured consequences.**

1. **Value.** One exact normal row at h = 40.5 gives NLL 450.92 against the
   model's 821.04. A right-censored row gives 454.32 against 824.75 (`T2a`,
   `T2b`). R mlt returns **821.043939**, so R does not clip:

   ```r
   -logLik(mlt(ctm(Bernstein_basis(numeric_var("y", support = c(0, 1)),
     order = 1, ui = "increasing"), todistr = "Normal"),
     data = data.frame(y = .5), dofit = FALSE), parm = c(40, 41))
   ```

2. **Value/gradient consistency.** At h = 40.5 the library gradient is
   [16, 14]. The derivative of its own value is [1, −1], and the model
   gradient is [20.25, 19.25]. The gradient is neither.
3. **Unbounded below.** log h′ is unbounded while log f(clip(h)) is floored,
   so along a feasible monotone ray θ = c·θ₀ the clipped exact-data objective
   decreases without bound.
   - Logistic, 50 rows (`T2d`): library NLL 1113 → 971 → 510 → 49.7 for
     c = 1e2 … 1e12, while the true NLL grows to 4.4e13.
   - R grows too: 491 at c = 1e2 and 5.2e8 at c = 1e8 on its own 5-row
     design.
   - Normal is unbounded only for c ≈ e^450, and min-EV not practically.
   - This is the mechanism behind the #162 literal logistic extreme point. The
     hypothesis that a solver followed this direction there is plausible but
     was not traced step by step.
4. **Infeasible points with finite probability.** An interval with both ends
   above 30 collapses to zero width and returns −∞, raised as
   `InfeasibleParameterError`. The true NLL is 616.98 (`T2c`).

**Not observed.** No accepted solution in the regular corpus has |h| ≥ 30.

**Classification.** Model correctness and evaluation consistency both fail
outside |h| < 30.

**Smallest scope.** Remove the clip, or apply it only where it is exact. All
`DistOps` closed forms are already stable on the whole line (`log_ndtr`,
`log_expit`, `−exp(h)`) except where overflow is genuine. CLAUDE.md lists
clipping as a numerical invariant, so changing it is a policy decision, not a
bug fix.

**Acceptance tests.** Same-parameter R parity at |h| ∈ {30, 40, 100} for every
link. A value/gradient finite-difference check beyond 30. The logistic ray
must increase monotonically.

### F3. Zero-weight rows are not neutral (medium, confirmed)

**Mechanism.** The kernels form `np.dot(weights, ℓ)` (for example `:1766`,
`:1982`, `:1274`). A weight-0 row with log P = −∞ or h′ = 0 gives
0·(−∞) = NaN, and the whole likelihood raises `InfeasibleParameterError`
(`T3`).

**Expected under the protocol.** Contribution 0. The oracle value excluding
the row is F = 2.6546.

**Smallest scope.** Drop or mask the w = 0 rows once, at validation, for the
value, gradient, Hessian and score. Mask also in `score_matrix`, so rows stay
aligned.

**Acceptance test.** Adding any zero-weight row (including an impossible one)
leaves F, the gradient and the Hessian unchanged.

### F4. Declared censoring type silently drops rows (medium-high, confirmed)

**Mechanism.**

- The `RIGHT` kernels score `is_exact_mask ∪ is_right_censored_mask` only
  (`:1834`, and likewise the score/Hessian paths `:2148`, `:2490`, `:3849`).
- `LEFT` scores exact ∪ left (`:1896` and siblings).
- `NONE` reads `y.exact` and raises NaN on censored rows.
- `model.fit` passes the user's `censoring` through (`model.py:878`) without
  checking it against the data.

**Measured (`T4`).** A design with 22 exact, 3 right, 1 left and 4 interval
rows:

| Declared | NLL | Rows scored |
|---|---|---|
| INTERVAL | 32.437 | all rows |
| RIGHT | 24.350 | exact + right only, matching the oracle exactly |
| LEFT | 23.223 | exact + left only |

`fit(censoring=RIGHT)` completes without any warning.

**Smallest scope.** Validate the pattern against the declared type with a
`ValueError`, or route every censored design through the general INTERVAL
kernel, which already handles all patterns. The choice is a contract decision.

**Acceptance test.** Mixed-pattern data under each declared type either
raises or equals the INTERVAL value.

### F5. Scaling × truncation (medium, confirmed)

**Mechanism.** `_build_truncation_context` uses `_split_theta` and h₀ without
exp(0.5·x_s·γ) (`:1204`, `:1225`).

**Measured (`T5`).**

- The value path silently returns 24.2117 where the oracle gives 24.1863. That
  equals the "truncation evaluated at γ = 0" hypothesis to 5e-15.
- The gradient path (`:3170`), Hessian (`:3474`) and score paths add a
  (p+q)-vector to a (p+q+q_s)-vector and raise a raw NumPy broadcast
  `ValueError`. `fit` therefore fails with that message.

**Smallest scope.** Reject explicitly (`NotImplementedError` at the likelihood
and in `optimize`), or extend the truncation context with the γ chain, which
is the same algebra as `_add_scaled_gamma_blocks_h_interval`.

**Acceptance test.** Either a clean rejection, or oracle parity of the value,
gradient and Hessian.

### F6. Interaction × truncation silently ignored (medium, confirmed)

**Mechanism.** The interaction guard rejects only `n_censored > 0`
(`optimizer.py:1003`). The interaction likelihood reads `y.exact` only.

**Measured (`T10`).** With and without `trunc_lower = 0.9`: identical NLL
(57.1242) and identical fitted θ.

**Smallest scope.** Extend the guard and the likelihood dispatch to reject
truncation on `InteractionBasis`.

**Acceptance test.** Truncated input raises.

### F7. Interaction Hessian is a fixed-step finite difference (medium, confirmed)

**Mechanism.** `_hessian_interaction_fd` (`:3301`) uses 4-point differences of
the raw NLL with an absolute step of 1e-5. Its cancellation error is about
ε·|NLL|/h², which grows with translation and weight scale. This is the `hess`
passed to the interaction solvers (`optimizer.py:1532`) and the source of
interaction `vcov`.

**Measured.** Against the calibrated oracle it fails the Hessian gate in 5 of
6 configurations: errors 1.6–2.2e-6 in F units, ratio up to 1.95.

**Smallest scope.** An analytic Hessian. For exact data,
H = T′ diag(−w·ψ′) T + D′ diag(w/h′²) D, plus the γ blocks reusing
`_add_scaled_gamma_blocks_h`. The gradient is already analytic.

**Acceptance test.** Hessian gate on the interaction oracle at weight
multipliers 1, 1e4 and 1e8.

### F8. Narrow-branch accuracy (low, confirmed)

- The midpoint rule has relative error about w²·|f″/f|/24: 8.0e-9 at normal
  a = 4.5, w = 1e-4 (`T8`).
- Near the switch in the deep lower tail, the wide branch loses
  ε·|log F|/|ratio|: 2.7e-9 at a = −11.75.
- Both exceed the 1e-9 per-row gate, but they are immaterial to optimization.
- **Scope.** Folds into the F1 rework, using a higher-order narrow rule.

### Limitations and open contract questions

- **L1. Exponential kink (`T6`).**
  - Values equal `pexp` semantics for h_l from −1e-3 to 1e-3.
  - For h_l in [−1e-7, 0) the gradient is the feasible-side one-sided
    derivative (1.157), while the value's left derivative is 0. This is the
    documented `_EXPON_SUPPORT_TOL` convention.
  - Evaluation consistency therefore holds only on the feasible side.
    Stationarity at an active support row must use one-sided derivatives,
    which the solver audit's checker does.
  - A left-censored exponential row with h < 0 raises via NaN rather than −∞.
    The outcome is the same error, so this is cosmetic.
- **L2. Laplace.**
  - Values and gradients pass away from h = 0.
  - ψ′ = 0 is used almost everywhere, and the score at h = 0 is the
    subgradient element sign(0) = 0.
  - 12 Hessian records whose finite-difference reach crosses the kink are
    inconclusive, not failures.
  - R mlt 1.8.4 raises "replacement has length zero" for right, interval and
    truncated Laplace, so no R reference exists for those 5 cases.
- **L3. Zero-width intervals.** log P = −∞, so they are rejected. Whether
  lower = upper with exact NaN should be read as an exact observation is a
  contract question; R's convention was not established here.
- **Not covered.**
  - LogBernstein, Polynomial, Legendre and Log y-bases.
  - The Polr/ordinal path (only flagged under F1).
  - Interaction × scaling derivatives, and categorical/OneHot interaction
    likelihoods (only the partition property was checked).
  - Truncation with SLSQP/trust-constr NonlinearConstraint Jacobians beyond the
    scaled support block.
  - Dataset seeds 1 and 2 were used for designs, not as a data-sensitivity
    study.

## Remediation scope summary (for the remediation plan; nothing implemented)

| Finding | Smallest change | Decision needed? |
|---|---|---|
| F1, F8 | Tail-selecting interval log-probability with a width-based narrow rule | no; pure numerics |
| F2 | Remove or replace the ±30 clip | **yes**: CLAUDE.md invariant, R parity, overflow policy |
| F3 | Mask zero-weight rows | small contract confirmation |
| F4 | Validate the declared censoring, or route mixed patterns to INTERVAL | **yes**: API contract |
| F5, F6 | Explicit rejection (or implement γ-aware truncation) | **yes**: support scope |
| F7 | Analytic interaction Hessian | no |
| L3 | Zero-width interval semantics | **yes**: contract |
