# Structure of the degenerate support MLE (#225)

Numerical facts for
[Can the degenerate support MLE of the nonzero-offset exponential interval designs be accepted?](https://github.com/RMKruse/mltpy/issues/225).
Facts only: nothing here proposes or decides an acceptance rule. **No production
code, test, default or tolerance was changed.** Full tables are in
[`summary.md`](summary.md); raw results are in the JSON files listed under Files.

## Setting (checked, not assumed)

- Designs: `coverage_interval_shift_{False,True}_offset_{-0.2,+0.2}` from
  `research/optimizer-regressions/probe.py`. Each has n = 150 interval rows,
  Bernstein order 4, one scaling column (`q_s = 1`, so γ is a scalar) and a
  constant offset c.
- Rows and normalisation are those of the ported checker. G is the feasible-side
  oracle gradient on the F = mean-NLL scale, from
  `exp-offset-remeasure/diagnose.py`.
- Points: the 56 #212 fits at F = 1.609487056763, plus one reconstructed vertex per
  design. The vertex is θ₀ = −c, β = γ = 0, with θ₁…θ₄ from Newton on the
  convex sub-problem: 2–3 steps, reduced gradient ≤ 5e-16, and F = 1.609487056762641.
  - θ₁ = θ₂ at every point, so the active rows are the 150 support rows and the
    monotonicity row θ₂ − θ₁ ≥ 0, at every τ ∈ {1e-8, 1e-7, 1e-6}.
  - There are no equality rows or pins.
- The analytic feasible-side objective in `common.py::Smooth` was checked three ways:
  - against the oracle: F to 2e-16 and gradient to 1e-15;
  - its Hessian against Richardson differences of the complex-step oracle
    gradient, to 7.9e-12;
  - its Hessian against the library `hessian`, to 1e-15.
- Background claim (i) holds numerically (`claims.py`).
  - The pexp interval term equals max(φ(H_hi), H_lo + φ(H_hi − H_lo)) to 6e-17
    against the oracle's `log_interval`, on 71 pairs, 15 of them with H_lo < 0.
  - The (θ_b, β) Hessian at fixed γ is PSD at 800 random feasible points: the
    smallest eigenvalue/largest eigenvalue ratio is ≥ −2.9e-16.
- On the feasible set every H_lo ≥ 0, so F equals the smooth formula there.
- Structural observations at the vertex:
  - ∂F/∂θ₀ = 1.000000. A common shift of h costs exactly 1 per row for the
    exponential base.
  - ∂F/∂β = 0.446358 = mean(x_d), and ∇²F has an exact zero eigenvalue along β.
  - ∂F/∂γ = −0.120715 (c = −0.2) and −0.133319 (c = +0.2).

## Fact 1: MFCQ holds at every point and every τ

The LP is max t subject to J_act d ≥ t·1 and −1 ≤ d ≤ 1, on the normalised rows.
It uses HiGHS with feasibility tolerances 1e-10.

| design | t* (every point, every τ) | rank / active rows |
|---|---|---|
| shift False, c = −0.2 | 0.8218 | 3 / 151 |
| shift False, c = +0.2 | 1.0000 | 3 / 151 |
| shift True, c = −0.2 | 0.8475 | 4 / 151 |
| shift True, c = +0.2 | 1.0000 | 4 / 151 |

- Claim (ii) holds. Take d_θ_j = j + 1 and d_β = d_γ = 0:
  - on the raw rows, every support row and every monotonicity row has derivative
    exactly 1;
  - on the normalised rows with ‖d‖∞ = 1, the smallest row derivative is 0.100
    (0.0946 for shift True, c = −0.2).
- The singular values of J_act are, for example, [11.39, 1.03, 0.707, 0, 0, 0], so
  the rank gap is sharp.

## Fact 2: the multiplier set is a bounded polytope with a strictly positive member

Λ = {μ ≥ 0 : ‖G − J_actᵀμ‖∞ ≤ ε}. ε is 2r* (at least 1e-9) for the tight set and
1e-6, the stationarity gate, for the gate set. r* is the LP minimum of the residual.
Every LP multiplier was rechecked afterwards.

| design | r* | Σμ (tight) | max over Λ of min μ_i | dimension |
|---|---|---|---|---|
| shift False, c = −0.2 | < 1e-10 (auglag, vertex); ≤ 9.1e-8 (others) | [1.1244, 1.2306] | 3.42e-3 | 151 − 3 = 148 |
| shift False, c = +0.2 | < 1e-10; ≤ 4.1e-7 | 1.0036 (fixed) | 2.30e-3 | 148 |
| shift True, c = −0.2 | < 1e-10; ≤ 2.7e-7 | [1.5707, 1.6752] | 3.65e-3 | 151 − 4 = 147 |
| shift True, c = +0.2 | < 1e-10; ≤ 3.7e-7 | 1.4500 (fixed) | 3.11e-3 | 147 |

- **Bounded.** The max of Σμ is finite at both ε, as MFCQ implies. Σμ is a single
  value for c = +0.2 because the anchor normalisation makes it a combination of the
  stationarity equations.
- **Dimension.** It is the number of active rows minus rank(J_act), because a
  strictly positive μ exists.
- **Per row, at the vertex:**
  - the monotonicity multiplier is fixed at 0.0036488 (= 2·∂F/∂θ₂);
  - every support multiplier has min μ_i = 0;
  - the max μ_i ranges over [0.15, 1.49].
- **Spanning.** Some μ ∈ Λ is positive on all 150 support rows, and those rows
  have full rank on the (θ₀, γ) block (2) or the (θ₀, β, γ) block (3).
  - Each vertex multiplier that minimises or maximises Σμ is positive on exactly
    1 + 2 rows (no shift) or 1 + 3 rows (shift).
  - Those rows' block gradients have full rank 2 or 3, so they span the block.
- The 56 solver points give the same numbers to 4 digits (`summary.md`).

## Fact 3: the second-order sufficient condition holds

- **The critical cone is a subspace.** Every active row has λ_i > 0 in the max-min
  multiplier, so C = null(J_act).
  - dim C = 3, and C = {d : d_θ₀ = d_β = d_γ = 0, d_θ₁ = d_θ₂}: directions in
    θ₁…θ₄ only.
  - The basis has |components| ≤ 1e-14 on θ₀, β and γ.
- **The curvature term drops out on C.** The support-row Hessians live only in
  the (θ₀, γ) and (γ, γ) entries. On C the term Zᵀ(Σμᵢ∇²gᵢ)Z is therefore exactly
  0.0 for each of the three multipliers tested (max-min, max-Σ vertex, min-Σ
  vertex).
- **Restricted Hessian.**
  - The eigenvalues of Zᵀ∇²L Z = Zᵀ∇²F Z are [0.120721, 0.254283, 0.664627] on
    all four designs, by offset translation invariance.
  - The smallest eigenvalue across the 56 fits is 0.120720–0.120721.
- **Positive only on C.** In the full space, ∇²F has a negative eigenvalue
  (−8.7e-4 for c = −0.2, −1.4e-3 for c = +0.2), and ∇²L has one in [−0.42, −0.24].
- **Verdict.** With a strictly positive KKT multiplier and Zᵀ∇²L Z ≻ 0 on
  C(x*, λ*), the vertex is a strict local minimiser (Nocedal & Wright, 2nd ed.,
  Thm 12.6; no constraint qualification is needed there). This is established at
  the reconstructed vertices, which are exact to roundoff.

## Fact 4: γ profile: no γ beats γ = 0, and v is kinked there

Setup:

- At fixed γ the slice problem in (θ_b, β) is convex with linear rows (claim (i)).
- 203 values of γ were solved per design: 121 on [−6, 6], 81 on [−0.2, 0.2],
  ±{1e-5, 1e-4, 1e-3, 1e-2} and 0.
- Each slice was solved by SLSQP in increment coordinates from three starts: the
  package start lifted to feasibility, continuation, and random with seed 225.
- Each slice was confirmed by a BVLS KKT refit, which proves a global slice minimum
  for a convex program, with no rank condition.

| design | min over γ ≠ 0 of v − v(0) | v(−1), v(+1) minus v(0) | slope right: DQ(1e-5) / LP | slope left: DQ / LP |
|---|---|---|---|---|
| shift False, c = −0.2 | 1.16e-6 (at γ = +1e-5) | 0.615, 0.514 | +0.11582 / +0.11582 | −0.32096 / −0.32095 |
| shift False, c = +0.2 | 6.69e-7 | 0.355, 0.077 | +0.06692 / +0.06692 | −0.36985 / −0.36985 |
| shift True, c = −0.2 | 1.14e-6 | 0.564, 0.371 | +0.11445 / +0.11445 | −0.31777 / −0.31776 |
| shift True, c = +0.2 | 6.37e-7 | 0.323, 0.062 | +0.06373 / +0.06373 | −0.36848 / −0.36848 |

- **No γ in the grid gives F below 1.609487056763.**
  - v(0) − F_best = −3.6e-13.
  - v is strictly increasing in |γ| on each side across the whole grid.
- **The profile is kinked, not smooth, at 0.** The one-sided slopes have opposite
  signs, and both are nonzero.
  - The LP column uses the convex parametric formula v′(0±) = max/min over the
    slice multiplier set of ∂_γL (Bonnans & Shapiro 2000, Thm 4.24).
  - It agrees with the difference quotients to ≤ 3e-6.
- **Active support rows.** All 150 are active at γ = 0. The slice optimum has only
  1–4 active support rows at every γ ≠ 0.
- **Quality of the slice solutions.**
  - Every slice has at least one start that is KKT-confirmed: relative
    stationarity ≤ 1e-6, normalised primal violation ≤ 1e-8.
  - The worst best-start relative stationarity is 1.4e-6, at γ = −6 (shift True,
    c = −0.2).
  - The spread across confirmed starts is ≤ 2.4e-9.
  - F_s agrees with the original oracle to ≤ 5.3e-11.

## Fact 5: rank-inconclusive is not universal, but it is exactly the constant-offset class

Setup:

- 133 scaled exponential fits went through the public API:
  `ConditionalTransformationModel(...).fit(y, X, offset=)` with package defaults
  except `random_state=0`.
- The sources were the probe designs, designs built with the scaled exponential
  test helpers, the convergence-reporting fixtures fitted for real, and a labelled
  variation family. The variation family is the coverage design over seeds 0–2,
  grid quantiles {0.5, 0.8, 0.95}, and offsets −0.2, +0.2, varying (sd 0.1), or 0
  with a shift.
- The gate's own rows were captured by wrapping `_verify_point`.

| class | fits | converged | gate verdict | active support rows | rank / columns (τ = 1e-7) |
|---|---|---|---|---|---|
| A. linear single row θ₀ ≥ 0 (zero offset, no shift) | 45 | 45 | verified | 0–1 of 1 | full |
| B. nonlinear rows, varying offset | 26 | 26 | verified | 1–3 of n | full |
| C. nonlinear rows, constant nonzero offset | 45 | 0 | inconclusive (rank) | all n (150–1000) | 2–5 / n + 0–1 |
| D. nonlinear rows, zero offset plus shift | 17 | 0 | inconclusive (rank) | all n (80–2000) | 2–5 / n + 0–2 |

- **Not every scaled exponential fit with covariates is rank-inconclusive.** In
  this corpus, though, every nonlinear-row fit with a constant offset (classes C
  and D, 62 of 62) ends with all n support rows active and `converged=False`. That
  includes exact-data designs: the R fixture with offset ±0.3, R-fixture
  shift blocks, and the n = 1000/2000 reporting designs.
- **Every varying-offset fit verifies** (26 of 26), with 1–3 active support rows.
- **Structure of the 62 all-active fits.** This uses library gradient and Hessian,
  validated against the analytic ones above on the coverage designs, at τ = 1e-7:
  - MFCQ t* ∈ [0.097, 1.0];
  - r* < 1e-10;
  - a strictly positive multiplier exists (max-min μ ≥ 3.6e-5);
  - the restricted Lagrangian Hessian has min eigenvalue ∈ [1.4e-4, 0.51] on
    C = null(J_act), with dim C between 3 and 6.
- **Class C** sits at θ₀ = −c and β = γ = 0, within 1e-16. Its C has no θ₀, β or γ
  component.
- **Class D** sits at θ₀ = 0 and β = 0 with γ ≠ 0 (|γ| between 0.34 and 0.91).
  There the support rows do not depend on γ, so C contains the γ direction.

## Not established

- **Global optimality beyond the grid.** The profile was evaluated only on
  γ ∈ [−6, 6] at the grid points (step 0.1, or 0.005 near 0). Between grid points
  and outside the range it is not proven, although it is monotone on the grid.
- **Breadth γ profiles.** Fact 4 covers only the four coverage designs. The breadth
  fits have local facts only.
- **No objective-gap or distance bound.** None is derived from the floating-point
  residuals, the same limitation as ADR 0009. SOSC and the slice KKT certificates
  are numerical, at the tolerances stated.
- **No independent oracle for the breadth structure.** The class C and D structure
  numbers use library derivatives. The independent oracle was not applied to the
  exact-row classes.
- **Gate residuals not recorded.** The library gate returns at τ = 1e-8 on rank
  before it computes residuals, so those gate residuals are not recorded for the
  breadth fits.
- **Other settings untested.** There was no R comparison, and no run with
  `random_state="auto"`.

## Provenance

- Checkout `b59af59` on `v0.6.0`. `src/` and `tests/` are clean and unchanged since
  #212's `2cecbac`.
- Library source sha256 `0de06e114f3290c661afc5f9c1325119437826cd513755e8d8cf2b684f6ab4e3`,
  the same as #212.
- Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS 26.6.2 arm64, all BLAS/OMP
  threads 1.
- Seeds: 225 for the γ-profile random starts and the PSD check; `random_state=0`
  for the breadth fits. The #212 points come from
  `research/exp-offset-remeasure/results.json`.
- LPs use HiGHS through `scipy.optimize.linprog`, with primal/dual feasibility
  tolerances of 1e-10.

## Rerun

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
D=research/degenerate-support-mle/structure
PYTHONPATH=src .venv/bin/python $D/kkt_structure.py   # facts 1-3, ~6 s
PYTHONPATH=src .venv/bin/python $D/gamma_profile.py   # fact 4, ~10 s (needs kkt_structure.json)
PYTHONPATH=src .venv/bin/python $D/claims.py          # claims (i), (ii)
PYTHONPATH=src .venv/bin/python $D/breadth.py         # fact 5, ~50 s
.venv/bin/python $D/summarise.py > $D/summary.md
```

## Files

| file | content |
|---|---|
| `common.py` | Shared machinery: designs, the analytic feasible-side F/∇F/∇²F, support-row Hessians, LP helper. |
| `kkt_structure.py` → `kkt_structure.json` | Facts 1–3 for the 4 reconstructed vertices and the 56 #212 points. |
| `gamma_profile.py` → `gamma_profile.json` | Fact 4: 4 designs × 203 slices × 3 starts. |
| `breadth.py` → `breadth.json` | Fact 5: 133 public-API fits, plus the structure of the 62 all-active fits. |
| `claims.py` → `claims.json` | Background claims (i) and (ii). |
| `summarise.py` → `summary.md` | All tables. |
