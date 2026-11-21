# R reference for the degenerate support MLE of the nonzero-offset exponential interval designs (#225)

Facts gathered for
[Can the degenerate support MLE of the nonzero-offset exponential interval designs be accepted?](https://github.com/RMKruse/mltpy/issues/225).
This is the first R comparison for these designs; `research/exp-offset-remeasure/` had none.
**No file in `src/` or `tests/` was changed or used.** The scripts only read mltpy's public
likelihood functions and the optimiser entry points that `research/exp-offset-remeasure/run.py`
already uses.

## Answers

- **Fact 4: the likelihoods agree.** R `mlt`'s own `loglik` and `scorei` on the unfitted
  `ctm` were compared with mltpy's NLL, gradient and `score_matrix` at six points per design:
  - the points are mltpy's fit, the package start, three strictly feasible points with nonzero
    β and γ, and one point whose 30 lowest-bin rows straddle the support (h_l < 0 < h_u);
  - logLik agrees to ≤ 4.3e-13 absolute (≤ 1.8e-15 relative), the gradient to ≤ 8.7e-13 and
    the per-row scores to ≤ 9.4e-13;
  - so the parametrisation matches: coefficient order, shift sign, `exp(0.5·x_s·γ)`, the
    unscaled offset, and the interval and open-row conventions.
- **Fact 2: R reaches the same point, and nothing lower was found.** The explicit-constraint
  `alabama::auglag` was run on mlt's likelihood, with the 150 nonlinear support rows and
  `D θ_b ≥ 0` as `hin`, from 15 starts per design (60 runs).
  - **Every run** ends at the vertex: |θ₀ + offset| ≤ 2.0e-9, |β| ≤ 5.8e-10 and |γ| ≤ 9.2e-9.
  - **F** ends 1.9e-11 to 1.9e-8 above F\* on three designs. On `shift_False_offset_+0.2`
    it ends 4.3e-8 to 8.7e-8 above, because the `Bs2 = Bs3` monotonicity row is still open by
    2e-5 to 5e-5.
  - **Polished on the face** θ₀ = −offset, β = γ = 0, with R's `mlt(fixed = Bs1 = −offset)`
    and then Newton: F\* = 1.60948705676264, and θ equals mltpy's fit to ≤ 8.9e-12.
  - **No lower point:** no run and none of 8000 random feasible points per design around F\*
    (radius 1e-6 to 0.1) is below F\*.
  - **KKT at F\*:** 151 active rows (all 150 support rows plus `Bs2 ≤ Bs3`), of rank 3
    (shift False) or 4 (shift True). Non-negative multipliers exist, and the NNLS stationarity
    residual is ≤ 5.7e-14.
- **Fact 3: R's own `mlt()` diverges, as ADR 0005 records.** With no support rule, it
  converges (code 0, no warning) to F = 1.5625, 1.5872, 1.5595 and 1.5866, which is 0.022 to
  0.050 below F\*.
  - 124 to 149 of the 150 support rows end negative, the lowest at −0.27.
  - Started from mltpy's package start, `mlt()` returns that start unchanged (F = 1.6814) on
    both offset −0.2 designs, again reporting code 0.

## Designs and data

The four designs come from `research/optimizer-regressions/probe.py` (`cases()`), the same data
as #212. The design-data hash in run.py's convention is `0cde4b87…75343`, and
`export_designs.py` asserts it.

| design | rows | lowest bin (0, q₀.₂] | open (q₀.₈, ∞) | q_d | offset | f64 sha256 | csv sha256 |
|---|---|---|---|---|---|---|---|
| `shift_False_offset_-0.2` | 150 | 30 | 30 | 0 | −0.2 | `5c109d76…3da8a4` | `c0c49423…c9fa25` |
| `shift_False_offset_+0.2` | 150 | 30 | 30 | 0 | +0.2 | `803017a4…99aed8` | `2fa25993…e309aa` |
| `shift_True_offset_-0.2` | 150 | 30 | 30 | 1 | −0.2 | `67569e86…3bc5e` | `1fb519b1…a7e5c` |
| `shift_True_offset_+0.2` | 150 | 30 | 30 | 1 | +0.2 | `fe2457b7…d9cc` | `69274e0d…71d23` |

The full hashes are in `data/mltpy_side.json` (`designs[].f64_sha256`, `csv_sha256`).

- **Files.** The data are in `data/<design>.f64`, little-endian float64, column-major, with the
  columns `lower, upper, [xd,] xs, offset`. R reads them with `readBin`.
- **CSV.** `data/<design>.csv` is a readable copy. R's `read.csv` parses it up to 4.4e-16 away
  from the exact doubles (R's `strtod` on arm64), so the fits never use it.
- **R model.**
  - Basis: `Bernstein_basis(numeric_var("y", support = c(0, 1.01·q₀.₈), bounds = c(0, Inf)), order = 4, ui = "increasing")`.
  - Model: `ctm(…, shifting = ~ xd, scaling = ~ xs, todistr = "Exponential")`; the shift-free
    designs have no `shifting`.
  - Response: `Surv(lower, upper, type = "interval2")`. mlt keeps `cleft = 0` finite, so the
    lowest-bin rows are interval rows evaluated at the basis at 0.
  - Offset: `mlt(…, offset = off, dofit = FALSE)`.
  - Coefficients: `Bs1(y)…Bs5(y), [sft_xd,] scl_xs`, which is `[θ_b | β | γ]`.

## Fact 4 — likelihood cross-check (R − mltpy)

| design | max \|ΔlogLik\| | max rel | max \|Δgrad\| | max \|Δscorei\| | lowest-bin h_l = 0 at mltpy's fit |
|---|---|---|---|---|---|
| `shift_False_offset_-0.2` | 2.3e-13 | 7.9e-16 | 8.5e-14 | 2.5e-14 | 30 of 30 (exactly 0) |
| `shift_False_offset_+0.2` | 4.3e-13 | 1.8e-15 | 8.5e-14 | 2.2e-14 | 30 of 30 |
| `shift_True_offset_-0.2` | 2.3e-13 | 7.9e-16 | 6.8e-13 | 7.6e-13 | 30 of 30 |
| `shift_True_offset_+0.2` | 2.0e-13 | 8.2e-16 | 8.7e-13 | 9.4e-13 | 30 of 30 |

- **Six points per design.** The maxima are over mltpy's fit, the package start,
  `feasible_1–3` (support slack 0.18 to 0.50; β ∈ [−1, 1], γ ∈ [−0.6, 0.6]; NumPy seed 225) and
  `straddle_lowest_bin` (mltpy's fit with θ₀ − 0.05).
- **At mltpy's fit** R's logLik is −241.423058514396 on all four designs, which is
  F = 1.60948705676264. The same value comes from R at the exact vertex built from mltpy's
  increments.
- **A third opinion,** the hand-written `pexp` likelihood in `fit_reference.R`, agrees with both.
- **mlt's score at the kink.** It uses `dexp`, so its lower-endpoint weight is 0 for h_l < 0
  and the one-sided value at h_l = 0. mltpy keeps the feasible-side weight on
  [−1e-7, 0) (ADR 0005 #164). No check point has a row in that band, so the two conventions
  give identical numbers here.

## Fact 2 — explicit-constraint `alabama::auglag` on mlt's likelihood

- **Setup.** `fn = −loglik` and `gr = −colSums(scorei)` come from mlt. The `hin` rows are
  `θ₀·exp(0.5·x_s,i·γ) + x_d,i·β + offset_i` (150 rows) and `D θ_b` (4 rows), with an analytic
  `hin.jac`. It is checked against central differences at a feasible point.
- **Controls.** The controls are those of `reference/generate_reference.R`:
  `eps = 1e-12, itmax = 500, method = "BFGS"`, `maxit = 5000, reltol = 1e-15`. alabama
  switches the inner `reltol` to 1e-10 once σ > 1e5. `kkt2.check = TRUE`.
- **Starts, 15 per design:**
  1. mltpy's package start (`opt._initial_theta` with the support floor, as in
     `exp-offset-remeasure/run.py`).
  2. R's own start: `mlt()`'s `.mlt_start` value. It is feasible on every design, with support
     slack 0.040.
  3. R's `mlt()` fit (fact 3), with θ_b made monotone and lifted onto the support (slack 1e-3).
  4. Four N(0, r²) perturbations of the package start (r = 0.1, 0.1, 1, 1), θ_b sorted and
     lifted.
  5. Eight random feasible starts: β ~ U(−2, 2), γ ~ U(−1.5, 1.5) and Exp increments,
     lifted.
- **Seeds.** Starts 4 and 5 use `set.seed(225 + 1000·[q_d > 0] + 100·[offset > 0])`, that is
  225, 325, 1225 and 1325.

| design | codes (0 / 9) | ΔF = F − F\* | max violation | max \|θ₀+off\| | max \|β\| | max \|γ\| | NNLS stationarity (τ = 1e-6) | active / rank |
|---|---|---|---|---|---|---|---|---|
| `shift_False_offset_-0.2` | 14 / 1 | 1.9e-11 … 7.7e-10 | 1.2e-12 | 1.3e-9 | — | 5.4e-9 | 9.0e-7 … 6.5e-4 | 151 / 3 |
| `shift_False_offset_+0.2` | 7 / 8 | 4.3e-8 … 8.7e-8 | 8.6e-10 | 8.6e-10 | — | 7.3e-9 | 0.27 … 0.28 | 150 / 2 |
| `shift_True_offset_-0.2` | 15 / 0 | 9.6e-11 … 5.1e-9 | 2.9e-14 | 2.0e-9 | 5.8e-10 | 8.9e-9 | 1.6e-4 … 4.9e-3 | 151 / 4 |
| `shift_True_offset_+0.2` | 14 / 1 | 2.4e-11 … 1.9e-8 | 6.6e-12 | 1.7e-9 | 3.7e-10 | 9.2e-9 | 2.0e-7 … 0.27 | 150–151 / 3–4 |

- **Reading the table.**
  - F\* = 1.60948705676264, from the face polish below.
  - Stationarity is max|∇NLL − J_Aᵀλ| with λ ≥ 0 from NNLS. It uses the total-NLL scale, the
    feasible-side gradient, and the rows with slack ≤ 1e-6.
  - Per-start rows (θ, β, γ, F, kkt1/kkt2, slack) are in [`summary.md`](summary.md); every θ is
    in `results.json`.
- **Codes.** 50 of 60 runs return code 0 and 10 return code 9 ("lack of progress in parameter
  updates"). None errors.
- **alabama's KKT flags.**
  - `kkt1`, its own max|∇L_A| ≤ 0.01(1 + |f|), is TRUE on 11 of 60 runs; `kkt2` is TRUE on 53
    of 60.
  - On 41 of 60 runs alabama's multipliers are all 0 and σ grew to 1e16–1e19. Its multiplier
    update never fired, so its λ does not certify these points.
- **`shift_False_offset_+0.2`.** All 15 runs stop with the `Bs2 ≤ Bs3` row still open by
  2.1e-5 to 4.6e-5, σ = 1e6–1e7 and F 4.3e-8 to 8.7e-8 above F\*. The 0.27 residual is the
  missing multiplier of that row (0.2737 at F\*).
- **Lower F?** None of the 60 runs reaches a point below F\*, feasible or not: the smallest
  F − F\* is +1.9e-11.

**The face θ₀ = −offset, β = γ = 0 (section D of the script).** On that face
h(y|x) = h₀(y) + offset, so it is the unscaled, shift-free `ctm` with `Bs1(y)` fixed at −offset.
Every support row is then exactly 0. The four designs are the same problem there, up to the
shift θ_b − offset.

- **`mlt(fixed = c("Bs1(y)" = −offset), theta = …)`** reaches F\* + 8.4e-11 with mltoptim's
  defaults and F\* + 1.6e-11 with tight ones (code 0 both).
  - It needs an explicit start. mlt's `.mlt_start` drops the offset once a coefficient is
    fixed, and its start has −Inf logLik here.
  - Both leave only `Bs2 ≤ Bs3` active.
- **Newton** in the null space of {θ₀ pin, `Bs2 = Bs3`}, using mlt's score and a numDeriv
  Hessian:
  - the reduced gradient goes 2.7e-4 → 2.1e-9 → 1.8e-14;
  - the reduced Hessian eigenvalues are 99.7, 38.1 and 18.1 (total-NLL scale);
  - the multiplier of `Bs2 ≤ Bs3` is 0.2737, and the smallest inactive monotonicity slack is
    0.339.

| design | θ at F\* | F\* − F(mltpy fit) | max \|θ − θ_mltpy\| | active / rank | NNLS stationarity | λ > 0 |
|---|---|---|---|---|---|---|
| `shift_False_offset_-0.2` | [0.2, 0.611417249432, 0.611417249432, 1.484500257886, 1.823186488607, γ 0] | −3.1e-15 | 8.9e-12 | 151 / 3 | 2.8e-14 | 3 |
| `shift_False_offset_+0.2` | [−0.2, 0.211417249432, 0.211417249432, 1.084500257886, 1.423186488607, γ 0] | −3.1e-15 | 1.0e-13 | 151 / 3 | 2.8e-14 | 3 |
| `shift_True_offset_-0.2` | [0.2, 0.611417249432, 0.611417249432, 1.484500257886, 1.823186488607, β 0, γ 0] | −2.9e-15 | 6.1e-14 | 151 / 4 | 1.8e-14 | 4 |
| `shift_True_offset_+0.2` | [−0.2, 0.211417249432, 0.211417249432, 1.084500257886, 1.423186488607, β 0, γ 0] | −2.9e-15 | 2.4e-13 | 151 / 4 | 5.7e-14 | 4 |

- **Activity.** The active set is the same at τ = 1e-10, 1e-8 and 1e-6.
- **The gradient at F\*.** On the total-NLL scale, ∂NLL/∂θ₀ = 150 = n (a parallel shift of θ_b
  changes every feasible row's log P by −c). ∂NLL/∂γ is −18.11 at offset −0.2 and −20.00 at
  offset +0.2, and ∂NLL/∂β = 66.95.
- **Multipliers.** The support-row multipliers absorb the β and γ components, with Σλ = 150.27.
  They are not unique, because the 151 active rows have rank 3 or 4.
- **Which gradient.** All 30 lowest-bin h_l are exactly 0 at F\*, so mlt's score and the
  feasible-side gradient coincide.

**Local feasible probe (section E).** There are 2000 draws per radius r ∈ {1e-6, 1e-4, 1e-2,
0.1} around F\*, seed 232. Each draw takes a random direction of length r, sorts θ_b, and lifts
θ_b in parallel to a support slack of 0 (half the draws) or U(0, r).

- No draw has ΔF < 0.
- The smallest increase on the total-NLL scale at r = 1e-6 is 1.5e-7, 1.0e-7, 7.5e-7 and
  4.5e-7 (design order as above).

## Fact 3 — R's own `mlt()` (no support rule)

| design | call | conv | logLik | F | γ̂ (β̂) | support rows < 0 | lowest-bin h_l < 0 | min support row |
|---|---|---|---|---|---|---|---|---|
| `shift_False_offset_-0.2` | default | 0 | −234.370451 | 1.562470 | 0.5526 | 149 / 150 | 29 / 30 | −0.139 |
| | `theta =` package start | 0 | −252.216073 | 1.681440 | 4.6e-12 | 150 / 150 | 30 / 30 | −2.5e-10 |
| `shift_False_offset_+0.2` | default | 0 | −238.077665 | 1.587184 | 0.5503 | 130 / 150 | 28 / 30 | −0.266 |
| | `theta =` package start | 0 | −238.077665 | 1.587184 | 0.5503 | 130 / 150 | 28 / 30 | −0.266 |
| `shift_True_offset_-0.2` | default | 0 | −233.926785 | 1.559512 | 0.5704 (0.1193) | 148 / 150 | 29 / 30 | −0.150 |
| | `theta =` package start | 0 | −252.216073 | 1.681440 | 6.1e-16 (−2.6e-15) | 150 / 150 | 30 / 30 | −1.9e-14 |
| `shift_True_offset_+0.2` | default | 0 | −237.996210 | 1.586641 | 0.5165 (0.0533) | 124 / 150 | 27 / 30 | −0.253 |
| | `theta =` package start | 0 | −237.996210 | 1.586641 | 0.5165 (0.0532) | 125 / 150 | 28 / 30 | −0.253 |

- **Warnings.** No call emits one, and every call uses mlt's first optimiser (alabama
  `auglag`).
- **Open rows.** No fit has an open-row h_l < 0.
- **Monotonicity.** The default fit of `shift_True_offset_+0.2` has a monotonicity row at
  −6.8e-8.
- **Default starts.** These are mlt's `.mlt_start` values (`theta_start` in `results.json`).
- **From the package start on the offset −0.2 designs,** `mlt()` returns the start unchanged
  (|Δθ| ≤ 2.5e-10). That start puts all 30 lowest-bin h_l exactly at 0, the kink of R's `pexp`.

## Limitations

- The local probe is random sampling, not a proof of local optimality. The face polish uses
  the active set that R's `mlt(fixed =)` leaves. The strictly positive multiplier and the
  inactive slack 0.339 check that set, but no other active set was searched on the face.
- alabama's runs use mlt's score, which is 0 for a lower endpoint with h_l < 0. The KKT numbers
  use the feasible-side gradient, which equals mlt's score wherever h_l ≥ 0.
- `tram` 1.4.7 is installed but not used. Raw `ctm` is the model of ADR 0005; `tram::*` flips
  the shift sign.
- mltpy's fresh package-default fit (auglag) reports `converged=False` with the verdict
  `inconclusive`: "rank-deficient or rank-sensitive active Jacobian", as in #212.
  - Its θ differs from the #212 `results.json` θ by ≤ 8.5e-12.
  - Two runs of `export_designs.py` gave fresh-fit θ that differ from each other by up to
    ~2e-13 on designs 2 to 4, so `data/mltpy_side.json` is not byte-stable across reruns.
  - The R side records the sha256 of the copy it read.

## Provenance

- **Checkout.** `v0.6.0` at `b59af59691d0ff332ee1591839e6518c764be62b`, with `src/` clean.
  The library source sha256 is `0de06e114f32…f6ab4e3`, the same as in #212.
- **Python side.** Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, macOS 26.6.2 arm64, all thread
  variables set to 1.
- **R side.** R 4.6.1 (aarch64-apple-darwin23), mlt 1.8.4, basefun 1.2.6, variables 1.1.2,
  alabama 2025.1.0, survival 3.8.6, numDeriv 2016.8.1.1, jsonlite 2.0.0 and openssl 2.4.2.
  tram 1.4.7 is installed but unused.
- **Seeds.** Check points use NumPy `default_rng(225)`. The R starts use 225, 325, 1225 and
  1325, and the probe uses 232.
- **Hashes.** `data/mltpy_side.json` sha256 is `e263d5ac28d4…189576734`, the copy
  `results.json` was built from. `results.json` sha256 is `2cfe3eca36ad…0f51f77f19a`.
- **Runtime.** `fit_reference.R` takes about 13 s.

| file | content |
|---|---|
| [`export_designs.py`](export_designs.py) | builds the designs and writes `data/*.f64`, `data/*.csv` and `data/mltpy_side.json` (package start, fresh fit, check points with mltpy's NLL, gradient and score matrix) |
| [`fit_reference.R`](fit_reference.R) | sections A (fact 4), B (fact 2), C (fact 3), D (face polish) and E (local probe), written to `results.json` |
| [`summarise.py`](summarise.py) | per-start tables → [`summary.md`](summary.md) |

## Rerun

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src .venv/bin/python research/degenerate-support-mle/r-reference/export_designs.py
Rscript research/degenerate-support-mle/r-reference/fit_reference.R
.venv/bin/python research/degenerate-support-mle/r-reference/summarise.py \
  > research/degenerate-support-mle/r-reference/summary.md
```
