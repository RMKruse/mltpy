# Scaled exact-data gradient without a scaled design copy (#221)

Acceptance measurement for [Compute the scaled exact-data gradients as
`Aᵀ(f ∘ w)`](https://github.com/RMKruse/mltpy/issues/221). It compares the
parent commit (`1d7c86b`, "before") with the change ("after").

## What changed

On a scaled fit (`h = h₀(y)·f + x_d·β`, `f = exp(0.5·X_s·γ)`), the gradient of
the basis coefficients over exact rows was `(A·diag f)ᵀ wns − Dᵀ ihp0`, which
allocates an `n × k` scaled copy of the design per evaluation. Both kernels
now compute `Aᵀ(f ∘ wns) − Dᵀ ihp0`:

- `likelihood._ll_and_grad_none` (shift path, `A = B`, `k = p`)
- `likelihood._ll_and_grad_interaction_none` (interaction, `A = design`,
  `k = p·q`)

`(A·diag f)ᵀ w = Aᵀ(f ∘ w)` exactly; only rounding changes. The unscaled
branches, values, log-likelihoods and the β and γ blocks are untouched.

## Reproduce

```sh
git archive 1d7c86b src | tar -x -C "$TMP/base"
PY=.venv/bin/python
# 1. gradient corpus, ~10 s per run
PYTHONPATH="$TMP/base/src" $PY research/scaled-gradient-product/corpus.py before.npz
PYTHONPATH=src $PY research/scaled-gradient-product/corpus.py after.npz
$PY research/scaled-gradient-product/compare.py before.npz after.npz
# 2. every scaled fit of the suite, ~4.5 min per run
RECORD_OUT=before.jsonl PYTHONPATH="$TMP/base/src:research/scaled-gradient-product" \
  $PY -m pytest -p record_fits tests/ -q
RECORD_OUT=after.jsonl PYTHONPATH="src:research/scaled-gradient-product" \
  $PY -m pytest -p record_fits tests/ -q
$PY research/scaled-gradient-product/compare_fits.py before.jsonl after.jsonl
# 3. kernels, single BLAS thread
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  PYTHONPATH=src $PY research/scaled-gradient-product/bench.py after after.json
```

Environment: Apple arm64, macOS 26.6.2, Python 3.13.13, NumPy 2.5.4,
SciPy 1.18.1, BLAS threads 1, load average about 2.5 (not controlled).

## Results

### 1. Gradients (`results/gradients.txt`)

480 cases: five links (normal, logistic, both extreme-value, Laplace),
n ∈ {1, 40, 2000}, no weights or weights with every seventh zero, with and
without an offset, 0, 1 or 2 scaling columns, shift and interaction.

- All 240 unscaled arrays (values and gradients) are **bitwise identical**.
- All scaled values are bitwise identical.
- Scaled gradients: largest relative change 5.6e-14.

### 2. Scaled fits of the test suite

`record_fits.py` wraps `optimizer._optimize_held` and records each of the
1245 scaled fits, refits and profile refits (1115 shift, 130 interaction):
θ, NLL, `converged` and the gate verdict. A second run of the baseline
(`results/fits_before_vs_before.txt`) shows which differences are noise.

- **Noise:** the 32 scaled `test_trust_constr_objective_hessian` fits differ
  between two runs of the same baseline (mocked `minimize`, no
  `random_state`). They are excluded below. Nothing else differs between the
  baseline runs.
- **Unchanged at rtol 1e-6** (θ, NLL, verdict): 1245 − 32 − 37 = 1176 fits.
- **Changed** (`results/fits_before_vs_after.txt`), all deterministic:

| Fits | Change | Verdict |
|---|---|---|
| 32 SLSQP scaled-exponential vertex fits and refits (`test_vcov.py` `TestProfileWhereVcovIsRefusedOrRidged`, `TestVerifiedNonPositiveDefiniteError`; `test_fixed_coefficients.py` `TestScaledVertexProfile`, `TestScaledProfileWitnesses`) | θ by ≤ 1.7e-5 absolute, NLL within 1e-6 | unchanged |
| `test_optimizer_weight_scale.py::test_weight_sweep[exponential-slsqp]` | θ by 1.6e-6 | unchanged |
| `test_exponential_scaling_no_shift.py::…does_not_diverge[2]`, call 2 | θ by 1.5e-4 | unchanged |
| `test_tram_coxph_scaling.py::test_default_coxph_seed_zero_is_verified_after_polish`, raw auglag (`polish=False`) | stalls nearer the optimum: NLL 184.196459 → 184.196168 (optimum 184.196167), slack 5e-5 → 1e-7 | **rejected → inconclusive**, still not converged |
| `test_optimizer_undefined_hessian.py::test_interaction_fit_survives_an_undefined_hessian`, trust-constr | NLL 39.1801 → 39.0563 (better) | verified, unchanged |
| same test, auglag | NLL 39.18007 → 39.17675 (better) | verified, unchanged |

The SLSQP moves are SLSQP stopping at its own tolerance on a vertex.
The polished coxph fit (call 1) is unchanged.

**Moved verdict.** Raw auglag on the Coxph scaling fixture stalls. Before,
it stopped 5e-5 off the active set and failed every activity threshold
(stationarity 2.4e-2). After, it stops 1e-7 off, so the thresholds 1e-7 and
1e-6 pass and 1e-8 fails: inconclusive. The test asserted `rejected`; it
now asserts not verified (`rejected` or `inconclusive`). Its claim that the
polish completes the stalled fit is unchanged.

**Flat ridge on the outlier fit.** On the scaled `InteractionBasis` fit with
one outlier, the top three Θ coefficients of one stratum lie on a flat
ridge. Probing the NLL with those three set to c and everything else at the
after trust-constr point:

| c | NLL | max \|∂/∂c\| |
|---|---|---|
| 1e3 | 40.8636 | 3.5e-4 |
| 3e3 | 40.2393 | 2.6e-4 |
| 1e4 | 39.1511 | 6.0e-5 |
| 1.3e4 | 39.0563 | 7.7e-7 |
| 3e4 | 41.4232 | 2.5e-4 |

Before, both solvers stopped near c ≈ 930, where the gate verified them
0.12 nats short of the minimum. After, trust-constr reaches it and auglag
stops at c ≈ 1230. The test asserted the two log-likelihoods equal at
rtol 1e-5; it now asserts that trust-constr is not worse than auglag at that
tolerance. That the gate verifies points this far short on a ridge is
pre-existing and outside this change. Triage of
[#295](https://github.com/RMKruse/mltpy/issues/295) closed it as the limit of
a first-order gate: the ridge lies in the stratum without the outlier, whose
data the top coefficients reach only through Bernstein weights of 6e-5 and
less. Both solvers emit `CompetingSolutionsWarning` on this fit, which the
test now asserts, and R `mlt` stops further short (NLL 39.2947). See
`.out-of-scope/scale-aware-or-second-order-gate.md`.

### 3. Kernels (`results/bench_*.json`)

One objective-and-gradient evaluation of the real kernels: the median of 51
calls, and the `tracemalloc` peak of one call.

| Case | Before | After |
|---|---|---|
| interaction, 100,000 × 28, one scaling column | 2.30 ms, 26.8 MiB | 1.54 ms, 6.1 MiB |
| shift, 5,000 × 7 (+2 covariates, 1 scaling column) | 0.173 ms, 0.60 MiB | 0.155 ms, 0.34 MiB |
| shift, 100,000 × 7 | 2.90 ms, 10.8 MiB | 2.59 ms, 6.1 MiB |
