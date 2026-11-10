# Interaction prediction contraction (#218)

With C-order coefficients `theta[j*q + k] = Theta[j, k]`, the existing
prediction is

    h[i] = sum_j sum_k A[i, j] B[i, k] Theta[j, k].

Set `theta_rows = B @ Theta.T`; then

    h[i]  = sum_j A[i, j] theta_rows[i, j]
    hp[i] = sum_j dA[i, j] theta_rows[i, j].

This is the same finite sum with a different floating-point accumulation order.
It replaces two `(m, p*q)` temporary matrices with one `(m, p)` matrix.
`y_basis.evaluate_with_derivative` supplies `A` and `dA` together, reusing the
assembled Bernstein cache instead of rebuilding the derivative on every call.
The existing scaling, offset and distribution dispatch apply afterward. The
exponential lower-support check still uses the public tensor-product design;
its warning behavior and quantile dispatch are unchanged.

`reference/generate_reference.R` already generates the independent
`interaction_bs_bs_*` coefficients and CDF, PDF, survivor and hazard fixtures.
Tests use those R coefficients directly to separate prediction accuracy from
optimizer stopping differences (`rtol=1e-6, atol=1e-10`). The old tensor-product
formula is also checked across response/covariate bases and all 13 outputs at
`rtol=1e-10, atol=1e-12`, allowing accumulation roundoff and its amplification
in tail probabilities. No approximation or clipping is introduced.

## Reproduction

From the repository root, using the existing prediction benchmark environment:

```sh
env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python research/prediction-baseline/compare_interaction_contraction.py \
  --out research/prediction-baseline/results/issue218_interaction_contraction.json
```

The harness loads `predict` from `dbc4798` and binds both methods to the same
converged normal-link fit (1,000 training rows, Bernstein orders 6 and 3,
28 interaction coefficients). It checks all 13 non-quantile outputs at each
batch size before measuring public CDF and density calls. Seven warm timing
repetitions alternate method order; each small-batch repetition averages
100 calls. Allocation runs use `tracemalloc` separately from timing, once with
warm caches and once with empty caches. Peaks include the returned array and
any new cache allocations, but exclude memory allocated before tracing; these
are traced allocation peaks, not process RSS.

Actual thread counts and background load are not controlled. These measurements
describe this workload on this machine, not a guarantee for every basis or batch.

## Results (2026-11-10)

macOS 26.6.2 arm64, Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, Accelerate
BLAS. The thread environment variables in the command above were all set to 1.
Raw repetitions, coefficients and allocation measurements are in
[`results/issue218_interaction_contraction.json`](results/issue218_interaction_contraction.json).

| Rows | Output | Before ms | After ms | Speedup | Warm peak MiB before → after | Cold peak MiB before → after |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CDF | 0.0147 | 0.0031 | 4.75× | 0.003 → 0.002 | 0.008 → 0.007 |
| 1 | Density | 0.0154 | 0.0046 | 3.32× | 0.003 → 0.002 | 0.008 → 0.007 |
| 100 | CDF | 0.0299 | 0.0051 | 5.87× | 0.093 → 0.009 | 0.126 → 0.045 |
| 100 | Density | 0.0319 | 0.0065 | 4.91× | 0.093 → 0.009 | 0.126 → 0.045 |
| 100,000 | CDF | 10.5854 | 2.0670 | 5.12× | 48.192 → 7.630 | 76.425 → 35.863 |
| 100,000 | Density | 9.8947 | 1.3078 | 7.57× | 48.192 → 8.393 | 76.425 → 36.626 |

## Validation

- Full suite: **5,501 passed, 36 skipped, 2 xfailed** (71.22 seconds).
- The 466 new cases cover all 13 outputs, all four links, scaling and offsets,
  empty/singleton/endpoints, tails, five response bases, all four covariate bases,
  invalid inputs, nonpositive derivatives, and exponential support warnings.
- R coefficients reproduce committed CDF/PDF/survivor/hazard fixtures for both
  normal and logistic links at `rtol=1e-6, atol=1e-10`. Fixtures were reused;
  no likelihood or basis implementation changed.
- Strict mypy, `ruff check src/ tests/` plus the benchmark script, and
  `ruff format --check` on those paths pass. Sphinx builds with `-W --keep-going`,
  including executed notebooks.
- Repository-wide `ruff check .` reports 157 existing errors in 20 files;
  all 20 files were verified byte-for-byte identical to `dbc4798`.
