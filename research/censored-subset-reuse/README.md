# Prepare censored row groups once per fit (#220)

Acceptance measurement for [Build the fixed censoring-group row masks and row
slices once per fit](https://github.com/RMKruse/mltpy/issues/220). It compares
the parent commit (`65ba1a4`, "before") with the branch ("after"). Full tables
are in [`tables.md`](tables.md).

## What changed

A shift fit builds one `likelihood._CensoredDesign` in `_optimize_held`. It
holds the rows the kernels evaluate (a `_Point` on the exact path, else the
censoring `_Groups`): each group's positive-weight rows and their slices of
the response bounds, `X`, `offset`, `scaling` and `weights`, plus the
truncation rows (`_TruncRows`). It reaches the fit's objective, true NLL,
polish, Hessian, gate and kink closures as an argument. The solver-weight
closures use `design.reweighted(obj_weights)`, which shares the slices and
re-slices only the weights; it builds afresh only where rescaling rounded a
subnormal weight to zero. Called without a design, the dispatchers build the
same rows per call, with the same masks and slicing expressions as before.

## Reproduce

```sh
git archive 65ba1a4 src | tar -x -C "$TMP/base"
PY=/path/to/.venv/bin/python BEFORE="$TMP/base/src" \
  sh research/censored-subset-reuse/run_all.sh          # ~5 min
# bit-identity corpus, ~15 s per run:
PYTHONPATH="$TMP/base/src" $PY research/censored-subset-reuse/corpus.py before.npz
PYTHONPATH=src $PY research/censored-subset-reuse/corpus.py after.npz
$PY research/censored-subset-reuse/compare.py before.npz after.npz
PYTHONPATH=src $PY research/censored-subset-reuse/design_bytes.py
```

`run_all.sh` runs one process per (workload, mode, revision) and is
resumable; delete `results/` for a clean run. A JSON's `revision` is `HEAD`
when it ran: the "after" files ran on the uncommitted tree that the review
fixes of #220 committed, on top of the `revision` they name.

- **Environment:** Apple arm64, 15 CPUs, 24 GiB, macOS 26.6.2, Python 3.13.13,
  NumPy 2.5.4, SciPy 1.18.1. `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` are all 1. Load average was
  about 2 and not controlled; every JSON records its versions, threads and
  load.
- **Workloads,** all order 6 with 3 covariates:
  - `coxph_right_5000`: the issue's case, `Coxph`, n = 5,000, right-censored.
  - `boxcox_interval_5000`: `BoxCox` with `censoring=INTERVAL`, n = 5,000:
    40% exact, 40% interval, 10% left-open, 10% right-open rows.
  - `coxph_truncated_2000`: `Coxph`, n = 2,000, left-truncated (30% without
    delayed entry) and right-censored, so the K = 5 search.
- **Modes** (each after one discarded warm-up fit in the same process):
  - `time`: the median of 7 fits.
  - `profile`: one fit under `cProfile`.
  - `memory`: one fit under `tracemalloc`, giving the traced peak.

## Results

### 1. Bit identity

`corpus.py` covers 77 cases:

- exact data, given as an array and as `CensoredData`;
- right-, left- and interval-censored data, and all four kinds mixed;
- left, right and two-sided truncation;
- zero-weight rows, offsets and scaling;
- the normal, logistic, minimum extreme value, exponential and Laplace bases
  (Laplace kink fits included);
- auglag, trust-constr and SLSQP;
- pins;
- two `Coxph` model fits (`vcov`, `estfun`, profile `confint`) and a `Polr`
  fit with zero weights and an offset (`vcov`, profile `confint`).

For each case it records:

- the fitted θ and log-likelihood;
- the verification record and verdict;
- the solver, its message, the iteration count and the search record;
- the public NLL, gradient, Hessian and score matrix at the fit.

All 979 arrays are identical under `np.array_equal`
([`results/corpus-compare.txt`](results/corpus-compare.txt)). Every case is
`verified` in both runs.

### 2. Time (table A)

| workload | before | after | change |
|---|---:|---:|---:|
| `coxph_right_5000` | 254 ms | 172 ms | −32% |
| `boxcox_interval_5000` | 603 ms | 458 ms | −24% |
| `coxph_truncated_2000` | 638 ms | 455 ms | −29% |

The 7 reps of each cell lie within 3% of their median.

The gain is larger than the time `_slice_optional` took (table B: 49–62 ms
per fit). The removed per-call work also includes:

- the boolean masks: the `CensoredData` `is_*_mask` properties, `weights > 0`
  and the truncation bound masks;
- the response-bound slices;
- in the interval sub-groups, the `isfinite` splits.

### 3. Call counts (table B)

| workload | `_slice_optional` before → after | `_weighted_mask` before → after |
|---|---:|---:|
| `coxph_right_5000` | 2,074 → 6 | 2,074 → 6 |
| `boxcox_interval_5000` | 1,890 → 12 | 1,890 → 6 |
| `coxph_truncated_2000` | 5,960 → 6 | 14,900 → 15 |

The remaining calls come from two places:

- the fit's one `_CensoredDesign.build`;
- the eager post-fit `hessian_` and score matrix of `model.fit`. These go
  through the public functions, which prepare their rows per call as before.

Table B's build row adds up `_CensoredDesign.build` and `_TruncRows.build`.
The truncated fit's 4 builds are the design, its truncation rows, and one set
of truncation rows each for the eager `hessian_` and score matrix.

`_build_truncation_context` still runs once per evaluation, because `B` and
`h` at the bounds depend on θ. Its cumulative time halves, from 163 ms to
78 ms.

### 4. Memory (table C)

The traced peak of one fit is unchanged to within 0.01 MiB (1.73–2.64 MiB) on
the right-censored and interval fits. Before, every evaluation allocated the
same slices again, so they were already part of the peak. The design now
holds one copy for the whole fit. The truncated fit's peak rises by 0.03 MiB
(1.16 to 1.19 MiB, +3%): its truncation subsets now also keep their row
indices for the whole fit, which `reweighted` uses to slice the solver
weights.

`design_bytes.py` counts the arrays that the caller-weight design and its
solver-weight copy hold: slices, row indices and the two weight slices.
Shared arrays are counted once. The caller's own arrays and the whole weight
vectors the truncation rows refer to are excluded, as the fit holds them
anyway.

| workload | n | bytes held |
|---|---:|---:|
| `coxph_right_5000` | 5,000 | 240,000 (48 per row) |
| `boxcox_interval_5000` | 5,000 | 256,320 (51 per row) |
| `coxph_truncated_2000` | 2,000 | 198,000 (99 per row) |

Per row, each group holds one float64 for each of the following:

- the response value (two for an interval row with both bounds finite);
- the row index;
- each weight vector in use (the solver weights always, the caller's when
  given);
- the offset, when given;
- each `X` and scaling column.

Truncated fits add the same for their truncation subsets. It lasts
only as long as the fit and is released when the fit returns
(`tests/test_likelihood.py` checks with `gc` that no design
survives a fit).

### 5. Interaction with the Bernstein holder (#219)

The calls and times of `evaluate_with_derivative` and `evaluate` match before
and after (table B). The design keeps the same response values, so the
content-keyed holder sees the same keys and serves the same entries.

Every lookup still builds the content key from `y.tobytes()`. Together,
`evaluate` and `evaluate_with_derivative` take 15–53 ms per fit here,
including that key. The cost belongs to #219's holder, which this change
leaves as it is. The design now passes the same `y` object on every call, so
an identity-keyed fast path in the holder would become possible. That is not
done here.

## Tradeoff

A fit keeps about 50–100 bytes per row for its whole duration (0.19–0.24 MiB
here) and in exchange skips 2,000–15,000 mask and slice operations. Its traced
peak does not change (+3% on the truncated fit), and it is 24–32% faster on
these workloads. Profile
`confint` builds one design per refit, as each refit is a separate
`_optimize` call.
