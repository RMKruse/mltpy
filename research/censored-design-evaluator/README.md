# The censored design as the likelihood's evaluator (#300)

Acceptance measurement for [Make the censored design the likelihood's
evaluator](https://github.com/RMKruse/mltpy/issues/300). It compares the
parent commit (`7ee05c0`, "before") with the branch ("after").

## What changed

`likelihood._CensoredDesign` (#220) held a shift fit's prepared rows, but
could not evaluate them. Every evaluation went through a private dispatcher
that received `y, censoring, X, weights, offset, scaling` alongside
`design=`, reran `_validate_likelihood_input`, checked by identity that the
arrays were the design's (`_CensoredDesign.check`) and branched on the
censoring.

Now the design is the shift path's evaluator:

- `_CensoredDesign.build(basis, y, censoring, X, weights, offset, scaling)`
  validates once, then prepares the rows, the truncation rows and the
  censoring's kernels (`_Kernels`: value, value with gradient, Hessian).
- `log_likelihood`, `nll`, `nll_and_grad` and `hessian` take `(θ, dist)`.
  The design binds the basis but not the distribution, so the Laplace kink
  polish evaluates the fit's design under `_LAPLACE_SMOOTH_OPS`.
- `reweighted` shares the slices without revalidating, or rebuilds (and so
  revalidates) where rescaling zeroed a subnormal weight.
- A shift fit builds its design in `_optimize_held`, where it replaces the
  direct validation call, so a fit validates once.
- `check`, `_prepared_rows`, the dispatchers' `design=` keyword and the
  censored kernels' `groups is None` fallback are gone. The three private
  dispatchers build a design per call.

## Reproduce

```sh
mkdir -p "$TMP/base" && git archive 7ee05c0 src | tar -x -C "$TMP/base"
PY=/path/to/.venv/bin/python BEFORE="$TMP/base/src" \
  sh research/censored-design-evaluator/run_all.sh
# bit-identity corpus of #220, ~15 s per run:
PYTHONPATH="$TMP/base/src" $PY research/censored-subset-reuse/corpus.py before.npz
PYTHONPATH=src $PY research/censored-subset-reuse/corpus.py after.npz
$PY research/censored-subset-reuse/compare.py before.npz after.npz
```

`run_all.sh` runs #220's `bench.py` in `time` mode (one warm-up fit, then
the median of 7) with `run_all.sh`'s thread settings, one process per
(workload, round, revision). It alternates before and after over five
rounds, so drift in machine load reaches both. Then it runs `micro.py` once
per revision and `summarize.py`. It is resumable; delete `results/` for a
clean run. Nothing under `research/censored-subset-reuse/` is modified.

- **Environment:** Apple arm64, 15 CPUs, 24 GiB, macOS 26.6.2, Python 3.13.13,
  NumPy 2.5.4, SciPy 1.18.1. `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` are all 1. Every JSON
  records its versions, threads and load average.
- **Provenance:** both sides ran from the branch's worktree, so a JSON's
  `revision` is the worktree's `HEAD` for both; the `mltpy` path tells them
  apart (the baseline is an extracted `7ee05c0` tree). The "after" side
  is the tree this commit records.
- **Discarded run:** a first run, against `cb442ff` and with three rounds,
  had a load average of 5–7 from processes outside this work; the truncated
  workload's medians ranged over 0.40–0.63 s on both sides. It was
  discarded and the whole measurement repeated at a load average of 2–5.

## Results

### 1. Bit identity

`research/censored-subset-reuse/corpus.py` (77 cases, #220's corpus,
unmodified) on `7ee05c0` and on the branch: all 979 arrays are identical
under `np.array_equal` ([`results/corpus-compare.txt`](results/corpus-compare.txt)).
The fitted θ, log-likelihoods, verdicts, solver messages, search records,
and the public NLL, gradient, Hessian and score matrix at each fit do not
change, and neither do the recorded error messages.

### 2. Fit time and per-evaluation cost

### Fit time

| workload | rounds | before median (s) | after median (s) | change |
|---|---|---|---|---|
| `boxcox_interval_5000` | 5 | 0.4577 | 0.4423 | -3.4% |
| `coxph_right_5000` | 5 | 0.1707 | 0.1639 | -4.0% |
| `coxph_truncated_2000` | 5 | 0.4512 | 0.4333 | -4.0% |

### Per evaluation

| censoring | n | zero weights | NLL before (µs) | NLL after (µs) | change | NLL+grad before (µs) | NLL+grad after (µs) | change | overhead before (µs) | validations after |
|---|---|---|---|---|---|---|---|---|---|---|
| right | 200 | none | 16.8 | 9.4 | -44% | 26.5 | 22.3 | -16% | 3.2 | 0 |
| right | 200 | 10% | 33.4 | 9.0 | -73% | 35.0 | 21.6 | -38% | 11.6 | 0 |
| right | 2000 | none | 48.6 | 38.3 | -21% | 94.1 | 88.1 | -6% | 4.4 | 0 |
| right | 2000 | 10% | 76.7 | 35.3 | -54% | 105.3 | 83.5 | -21% | 19.7 | 0 |
| right | 20000 | none | 277.7 | 245.5 | -12% | 576.0 | 563.3 | -2% | 14.9 | 0 |
| right | 20000 | 10% | 418.8 | 228.4 | -45% | 604.6 | 512.4 | -15% | 97.2 | 0 |
| interval | 200 | none | 57.1 | 43.9 | -23% | 117.9 | 109.2 | -7% | 5.5 | 0 |
| interval | 200 | 10% | 74.3 | 43.1 | -42% | 124.5 | 107.0 | -14% | 13.8 | 0 |
| interval | 2000 | none | 137.3 | 117.7 | -14% | 270.4 | 256.0 | -5% | 8.3 | 0 |
| interval | 2000 | 10% | 162.5 | 110.9 | -32% | 272.6 | 242.3 | -11% | 23.6 | 0 |
| interval | 20000 | none | 819.6 | 745.7 | -9% | 1505.7 | 1459.2 | -3% | 32.8 | 0 |
| interval | 20000 | 10% | 912.1 | 675.0 | -26% | 1472.3 | 1332.9 | -9% | 114.6 | 0 |

Fit time is the median, over five rounds, of each round's median of 7 fits.
No workload is slower: each is 3–4% faster, and in every round the "after"
median is below every "before" median of the same workload.

Per evaluation, the times are medians of 7 repeats of the call a fit's
objective makes on unit-sum solver weights. "Overhead before" is the
"before" tree's validation plus identity check alone, timed separately.
The "after" tree runs no validation during evaluation (last column; counted
over all the timed calls).

- **NLL with gradient:** the saving matches the overhead. At n = 20,000 with
  10% zero weights, a call saves 92 µs against a measured overhead of 97 µs.
- **Value-only NLL:** the saving is about twice the overhead (190 µs against
  97 µs), because the old `_negative_log_likelihood_from_dist(gradient=False)`
  delegated to `_log_likelihood_from_dist`, so it validated and checked twice.
- **Zero weights:** this is the expensive case, as the triage found. Validation
  re-evaluated the y-basis on the zero-weight rows on every call.
