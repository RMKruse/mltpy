# Shift-path trust-constr on Laplace: exact Hessian or BFGS? (#259)

Evidence for [Should shift-path trust-constr Laplace fits keep the exact Hessian?](https://github.com/RMKruse/mltpy/issues/259)
on map #176. The design, corpus and criteria were
[pre-registered](https://github.com/RMKruse/mltpy/issues/259#issuecomment-7479536618)
with RMKruse before any measurement.

No library code changed. `measure.py` patches, in its own process only, every
trust-constr `minimize` call: route `hess` is the library as it stands (exact
objective Hessian, `initial_barrier_parameter = 1e-6`, ADR 0012); route `bfgs`
gets `hess=None` and SciPy's default barrier, the Laplace interaction rule
(ADR 0012 Decision 5). Everything else, including the SLSQP refinement,
Decision 6's polish, restarts, the gate and the ranking, is the library's own.
auglag and SLSQP are fitted as F references.

Measured on `v0.6.0` at `19bea8e` (src clean), Apple M5 Pro, macOS 26.6.2 arm64,
Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, `VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`,
four shards in parallel, `random_state=0`. R 4.6.1, mlt 1.8.4, basefun 1.2.6.

## Outcome

**Under the pre-registered rule the exact Hessian stays** (ADR 0012 Decision 7).
BFGS fails criteria 1, 3 and 4, and passes 2 and 5 (`results/summary.md`,
`results/details.md`). The strata split starkly, so the question moves to
[Should Laplace kink fits on shift-path trust-constr use BFGS?](https://github.com/RMKruse/mltpy/issues/265),
as pre-registered.

| stratum | route | verified | accepted | > 1e-6 above best route | median gap | worst gap |
|---|---|---|---|---|---|---|
| kink (120) | hess | 10 | 10 | 88 | 3e-3 | 2.2 |
| kink (120) | bfgs | 10 | 10 | 19 | 1.7e-9 | 0.04 |
| kink (120) | auglag | 12 | 11 | 27 | 3.1e-8 | 0.035 |
| kink (120) | slsqp | 10 | 9 | 8 | 0 | 0.082 |
| censored-only (63) | hess | 62 | 59 | 0 | 1.1e-16 | 1e-10 |
| censored-only (63) | bfgs | 63 | 60 | 0 | 2.2e-16 | 1.9e-8 |

Gaps are F per unit weight above the lowest of the four routes. Nothing raised.

- **Criterion 1 fails on 4 designs.**
  - On `features_10_s1` and truncated exact seed 0, the Hessian verifies a point
    0.073 and 0.082 above the best F. BFGS ends lower, with 3 rows on the kink.
  - On `features_11` seeds 0 and 1, BFGS ends 0.008 and 0.02 above the best F,
    with 1 row on the kink, where the Hessian verifies.
  - BFGS gains `verified` on 5 other designs.
- **Criterion 3 fails on 6 designs.**
  - Three are the `features_10`/`features_11` cases above: `features_10_s0`
    (5.6e-4) and `features_11` seeds 0 and 1.
  - Three are truncated designs where the Hessian stops, unverified, in a
    separate lower basin. On `trunc_right` seed 0 the basin is 0.035 below the
    one BFGS, auglag and SLSQP verify, behind a ridge: F rises to 1.4191
    halfway between the points (`basin_probe.py`). auglag and SLSQP restarted from the
    Hessian's point stay in that basin, unverified.
  - In the other direction, the Hessian is more than 1e-4 worse than BFGS on 79
    designs, by up to 2.2.
- **Criterion 4 fails on 18 of 61 cells.**
  - 13 are censored-only cells, where the Hessian takes 0.01–0.11 s and BFGS
    0.03–0.17 s.
  - The other 5 are kink cells: `core_right_n100` and the #180 corpus cells
    `features_10`, `features_11`, `features_23` and `joint_shift_07`. The
    worst, `features_10`, takes 0.73 s on the Hessian against 2.04 s on BFGS.
  - Over the whole grid, BFGS takes 142 s and the Hessian 234 s.
- **Criterion 2 passes**: 19 against 88 designs above the best route, with a
  median gap of 1.7e-9 against 3e-3.
- **Criterion 5 passes**: all 13 `SingularHessianFollowsR` tests pass with the
  Laplace shift trust-constr fits on BFGS (`results/r_parity_bfgs.txt`).
- **Raw exits on kink fits**: the Hessian stops on `maxiter` (status 0) in
  359 of 510 attempts, BFGS in 128. The likely cause, not isolated here: with
  ψ' = 0, exact rows give Newton no curvature in h, as on the interaction path
  (ADR 0012 Decision 5).
- **R** (15 exact cells): the Hessian is 8.2e-5 to 0.155 worse than mlt 1.8.4 on
  14 of them. BFGS is within 3e-6 of R, and at or below it on 10.

## Method

**Corpus.** 156 grid designs plus the 27 Laplace shift designs of #180's corpus
(`research/solver-mandatory-corpus`), 183 in all, each fitted on the four
routes with `random_state=0` and the default search (K = 5 on truncated fits).

- Core: censoring {exact, right, left, interval, current status} × n {100,
  1000, 10⁴} × {unscaled, scaled} × seeds {0, 1, 2}, Bernstein order 4 (90).
- Order: orders 2 and 8 at n = 1000, unscaled (30).
- Weights: integer weights 0–3 (about a quarter zero) at n = 1000, unscaled
  and scaled (30).
- Truncation: exact and right censoring with left truncation (delayed entry),
  n = 1000 (6).

**Data.** Laplace errors on a known monotone transformation:
`h = 2 (log y − 0.7) · exp(0.5 x_s γ) + x β = Z ~ Laplace(0, 1)`, with
`x ~ U(−1, 1)²`, `β = (0.8, −0.5)`, `x_s ~ U(−1, 1)`, `γ = 0.6`. Base,
shift and scale are exact; the Bernstein basis on the data range
`(0.95 min, 1.05 max)` of all finite bounds approximates `log y`.
Censoring selects about 30 % of rows: right (`c = Y·U(0.33, 0.95)`), left
(`u = Y·U(1.05, 3)`), interval (every row, `[Y·U(0.5, 0.95), Y·U(1.05, 2)]`),
current status (every row left- or right-censored at an independent inspection
time). Truncated designs keep rows with `Y ≥ t`, `t` an independent entry time.

Two changes to the pre-registered list were agreed with RMKruse before the run:
"exact+right mixed" duplicated "right" (right-censored data always mixes exact
events), so the fifth type is current status, a second censored-only type; and
interval censoring draws random intervals per row rather than #180's quantile
bins.

**Judgement.** Each returned θ gets the library verdict and the test checker's
`accept` (strict, convex KKT, MFCQ), built from the constraint rows of the
gate's final call against the independent oracle. A fit is declared nonsmooth
only when a positive-weight exact row lies on the kink (`|h| ≤ 1e-8`), as the
library does. The oracle gradient is `grad_richardson`: Laplace is outside
`_likelihood_oracle.ANALYTIC`, and a complex step loses the `|h|` derivative.
(`research/trust-constr-polish-widening/corpus.py` uses a complex step, which
its blanket nonsmooth declaration for Laplace masked.)

**Strata.** *Kink* designs have a positive-weight exact row: they cannot
verify where a row sits on `h = 0`. *Censored-only* designs (interval, current
status) are C¹ and can verify.

**Criteria** (`compare.py`). BFGS replaces the Hessian only if all hold:

1. no fit leaves `verified` or `accept`;
2. kink designs: BFGS ends more than 1e-6 above the lowest route in strictly
   fewer designs than the Hessian route, with a median gap no larger;
3. no fit's F is worse than the Hessian route's by more than 1e-4 per unit
   weight (a raise is F = +∞; a design where both raise is excluded);
4. median time bfgs / hess ≤ 1.5 in every cell (a cell is a design without its
   seed);
5. R parity on the `vcov_laplace_*` fixture (`bfgs_route.py`).

**R reference** (`r_reference.R`, not a gate): mlt 1.8.4's default fit on the
15 exact, unscaled, untruncated, n ≤ 1000 cells.

## Reproduce

From the repository root, or a worktree with `PYTHONPATH=<worktree>/src`:

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
D=research/laplace-shift-trust-constr-hessian
for i in 0 1 2 3; do python $D/measure.py --shard $i/4 --out $D/results/grid_$i.jsonl & done; wait
python $D/measure.py --export-r /tmp/rcells
Rscript $D/r_reference.R /tmp/rcells $D/results/r_reference.json
python $D/compare.py $D/results/grid_*.jsonl --r $D/results/r_reference.json > $D/results/summary.md
PYTHONPATH=src:$D pytest tests/test_vcov.py -k SingularHessianFollowsR -p bfgs_route -v > $D/results/r_parity_bfgs.txt
```

| File | Content |
|---|---|
| `measure.py` | Designs, route patch, fits, library verdict and checker `accept` |
| `compare.py` | The pre-registered criteria, per stratum and censoring type (`results/summary.md`) |
| `details.py` | The designs behind criteria 1, 3 and 4 (`results/details.md`) |
| `basin_probe.py` | The truncated lower basin on `trunc_right` seed 0 (`results/basin_probe.txt`) |
| `r_reference.R` | mlt 1.8.4 reference fits on the exact cells |
| `bfgs_route.py` | pytest plugin: Laplace shift trust-constr on BFGS (criterion 5) |
| `results/` | Raw records, summary, R reference, parity run |
