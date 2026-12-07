# Laplace kink fits on shift-path trust-constr: exact Hessian or BFGS? (#265)

Evidence for [Should Laplace kink fits on shift-path trust-constr use BFGS?](https://github.com/RMKruse/mltpy/issues/265)
on map #176. The rule, corpus and criteria were
[pre-registered](https://github.com/RMKruse/mltpy/issues/265#issuecomment-7490398327)
with RMKruse before the holdout ran, and
[amended](https://github.com/RMKruse/mltpy/issues/265#issuecomment-7490559299)
before any holdout result was examined.

No library code changed. `measure.py` imports #259's harness
(`research/laplace-shift-trust-constr-hessian/measure.py`): its route patch,
gate capture, checker and fit loop are used unchanged, and only the designs are
new. Route `hess` is the library as it stands; route `bfgs` gives every
trust-constr `minimize` call `hess=None` and SciPy's default barrier. auglag and
SLSQP are fitted as F references.

Measured on `v0.6.0` at `bc5d2dd` (src clean), Apple M5 Pro, macOS 26.6.2 arm64,
Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, `VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`,
four shards in parallel, `random_state=0`. R 4.6.1, mlt 1.8.4, basefun 1.2.6.

## Discovery

The question came from #259's run, the discovery set here. Split by
truncation, its 120 kink designs looked like this. On the 105 untruncated
designs, BFGS was never more than 1e-4 worse than the Hessian route and moved
no verdict. All 8 designs behind #259's criteria 1 and 3 were truncated. The
split was found by looking at the data, so the rule was confirmed on a fresh
holdout.

## Outcome

**The pre-registered rule fails, so Laplace kink fits keep the exact Hessian**
(ADR 0012 Decision 9). The untruncated stratum fails U3. The truncated stratum
fails T5. Cost and R parity pass. See `results/summary.md` and `results/details.md`.

| stratum | route | verified | > 1e-6 above best route | median gap | worst gap |
|---|---|---|---|---|---|
| untruncated kink (105) | hess | 6 | 81 | 4.6e-3 | 1.7 |
| untruncated kink (105) | bfgs | 6 | 15 | 1.8e-9 | 3e-3 |
| untruncated kink (105) | auglag | 6 | 24 | 6.8e-8 | 1.8e-3 |
| untruncated kink (105) | slsqp | 6 | 5 | 0 | 1.9e-4 |
| truncated kink (49) | hess | 18 | 29 | 1.2e-3 | 0.14 |
| truncated kink (49) | bfgs | 13 | 16 | 8e-11 | 0.065 |
| truncated kink (49) | auglag | 9 | 18 | 1.2e-7 | 0.039 |
| truncated kink (49) | slsqp | 10 | 9 | 0 | 0.064 |

Gaps are F per unit weight above the lowest of the four routes. Nothing raised.

- **Untruncated: U1 and U2 pass, U3 fails.**
  - U1: no fit leaves or gains `verified` or `accept`.
  - U2: BFGS ends above the best route on 15 designs, against 81 for the Hessian.
  - U3: BFGS is more than 1e-4 worse than the Hessian on 3 designs, all with
    n = 100 and censored rows, by 3.1e-4, 1.4e-3 and 3e-3. Every route is
    `rejected` there.
  - The Hessian is more than 1e-4 worse than BFGS on 76 designs.
- **Truncated: T1–T4 pass, T5 fails.**
  - BFGS ends above the best route on 16 designs, against 29. Its median gap is
    8e-11 against 1.2e-3, and its worst gap 0.065 against 0.14.
  - It is more than 1e-4 worse on 10 designs, the Hessian on 21.
  - T5: `verified` falls from 18 to 13. Thirteen designs lose it and 8 gain it.
  - On 10 of the 13 losses, the Hessian's verified point is 0.053–0.14 above
    the best route. BFGS ends lower on all 10, on the kink, where it cannot
    verify: within 3e-6 of the best on 9, and 0.0025 above it on
    `features_10_s1`.
  - Only `features_11` seeds 0 and 1 are clean losses. The Hessian verifies
    0.0011 and 0 above the best route's F; BFGS ends 0.0076 and 0.02 above it,
    with one row on the kink.
  - Criterion (v) therefore mostly counts a fit that finds the lower point on
    the kink as a loss. That is the flaw raised in
    [Should restart ranking on Laplace kink fits compare F before verification?](https://github.com/RMKruse/mltpy/issues/267).
    The criterion was pre-registered, so it stands.
- **Cost passes.** Across 42 kink cells, the median ratio bfgs / hess is 0.59.
  Total time is 204 s against 334 s. Four cells are over 1.5×; the worst,
  `features_10`, takes 0.75 s on the Hessian against 2.18 s on BFGS.
- **R parity passes.** All 13 `SingularHessianFollowsR` tests pass with kink
  fits on BFGS (`results/r_parity_kink_bfgs.txt`).
- **R reference** (15 exact cells, not a gate). BFGS is within 4.1e-7 of mlt
  1.8.4 on every cell, and below it on 12. The Hessian route is 2.7e-9 to 0.12
  worse.
- **Raw exits on kink fits.** The Hessian route stops on `maxiter` (status 0)
  in 470 of 755 attempts, BFGS in 158 of 764. The cause is not isolated. The
  likely one is that with ψ' = 0, exact rows give Newton no curvature in h.

## Method

**Rule under test.** Every Laplace kink fit on shift-path trust-constr moves to
BFGS with SciPy's default barrier. A kink fit is any fit with at least one
positive-weight finite exact response. Censored-only Laplace fits keep the
exact Hessian and are not measured.

**Corpus** (154 designs, data from #259's generator):

- Untruncated kink grid, seeds 3–5 (90 designs): the core slice (exact, right
  and left × n {100, 1000, 10⁴} × unscaled/scaled, order 4), the order slice
  (orders 2 and 8 at n = 1000) and the weight slice (integer weights 0–3 at
  n = 1000, unscaled and scaled).
- Truncated, seeds 3–12 (40 designs): {exact, right} × n {100, 1000},
  unscaled, with left truncation (delayed entry).
- #180's 24 Laplace shift kink designs: 15 untruncated and 9 truncated
  (`features_10`, `features_11` and `features_41`).

**Amendment.** The pre-registration listed truncated designs on {unscaled,
scaled} × seeds 3–7. The library refuses `scaling=` together with truncation
(`NotImplementedError`), so those 20 scaled designs raised on every route.
Before any result was examined, RMKruse replaced them with unscaled seeds
8–12. The first run was discarded and the whole holdout rerun.

**Judgement.** As in #259: the library verdict, and the test checker's
`accept` against the independent oracle, using `grad_richardson`. A point is
declared nonsmooth only when a positive-weight exact row lies on the kink.

**Criteria** (`compare.py`). Gaps are measured above the lowest of the four routes.

- Untruncated kink fits:
  - U1: no fit leaves `verified` or `accept`.
  - U2: BFGS ends more than 1e-6 above the best route in strictly fewer
    designs than the Hessian, with a median gap no larger.
  - U3: no fit's F is worse than the Hessian's by more than 1e-4.
- Truncated kink fits:
  - T1: BFGS ends more than 1e-6 above the best route in no more designs than
    the Hessian.
  - T2: its median gap is no larger.
  - T3: its worst gap is no larger.
  - T4: it is more than 1e-4 worse in no more designs than the Hessian is.
  - T5: its net `verified` count is no lower.
- Cost: the median per-cell ratio is at most 1.5, and the total BFGS time is
  no larger than the Hessian's.
- R parity: `kink_route.py`.

## Reproduce

From a worktree, with `PYTHONPATH=<worktree>/src`:

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
D=research/laplace-kink-trust-constr-bfgs
for i in 0 1 2 3; do python $D/measure.py --shard $i/4 --out $D/results/holdout_$i.jsonl & done; wait
python $D/measure.py --export-r /tmp/rcells
Rscript research/laplace-shift-trust-constr-hessian/r_reference.R /tmp/rcells $D/results/r_reference.json
python $D/compare.py $D/results/holdout_*.jsonl --r $D/results/r_reference.json > $D/results/summary.md
python $D/details.py $D/results/holdout_*.jsonl > $D/results/details.md
PYTHONPATH=src:$D pytest tests/test_vcov.py -k SingularHessianFollowsR -p kink_route -v > $D/results/r_parity_kink_bfgs.txt
```

| File | Content |
|---|---|
| `measure.py` | Holdout designs on #259's harness |
| `compare.py` | The pre-registered criteria (`results/summary.md`) |
| `details.py` | The designs behind U3 and T5 (`results/details.md`) |
| `kink_route.py` | pytest plugin: Laplace kink fits on BFGS (R-parity gate) |
| `results/` | Raw records, summary, details, R reference, parity run |
