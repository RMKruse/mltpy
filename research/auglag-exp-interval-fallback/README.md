# auglag on high-order exponential interval designs: cause, R, and the trust-constr fallback (#248)

Evidence for [auglag misses the MLE on high-order exponential interval designs](https://github.com/RMKruse/mltpy/issues/248)
([ADR 0016](../../docs/adr/0016-trust-constr-fallback-walled-exponential.md)), part of
[Optimizer correctness remediation: implementation umbrella](https://github.com/RMKruse/mltpy/issues/176).
"Before" is `v0.6.0` at `cde4100`; "after" is the #248 change. Designs are
#211's pre-registered grid (`../trust-constr-start-remeasure/out_of_matrix.py`),
and every point is judged by the test checker's `accept` (strict verdict,
convex KKT certificate, MFCQ certificate).

## Cause

On the witness `["linear", 20, 1, 0, 1000, "neg", "interval", 0]`, auglag never
leaves its start (first attempt, `polish=False`):

- The linear start puts every support row `h(a|x_i) + offset_i ≥ 0` on its
  bound. At order 20 `h` is nearly flat near `a = 0` and the smallest interval
  ends at `y = 0.0028`, so `min_i h(u_i|x_i) + offset_i = 2.6e-4` at the start.
- Past `h(u|x) ≤ 0` an interval row's likelihood is `−inf` (R's `pexp`,
  ADR 0005 #164), and the objective returns the finite infeasibility penalty
  with a zero gradient.
- The NLL gradient pushes `θ_b[0]` down (∂F/∂θ_b[0] = 7.57). PHR exerts no
  force at `μ = 0`, so L-BFGS-B's first trial (step 0.92 in max norm) lands
  past the wall. More–Thuente interpolation against the zero-gradient penalty
  alternates `1.3e-10` steps with a bracket that shrinks by about ⅔ per two
  evaluations (0.92, 0.036, 0.018, …, 7.5e-4); a valid step is below about 3e-4.
  The line search exhausts `maxls = 20`: `nit = 0`, `ABNORMAL`.
- The outer loop repeats the identical solve and reports "Inner solver
  stalled"; every failure retry fails the same way.

## R (`r_witness.R`, `results/r_witness.txt`)

R 4.6.1, mlt 1.8.4, alabama 2025.1.0, on four witnesses (orders 20, 20 with zero
offset, 10 and 3). R `mlt` has no support rows, so its own fit is a different
problem: it ends 1.6e-3 to 2.8e-3 mean NLL *below* mltpy's optimum with
`h(a|x) < 0`.

| Fit | o20 neg | o20 zero | o10 neg | o3 neg |
|---|---:|---:|---:|---:|
| R auglag from mltpy's linear start, gap | −2.8e-3 | +5.9e-3 | **+1.41** | **+1.41** |
| R explicit support rows, mltpy start, gap | +1.2e-4 | +8.3e-5 | +2.3e-3 | −1.6e-9 |
| R explicit support rows, R start, gap | +1.2e-4 | +1.2e-4 | +2.4e-5 | +4.6e-9 |

Gaps are mean NLL minus trust-constr's accepted point. "Explicit support rows"
is `alabama::auglag` on mlt's own `logliki`/`scorei` with mltpy's rows as `hin`
(BFGS inner, plain backtracking). R's default `mltoptim()` is a chain, auglag
then spg then nloptr; on the order-3 design R's own start is outside the
likelihood's domain, and auglag and spg both fail at their first evaluation.

## Variants on the 24 designs, and the fix (`variants.py`, `summarise.py`)

| Run | Designs | Accepted | converged | Fallback ran | Worst gap | Max s |
|---|---:|---:|---:|---:|---:|---:|
| before: base | 24 | 0 | 0 | 0 | +1.12e+00 | 7.5 |
| before: rho1 | 24 | 4 | 4 | 0 | +9.14e-01 | 12.7 |
| before: rho10 | 24 | 10 | 10 | 0 | +5.93e-01 | 6.7 |
| before: rho100 | 24 | 8 | 8 | 0 | +6.08e-01 | 10.2 |
| before: maxls60 | 24 | 12 | 12 | 0 | +4.64e-01 | 36.4 |
| before: rstart | 24 | 11 | 11 | 0 | +1.34e-02 | 6.5 |
| before: slsqp | 24 | 24 | 24 | 0 | +3.92e-13 | 0.4 |
| after: the 24 | 24 | 24 | 24 | 24 | +2.49e-14 | 9.1 |
| after: the other 408 | 408 | 408 | 408 | 0 | +1.91e-14 | 6.7 |

`rstart` is auglag from R's data-driven start (`r_starts.R`). On the other 408
designs the largest mean-NLL change against #211's auglag record (`e155e03`)
is 1.4e-14.

## Test suite

Every `optimize()` fit of the suite (6,780) was logged before (`cde4100`,
exported with `git archive`) and after. The fallback ran on none. All 34
walled Bernstein-path auglag fits verify before and after. The only differences
are fits that draw a fresh seed per run (`random_state=None`, unverified fits'
failure retries), Hypothesis examples, and the `RuntimeError` subclass
`_NoUsableCandidate` in place of `RuntimeError`.

## Rerun

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=src
D=research/auglag-exp-interval-fallback
.venv/bin/python $D/export.py /tmp/rwit \
  '["linear",20,1,0,1000,"neg","interval",0]' '["linear",20,1,0,1000,"zero","interval",0]' \
  '["linear",10,1,0,1000,"neg","interval",0]' '["linear",3,1,0,1000,"neg","interval",0]'
Rscript $D/r_witness.R /tmp/rwit o20_q1_s0_n1000_neg_0 o20_q1_s0_n1000_zero_0 \
  o10_q1_s0_n1000_neg_0 o3_q1_s0_n1000_neg_0
.venv/bin/python $D/variants.py base $D/jobs_24.json /tmp/before_base.jsonl   # on cde4100
.venv/bin/python $D/variants.py new <grid jobs> /tmp/after.jsonl
.venv/bin/python $D/summarise.py
```

`rstart` needs `export.py` and `r_starts.R` on the 24 designs first and the
start directory as the fourth argument. `results/ref_211_nll.json` holds #211's
per-design mean NLL for trust-constr and auglag.

**Environment:** Python 3.13, NumPy 2.5.4, SciPy 1.18.1, Apple M5 Pro arm64,
macOS 26, one BLAS thread.
