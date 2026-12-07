# trust-constr fits without support rows: where should the active-set polish run? (#258)

Evidence for [#258](https://github.com/RMKruse/mltpy/issues/258) on map #176.
The question: should trust-constr fits **without** exponential support rows get
ADR 0008's active-set polish inside each attempt, as support-row fits have had
since #238 (ADR 0012, Decision 2 amended)?

No library code changed. Two candidate rules were measured against the base
`43862f2` (`git archive 43862f2 src`):

- **Rule (a)**, `rule_a.patch`: the support-row rule on every trust-constr fit.
  The polish runs first on every usable attempt, whatever its raw status, and
  the SLSQP refinement is the fallback when the polish proposes no accepted
  candidate.
- **Rule (c)**, `rule_c.patch`: on fits without support rows, the polish runs on
  an attempt only where the SLSQP refinement would not refine it. That is a raw
  failure, no `max_iter` budget left, or more than 1000 constraint rows.
  Support-row fits keep rule (a) unchanged.

Measured on `v0.6.0` at `43862f2`, Apple M5 Pro, macOS 26.6.2 arm64, Python
3.13.13, NumPy 2.5.4, SciPy 1.18.1, Accelerate with
`VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`, `random_state=0`, package start and
default search. Each JSONL result records its environment. Base and rule (a)
ran concurrently (corpus and grid), rule (c) alone. The timing ratios compare
runs under similar load.

## Pre-registered criteria (agreed with RMKruse before measuring)

1. No fit leaves `verified` (library gate) or `accept` (test checker: strict,
   convex KKT or MFCQ).
2. No fit verified on both trees has a verified F worse than the base by more
   than 1e-4 per unit weight; every |ΔF| above 1e-9 is listed.
3. Every R-parity test passes at its existing tolerance (full suite).
4. Cost: the candidate's median fit time is at most 1.5× the base's in every
   cell; per-case slowdowns above 1.5× (and 0.05 s) are listed.

Gains (fits that move into `verified` or `accept`) are reported, not required.
Rule (a) was the pre-registered candidate. Rule (c) was the pre-agreed fallback
measurement, run once rule (a) failed criterion 4.

## Corpora

- **Shift corpus**: all 302 designs of #180's solver corpus
  (`research/solver-mandatory-corpus`, `corpus.py`). The checker problem uses the
  independent likelihood oracle on the constraint rows of the library gate's
  final call, as in `research/mfcq-library-gate/cert_log.py`. Laplace is
  declared nonsmooth. 31 support-row fits, which the base already polishes, are
  the control. Of the rest, 232 are in scope (6 are contract probes that raise
  `NotImplementedError` on every tree) and 39 are Laplace.
- **Interaction grid**: #255's 192 configurations
  (`research/interaction-trust-constr-hessian/measure.py --routes library`):
  160 smooth-base and 32 Laplace configurations.
- **Witness**: #255's 4×2, n = 1000, max-extreme-value interaction fit, which is
  rejected after four `maxiter` attempts, under 8 data seeds (`witness.py`),
  with auglag as the F reference.
- **Test suite**: once per tree with `research/mfcq-library-gate/verdict_log.py`,
  diffed per test by `research/interaction-trust-constr-hessian/suite_verdicts.py`.

## Findings

| | Rule (a) | Rule (c) |
|---|---|---|
| C1: fits leaving `verified` or `accept` (all corpora) | 0 | 0 |
| C2: verified F worse than base by > 1e-4 | 0 (all ΔF ≤ 0; largest gain 6.9e-10) | 0 (all other fits bit-identical) |
| C3: test suite | 27 failures, all tests that assert today's routing | 7,071 passed, 36 skipped (as the base) |
| C4: median time ≤ 1.5× in every cell | **fails**: shift logistic ×2.07, exponential ×1.99, max-extreme-value ×1.80, Laplace ×1.85 (n = 10⁴); 19 fits listed | passes (≤ ×1.06) |
| Gains | the witness: `rejected` → `verified` | the same |

**Shift corpus.**

- Rule (a): no verdict moves. The polish ran on 442 in-scope attempts and was
  accepted on 346. The 226 verified fits move by at most 6.7e-11 in F, all
  downward (49 bit-identical).
- Without support rows a shift fit has few constraint rows, so the SLSQP
  refinement runs on every successful attempt, at any n, and already finishes
  the point. At n = 10⁴ the polish adds its Hessian and Newton steps, is often
  not accepted, and the refinement then runs anyway. That is criterion 4's
  failure, at most +0.3 s per fit.
- Rule (c): all 302 fits are bit-identical to the base, and only one in-scope
  attempt triggered the polish. On Laplace it ran 23 times and was never
  accepted.
- `compare_corpus_rule_{a,c}.txt`.

**Interaction grid.**

- Both rules turn the witness configuration from `rejected` (F 1.4071466779539)
  into `verified` at auglag's F (1.4071466772616), checker-accepted.
- Every `maxiter` attempt there gets no SLSQP refinement (it requires a raw
  success), and the polish converges from it.
- Rule (a) moves the 159 other smooth fits by at most 1.7e-10. Rule (c) leaves
  them bit-identical. Laplace is bit-identical under both rules.
- No cell is slower than ×1.07.
- `compare_grid_rule_{a,c}.txt`.

**Witness, 8 seeds.**

- Only #255's own seed (20261031) fails on the base. Both rules verify it at
  auglag's F, in 0.67 s instead of 2.64 s, because the failure retries end.
- The other 7 seeds already verify on the base. Rule (a) moves them by
  ≤ 1e-14 toward auglag's F, and rule (c) leaves them bit-identical.
- Which design fails is sensitive to its data (#238), so the class matters here,
  not the count: an attempt that stops on `maxiter` is never refined.
- `compare_witness_rule_{a,c}.txt`.

**Test suite.**

- Rule (c) leaves every checker verdict and every library verdict unchanged.
  The single per-test difference is the example count of the Hypothesis test
  `test_cdf_is_monotone_hypothesis` (66 → 72 `verified`).
- Rule (a) leaves every checker verdict unchanged. It adds library gate calls
  on the polish candidates in 69 tests (`suite_verdicts_rule_a.txt`).

## Decision

Decided with RMKruse on 2026-12-07: rule (c), with Laplace inside the rule.

- On trust-constr fits without support rows, the active-set polish runs on an
  attempt exactly when the SLSQP refinement would not refine it.
- It competes under ADR 0008's rule, as on support-row fits.
- Support-row fits are unchanged.

This is ADR 0012's third amendment, and "SLSQP refinement" is added to
`GLOSSARY.md`.

## Implementation rerun (#263)

The implementation (`_refinement_skips`, on `c2b711d`) was rerun with the
same commands and the same environment. `rerun_compare.py` pairs each record
with its `results/*_rule_c.jsonl` record. It checks every field but
`time_s`; contract-probe tracebacks are compared from their innermost library
frame.

- **Corpus, grid and witness**: 0 differences out of 302, 192 and 16
  records (`results/rerun_*_impl.txt`; raw records in `results/*_impl.jsonl`).
- **Suite**: 7,511 passed and 36 skipped (`results/suite_impl.txt`). On the
  parent, exactly the 94 new tests fail (`results/suite_impl_parent.txt`).
- **Verdicts**: no library or checker verdict moves outside the new witness
  test (`results/suite_verdicts_impl.txt`). The two Hypothesis tests whose
  example counts differ are run-to-run noise.

```sh
python research/trust-constr-polish-widening/rerun_compare.py results/corpus_rule_c.jsonl results/corpus_impl.jsonl
```

## Reproduce

From the repository root (in a worktree, `PYTHONPATH=<worktree>/src`). Build
the three trees with `git archive 43862f2 src` and apply `rule_a.patch` or
`rule_c.patch` (`patch -p1`) to copies of it. Then, for each `<tree>` and
`<label>` ∈ {base, rule_a, rule_c}:

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=<tree>/src
python research/trust-constr-polish-widening/corpus.py <label> research/trust-constr-polish-widening/results/corpus_<label>.jsonl   # ~3 min
python research/interaction-trust-constr-hessian/measure.py --routes library --out research/trust-constr-polish-widening/results/grid_<label>.jsonl   # ~7 min
python research/trust-constr-polish-widening/witness.py <label> research/trust-constr-polish-widening/results/witness_<label>.jsonl
python research/trust-constr-polish-widening/compare.py corpus results/corpus_base.jsonl results/corpus_<label>.jsonl
```

## Files

| File | Content |
|---|---|
| `corpus.py` | Shift corpus runner: library verdict, checker `accept`, per-attempt polish and refinement events, timing |
| `witness.py` | #255 witness under 8 data seeds, trust-constr and auglag |
| `compare.py` | The four criteria per scope (control, in scope, Laplace) |
| `rerun_compare.py` | #263: implementation rerun against the rule (c) records, field by field |
| `rule_a.patch`, `rule_c.patch` | The two measured rules against `43862f2` |
| `results/*.jsonl` | Raw records per tree |
| `results/compare_*.txt` | Criteria reports |
| `results/suite_*.txt`, `results/suite_verdicts_*.txt` | Suite outcomes and per-test verdict diffs |
