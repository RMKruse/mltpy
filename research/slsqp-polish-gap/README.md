# SLSQP attempts the refinement skips: should they get the active-set polish? (#264)

Evidence for [#264](https://github.com/RMKruse/mltpy/issues/264) on map #176.
ADR 0012 Decision 6 (#258) gave trust-constr fits without support rows the
active-set polish on the attempts the SLSQP refinement skips: a raw failure, no
`max_iter` budget left, or more than 1000 constraint rows (`_refinement_skips`).
The question: should SLSQP-solver attempts that the refinement skips get it too?
Today nothing polishes an SLSQP attempt.

No library code changed. One rule was measured against the base `bcd638b`
(`git archive bcd638b src`):

- **The rule**, `rule.patch`: on every SLSQP fit, shift and interaction, with
  Laplace and support-row fits included, the polish runs on an attempt exactly
  when `_refinement_skips` holds. This is Decision 6's trigger. It builds the
  shift polish problem for SLSQP and drops the trust-constr guard on the
  interaction trigger.
- A pre-agreed fallback, "raw failure or no budget only", would have run only
  if the rule failed criterion 4 on its > 1000-row branch alone. It was not
  needed.

Measured on `v0.6.0` at `bcd638b`, Apple M5 Pro, macOS 26.6.2 arm64, Python
3.13.13, NumPy 2.5.4, SciPy 1.18.1, Accelerate with
`VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`, `random_state=0`, package start and
default search. Base and rule ran concurrently, corpus and grid alike. Each
JSONL result records its environment.

## Pre-registered criteria (agreed with RMKruse before measuring)

These are the same four criteria as #258:

1. No fit leaves `verified` (library gate) or `accept` (test checker: strict,
   convex KKT or MFCQ).
2. No fit verified on both trees has a verified F worse than the base by more
   than 1e-4 per unit weight; every |ΔF| above 1e-9 is listed.
3. Every R-parity test passes at its existing tolerance (full suite).
4. Cost: the candidate's median fit time is at most 1.5× the base's in every
   cell; per-case slowdowns above 1.5× (and 0.05 s) are listed.

Gains (fits that move into `verified` or `accept`) are reported, not required.

## Corpora

- **Shift corpus**: all 302 designs of #180's solver corpus (`corpus.py`,
  adapted from #258's). Six of its support-row designs (3 shift, 3 interaction)
  have n > 1000, so the rule's branch above 1000 rows is covered without an
  added cell. One change from #258: a shift-path Laplace fit counts as
  nonsmooth to the checker only on the kink, with the Richardson gradient
  (#259). Support-row fits with n = 1000 also exceed 1000 rows once the
  monotonicity rows are counted. `compare.py` therefore scopes them as
  "support rows, n ≥ 1000".
- **Interaction grid**: #255's 192 configurations (`grid.py`, a wrapper
  around `research/interaction-trust-constr-hessian/measure.py` that fits on
  SLSQP and logs polish events).
- **Witness design**: #255's 4×2, n = 1000, max-extreme-value interaction fit
  under 8 data seeds on SLSQP, with auglag as the F reference (`witness.py`).
- **Test suite**: once per tree with `research/mfcq-library-gate/verdict_log.py`,
  diffed per test by `research/interaction-trust-constr-hessian/suite_verdicts.py`.

## Findings

| | Shift corpus (302) | Interaction grid (192) | Witness, 8 seeds | Suite |
|---|---|---|---|---|
| C1: fits leaving `verified` or `accept` | 0 | 0 | 0 | 0 (checker verdicts identical) |
| C2: verified F worse by > 1e-4 | 0; 287 bit-identical, 15 better by ≤ 2.1e-13 | 0, all bit-identical | 0, bit-identical | — |
| C3: R parity | — | — | — | holds; 126 failures, none R parity |
| C4: median ≤ 1.5× per cell | passes, worst ×1.25 | passes, ≤ ×1.12 | — | — |
| Gains | none | none | none | only in tests that starve SLSQP |

**Shift corpus** (`results/compare_corpus.txt`).

- In scope (248 fits, 6 of them contract probes that raise on both trees):
  every fit is bit-identical. The polish ran on 2 attempts (raw status 8,
  truncated K = 5 exploration starts) and was not accepted.
- Laplace (39 fits): bit-identical, and the polish never ran. The 28
  unverified Laplace fits have no skipped attempt.
- Support rows, n ≥ 1000 (15 fits): above 1000 rows the refinement skips every
  attempt, raw successes included. The polish ran on 39 attempts and was
  accepted on 36. All 15 stay verified and accepted. F moves by at most
  −2.05e-13 per unit weight. The cost is ×1.25 on the n = 1000 shift cell and
  ≤ ×1.05 elsewhere.
- At `bcd638b`, SLSQP has 5 raw-failure attempts in 669 on the corpus, and all
  five fits verify through another attempt. The "16 raw-failure rejected fits"
  that #264 cited come from the #180 campaign on older code.

**Interaction grid** (`results/compare_grid.txt`). Every SLSQP attempt on the
grid ends in a raw success with budget left and at most 1000 rows. The
refinement runs on all of them, the polish never runs, and all 192 fits are
bit-identical.

**Witness design** (`results/witness_*.jsonl`). SLSQP verifies all 8 seeds on
the base within 4.3e-13 of auglag's F, in about 0.01 s each. SLSQP has no
counterpart of trust-constr's `maxiter` gap here.

**Test suite** (`results/suite_*.txt`, `results/suite_verdicts.txt`).

- The base passes 7,511 tests, with 36 skipped. The rule fails 126.
  - 120 are the `slsqp` cases of `test_polish_runs_where_the_refinement_does_not`,
    which assert today's routing.
  - 6 pin SLSQP with `max_iter=1` or `2` so that a fit stays unconverged:
    `test_convergence_warning`, `test_verbose_warns_on_non_convergence`,
    `test_different_seed_different_theta`,
    `test_budget_one_draws_nothing_before_failure_retries` and both cases of
    `test_failure_retries_do_not_depend_on_the_budget`. The polish does not
    count against `max_iter`, so it rescues those attempts to `verified`.
- Checker verdicts are identical. Library verdicts move only from `rejected`
  to `verified`, and only in those starvation tests (plus extra gate calls on
  polish candidates in two passing tests, and Hypothesis example counts).

## Decision

Decided with RMKruse on 2026-12-07: **not adopted; SLSQP keeps the SLSQP
refinement alone.** The rule passes every criterion, but it has no witness.
Outside tests that starve SLSQP on purpose, no fit changes verdict, and F moves
by at most 2e-13. Adopting it would have cost:

- up to ×1.25 time on support-row fits above 1000 rows;
- the `max_iter` starvation that the suite's non-convergence tests rely on.

An SLSQP fit left unverified because of an attempt the refinement skipped would
reopen the question. Recorded as ADR 0012 Decision 8.

## Reproduce

From the repository root. Build the two trees with `git archive bcd638b src`
and apply `rule.patch` (`patch -p0`) inside one copy's root. Then, for each
`<tree>` and `<label>` ∈ {base, rule}:

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=<tree>/src
python research/slsqp-polish-gap/corpus.py <label> research/slsqp-polish-gap/results/corpus_<label>.jsonl   # a few minutes
python research/slsqp-polish-gap/grid.py --routes library --out research/slsqp-polish-gap/results/grid_<label>.jsonl   # ~1 min
python research/slsqp-polish-gap/witness.py <label> research/slsqp-polish-gap/results/witness_<label>.jsonl
PYTHONPATH=<tree>/src:research/mfcq-library-gate VERDICT_LOG=<log> pytest tests/ -q -p verdict_log
python research/slsqp-polish-gap/compare.py corpus results/corpus_base.jsonl results/corpus_rule.jsonl
python research/slsqp-polish-gap/compare.py grid results/grid_base.jsonl results/grid_rule.jsonl
```

## Files

| File | Content |
|---|---|
| `corpus.py` | Shift corpus runner on SLSQP: library verdict, checker `accept`, per-attempt polish and refinement events, timing |
| `grid.py` | #255's interaction grid on SLSQP, with polish events |
| `witness.py` | #255's witness design under 8 data seeds, SLSQP and auglag |
| `compare.py` | The four criteria per scope (in scope, Laplace, support rows with n ≥ 1000) |
| `rule.patch` | The measured rule against `bcd638b` |
| `results/*.jsonl` | Raw records per tree |
| `results/compare_*.txt` | Criteria reports |
| `results/suite_*.txt`, `results/suite_verdicts.txt` | Suite outcomes and the per-test verdict diff |
