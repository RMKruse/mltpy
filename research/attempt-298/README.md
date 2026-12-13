# Finishing a SciPy attempt in one place: bit-for-bit parity (#298)

#298 moves what happens to an SLSQP or trust-constr attempt after `minimize`
returns into `src/mltpy/_attempt.py` (`finish_attempt`, `_AttemptContext`).
It is a refactor: fitted results must not change at all. This folder holds
the evidence. The base is `a67df80` (`git archive`); each step was run on a
snapshot of its tree.

## Tools

- `fit_log.py`: a copy of `research/problem-run-297/fit_log.py` that also
  records each fit's raw status and raw success. For each *outermost*
  `optimizer._optimize` call it logs θ, the original log-likelihood and the
  search records as raw bytes, plus verdict, solver, seed, counts, message,
  raw status and raw success; and every library-gate call
  (`mltpy.optimizer.verify`: θ bytes, verdict).
- `diff.py BEFORE AFTER --noise RERUN`: a copy of
  `research/problem-run-297/diff.py`. Per test, in call order, every field
  must be identical (not the seed an unseeded fit draws). Tests that differ
  between two runs of the base are listed as noise.

Run with `PYTHONPATH=<tree>/src:research/attempt-298 FIT_LOG=<f>.jsonl
pytest tests/ -p fit_log`, each run on a fresh file.

## Results (2026-12-13, Apple M5 Pro, Python 3.13)

Two base runs differ on 78 tests, the same nondeterministic tests as in #297
(unseeded seed replays, hypothesis, `test_trust_constr_objective_hessian`,
`test_rank_deficient_exponential_polr_fit_stays_inconclusive`,
`test_verbose_warns_on_non_convergence`, ...).

- **Step 2, the pure move** (`5be58d5`): 2,567 tests compared, 9,655 fits,
  48,651 gate calls: **0 moves**; the after run differs from the base on
  exactly the 78 noise tests.
- **Step 3, `finish_attempt` on both paths**: 2,125 tests compared, 9,215
  fits, 47,393 gate calls: **0 moves**, apart from the same 78 noise tests.
  Tests in one run only are the replaced routing tests (base:
  `test_refinement_routing`, 80; `test_polish_runs_where_the_refinement_does_not`,
  360; both stub `minimize`) and the new ones (`test_routes_hand_finish_attempt_their_context`,
  60; `test_stage_text_reaches_the_solver_message`, 4). Two
  `test_interaction_scipy_omits_empty_rows` cases failed in that run (their
  stand-in problem lacked `support_rows`); after the fix, a rerun of the file
  matches the base on all 8 of its logged tests.
