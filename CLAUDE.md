# CLAUDE.md

Python port of Hothorn's R `mlt` (Conditional Transformation Models). It fits a
monotone Bernstein transformation h(y|x) so that h(Y|X) follows a base
distribution F; the fitted model yields the CDF, density, quantiles, hazard and
samples. Reference: Hothorn, Möst & Bühlmann (2018), "Most Likely
Transformations"; R `mlt`, `basefun`, `tram`.

## Principles

1. **Correctness over cleverness.** Never simplify a formula without proving
   equivalence; no new algorithms or approximations without discussion.
2. **R is ground truth.** When mltpy and R disagree, mltpy is wrong until
   proven otherwise.
3. **Log space** for all probabilities, likelihoods and densities.

## Commands

```bash
pytest tests/ -x --tb=short          # + --cov=mltpy --cov-report=term-missing
ruff check src/ tests/ && ruff format src/ tests/
mypy src/mltpy --strict
sphinx-build -b html -W --keep-going docs/ docs/_build/html
```

A change is done only when all of these pass and `ruff format` changes nothing.
pytest runs in parallel (`-n auto --dist worksteal` in `addopts`); pass `-n 0`
for `--pdb` and for `research/` plugins that log fits to one file.

## Code standards

- Python ≥ 3.12 syntax. Full type hints; `Any` only when unavoidable, with the
  reason documented. Max line length 88.
- Public API: NumPy-style docstrings (Parameters, Returns, Raises, Notes with
  the math, Examples). It is exported only via `__all__` in `__init__.py`.
  Private modules start with `_`.
- Never use: `import *`, mutable defaults, `print()`, bare `assert` in library
  code, silenced exceptions.
- Errors: `ValueError` for bad math input, `TypeError` for bad types,
  `RuntimeError` for convergence failure. Each message states what was
  expected, what was received, and which parameter.
- Numerics:
  - `float64` throughout, never downcast.
  - Handle empty input, NaN propagation and shape mismatches.
  - Use `logsumexp`, `log1p` and `expm1`.
  - Every optimisation target has an analytical gradient; finite differences
    are only a test reference.
  - Enforce monotonicity with the linear inequality constraints under
    Numerical invariants, never by clipping or a nonlinear reparametrisation.
- Dependencies:
  - Hard dependencies are `numpy` and `scipy` only.
  - `matplotlib` and `pandas` are optional and lazy-imported.
  - No R at runtime.
  - New dependencies need discussion.

## Testing

- **Workflow:** write out the math, then the R reference script in
  `reference/`, then a failing test, then the implementation, then the
  commands above.
- **Required tests:** every public function gets parametrized tests covering:
  - the analytical happy path;
  - an R reference value;
  - edge cases (empty input, one observation, boundary values);
  - error cases;
  - numerical stability.
- **R comparisons:** `assert_allclose(result, r_ref, rtol=1e-6, atol=1e-10)`.
- **Reference data:**
  - `reference/generate_reference.R` writes `.txt` files.
  - `generate_auglag_reference.R` writes JSON (`input`, `expected`,
    `r_version`, `mlt_version`) to `reference/auglag/`.
- **Conventions:** use pytest fixtures, and mirror source files in test files.
  `ConvergenceWarning` is suppressed in tests, by `tests/conftest.py`: an
  ini `filterwarnings` entry naming an mltpy class imports mltpy before
  pytest-cov starts and hides its import-time lines from coverage (#307).
  CI fails below 95 % statement coverage.
- **Refactoring:** the suite stays green before and after each step. Delete a
  test only when its behaviour is removed on purpose, or when it is dead, an
  exact duplicate, or a strict subset of another test (same code path, equal
  or weaker assertion); the commit names the surviving test and says why.

## Module map

Each module depends only on those above it:

```
_spline.py      R's Hyman spline and approx for the qmlt inversion (#303)
variables.py    CensoredData, CensoringType, OrderedVariable
basis.py        Bernstein, LogBernstein, Ordinal, Polynomial, Legendre, Log,
                Intercept, OneHot, Interaction (a(y) ⊗ b(x))
_transformation.py  fitted transformation h(y|x), h', ∂h/∂θ at given θ;
                shift and interaction adapters, the θ splitters (#317, #320)
constraints.py  monotonicity / support row blocks and their reduction (#316)
_rows.py        FitRows: one fit's pins and Reduced row set, range LPs (#296)
likelihood.py   (negative_)log_likelihood + gradients, _get_dist
_kink.py        Laplace kink rows for the polish and the gate (ADRs 0008, 0018)
_convergence.py library gate verify and kink certificate verify_kink
                (ADRs 0015, 0018)
_auglag.py      PHR augmented Lagrangian (mirrors alabama::auglag)
_polish.py      active-set Newton polish of auglag fits (ADR 0008)
_attempt.py     Solvers, the solver calls a run makes and tests script (#329);
                Candidate and its ranking; finish_attempt: each attempt's
                candidate on every solver (#298, #328)
optimizer.py    OptimizerConfig, optimize(); per-fit problem and runs (#297)
_covariance.py  covariance(): ADR 0014 / 0010 rules on plain matrices (#322);
                sandwich, Wald, delta-method variance (#323)
_profile.py     profile_interval(): the ADR 0019 search for one coefficient,
                on a refit v → ℓ_p(v) or InnerFitFailure (#324)
model.py        ConditionalTransformationModel, MLT
tram.py         BoxCox, Coxph, Lehmann, Colr, Lm, Survreg, Polr
__init__.py     sole public surface
```

## Numerical invariants

- **Bernstein coefficients** are ascending (degree 0 → order), as in `basefun`;
  this is the opposite of `numpy.poly1d`.
- **Parameter layout:**
  - Shift: `theta_ = [theta_b | β | γ]`, with `p = order + 1`.
  - Interaction: `theta_ = [vec_C(Θ) | γ]` (Θ flattened row-major), with no β
    block; the matrix is exposed as `Theta_`.
  - Never slice `theta_[:p]` without an `InteractionBasis` guard.
  - `_transformation.py` is the single place where the layout is split
    (`fitted_transformation`, built on demand by the model's
    `_transformation()`, never stored; `_split_theta_scaled` and
    `_split_interaction_theta` for the likelihood and the interaction
    projection). `predict`'s shift path evaluates through it, quantiles
    included (one bisection for scaled and unscaled fits; R `qmlt`'s grid
    reads `h_0` from it, #318), as do `residuals`' Cox-Snell and deviance
    h and `confband`, which takes ∂h/∂θ and ∂h′/∂θ from it and builds no
    Jacobian of its own (#319); `simulate` inverts through `predict`.
    On the interaction layout `predict`, its per-row quantile bracket
    (`row_baseline`), `Theta_` and `gamma_` read it too (#320), as do the
    tram wrappers: `fitted_transformation`, the summary tables, `Lm`'s
    closed-form accessors and `Polr` (an `OrdinalBasis` is a shift basis
    with `p = K − 1`), whose `predict_proba` takes `x·β + offset` from
    `row_terms` and so validates `X` and `offset` as `predict` does (#321).
    The model's profile rows and bounds take `p`, `n_params` and `q_s` from
    it. `optimizer.py` builds the layout forward from the basis, `X` and
    `scaling` before any θ exists, and takes `p = basis.order + 1` there.
- **Monotonicity:**
  - Shift: `D θ_b ≥ 0`.
  - Interaction: `(D ⊗ I_q) vec(Θ) ≥ 0`, valid only for non-negative
    partition-of-unity x-bases.
  - γ is unconstrained.
- **Scaling:** `h = h_0(y)·exp(0.5·x_s·γ) + x_d·β`. The 0.5 is mandatory for R
  parity. γ matches R's sign. β is negated relative to `tram` where it fits
  `h − x·β` (`BoxCox`, `Lm`, `Survreg`, `Lehmann`, `Polr` with its `coef_`) and
  has R's sign for `Coxph`, `Colr` and plain `mlt::ctm`. Each wrapper declares
  `tram`'s `negative` in `_negative`, and `beta_` (from `tram._TramBeta`, the
  tram base and `Polr`'s) is β with R `tram`'s sign: compare it with R
  directly, never a hand-flipped slice of `theta_`. `Lm.coef_` stays on the
  `lm` scale and `Polr.coef_` keeps mltpy's sign.
- **Base distributions:** `_get_dist()` is the single source of truth.
- **Evaluation domain:** evaluate h without clipping using stable log-density,
  log-CDF, log-survival and interval formulas. Values, derivatives and scores
  describe the same parameters. Genuine zero probabilities and nonfinite
  evaluations raise explicitly; solver recovery penalties are never valid
  model likelihoods.
- **Interval censoring** uses `_log_diff_ndtr`; never `log(F(b) − F(a))`.
- **Quantiles:** found by bisection. The bracket is the ends of θ_b (shift) or
  h(a, x), h(b, x) per row (interaction). `simulate()` clips the uniform draws
  to `(1e-10, 1 − 1e-10)`. Right-censored shift fits without scaling, `Survreg`
  included, instead invert R `qmlt`'s grid in one routine
  (`model._invert_right_censored`, #301). The grid has 50 points on `[0, b]`,
  with `F = 0` at `y = 0`. `h_0` comes from the response basis on `[a, b]`.
  On `(0, a)` it is R's linear extrapolation from `a`, in `y` for
  `BernsteinBasis` and in `log y` for `LogBernsteinBasis`. Any other response
  basis raises `TypeError`. The grid is inverted as R's `.invf` does
  (#303): `_spline.hyman_spline`, then R's `approx`, with tied spline values
  merged by the mean of their `q`. A grid at most 1e-7 below its running
  maximum is replaced by it; a larger drop raises `InfeasibleParameterError`,
  where R stops on both.
- **Bernstein caches** (#219): `fit`, `confint` and `_optimize` (so also
  `optimize`) open a per-call `ContextVar` holder
  (`basis._bernstein_design_holder`; the outermost call owns it) for their
  `(B, dB)` entries and never read or write the global cache. Each fit's
  problem (#297) is built and dropped inside `_optimize`, so within the
  holder. The global assembled LRU, which serves everything else,
  holds at most 64 MiB of arrays plus key bytes and at most 32 entries, under
  a lock; there is no raw cache. Cached and held arrays are read-only. A new
  entry point that evaluates the likelihood repeatedly must open the holder,
  in a `with` block, not as a decorator: a decorator frame moves `stacklevel`
  warnings.
- **Problem and run** (#297): `_optimize_held` validates, builds the fit's
  frozen problem once (`_ShiftProblem` or `_InteractionProblem`, siblings)
  and dispatches. The problem holds the data-derived values (`n`, solver
  weights, reweighted design, `q_s`, `FitRows`, traits), read-only starts,
  the polish problems and kink gate; its stateless evaluations are methods.
  Every solver call gets a fresh `_Run` (resolved config, RNG, `_Search`,
  centred objective, perturbation, writable start, the polish it uses, the
  solvers it calls), and the four solver paths take `(problem, run)`. The
  ADR 0016 fallback reuses the problem with a new run. Nothing holds the
  problem or a run once `_optimize` returns: never a result, model, cache or
  module state. The solvers are a `_attempt.Solvers` pair (`minimize`,
  `auglag`; #329), read once from its `ContextVar` holder where `_Run` is
  built and nowhere else; every solver call goes through it, the SLSQP
  refinement's via `_ScipyContext.solvers`. Only tests set the holder, with
  the `script_solvers` fixture or `using_solvers`, never by patching a
  module's `minimize`; auglag's inner solve is scripted through
  `auglag_minimize(inner_minimize=...)`.
- **Censored designs** (#220, #300): every shift fit (so each profile refit
  too, and the ADR 0016 fallback shares its fit's) builds one
  `likelihood._CensoredDesign` from its basis and data, in `_optimize_held`;
  `_ShiftProblem.build` takes its basis and data from it and the problem
  holds it. It is validated once, at build, and holds the
  evaluated rows (a `_Point` on the exact path, else the censoring
  `_Groups`), each group's positive-weight rows and their slices of the
  bounds, `X`, `offset`, `scaling` and `weights`, the truncation rows, and
  its censoring's kernels, chosen at build. It is the shift path's
  likelihood evaluator: `log_likelihood`, `nll`, `nll_and_grad` and
  `hessian` take `(θ, dist)`, the fit's base or `_LAPLACE_SMOOTH_OPS` for
  the kink polish. Every evaluation of a fit (objective, true NLL, polish,
  Hessian, gate, kink) reaches it only through the problem, never a cache,
  model or result. Its `score_rows` and `intercept_scores` take the same
  `(θ, dist)` (#326): `_likelihood_kernels` is the shift path's one
  censoring dispatch, and each censoring's per-row ∂ℓ/∂h exists once
  (`_exact_neg_score`, `_tail_score`, `_interval_derivatives`), so the
  gradient is minus the sum of the weighted score rows. The solver-weight evaluations use the problem's one
  `design.reweighted(obj_weights)`: it shares the slices and re-slices only
  the weights, or rebuilds (and revalidates) where rescaling zeroed a
  subnormal weight. The private `_*_from_dist` dispatchers and the public
  `score_matrix` and `intercept_score` build a design per call. A
  new fit-like path that evaluates the likelihood repeatedly builds one
  design and calls it.
- **Interaction design** (#327): every interaction fit builds one
  `likelihood._InteractionDesign` in `_optimize_held` (with `X`; without it
  the inputs are validated there and the fit refuses the missing `X` after
  the option checks); `_InteractionProblem.build` takes its basis and data
  from it. It is validated once, at build, whatever the weights, and holds
  the inputs and the positive-weight rows of `a(y)⊗b(x)`, `a'(y)⊗b(x)`,
  `weights`, `offset` and `scaling`. `log_likelihood`, `nll`,
  `nll_and_grad`, `hessian` and `score_rows` take `(θ, dist)`; each keeps
  its own summation, and `score_rows` uses `_exact_neg_score`, so minus
  their sum is the gradient. The problem holds `design` (caller's weights:
  `original`, `true_nll`) and `obj_design = design.reweighted(obj_weights)`
  (solver objective, polish problems, `hessian`, `solver_true_nll`, which
  the trust-constr undefined-start probe calls, as on the shift path).
  Both designs satisfy the private `_LikelihoodDesign` Protocol, and one
  builder, `_polish_problem`, makes both problems' polish problems. The
  public `log_likelihood`, `negative_log_likelihood`, `hessian` and
  `score_matrix` build a design per call.
- **Library gate** (`_convergence.verify`): `verified` needs the residual
  gates and a constraint qualification at every activity threshold: LICQ
  (full-rank active Jacobian, checked first and unchanged) or, only where it
  fails, MFCQ (independent equality and pin rows, LP margin t* ≥ 1e-3). A
  rank-deficient point without MFCQ is `inconclusive`. Exponential ordinal
  cutpoints keep the rank veto. The floor and LP are the
  library's own, never shared with `tests/_solver_checker.py` (ADR 0015).
  `verify` and `verify_kink` screen a point with `_feasible_rows` and take
  their evidence from one threshold loop, `_sweep` (#332), which gives no
  verdict. Once LICQ fails at some threshold, `verify` reads MFCQ at every
  one (ADR 0015, Decision 3) and `verify_kink` only where LICQ fails
  (ADR 0017, Decision 4): keep that difference.
- **Kink certificate** (ADR 0018, `_convergence.verify_kink`): on a Laplace
  fit with a positive-weight exact row, a feasible point that does not pass
  the smooth gate and has a movable, positive-weight exact row at
  `|h| ≤ 1e-6` gets the kink certificate's verdict, whatever `config.polish`
  is. At each activity threshold τ such rows with `|h| ≤ τ` are kink rows,
  with weights in `[−1, 1]`; the rest keep their signed gradient on top of the
  smooth part `_LAPLACE_SMOOTH_OPS`. `verified` needs the residual gates and
  LICQ, else MFCQ, on the constraint rows only, at every τ. Residual failure
  at every τ is `rejected`; mixed thresholds, no constraint qualification or
  a failed solve is `inconclusive`. A movable row whose sign is unresolved at
  roundoff makes the point `inconclusive` if its `|h| > 1e-8`, and otherwise
  bars a smooth pass. `verification["certificate"] == "kink"` marks the
  verdict; no consumer reads it. First-order only, and it does not certify
  the covariance. Nothing is shared with the test side's `certify_kink`.
- **auglag** (the default solver): a stall above the absolute projected
  stationarity/gap tolerance is nonconvergence (ADR 0006). Fitted-value parity
  alone does not establish convergence.
- **auglag polish:** every auglag attempt is polished, inside the attempt, by
  null-space Newton on its active set (ADR 0008). It stops on a negligible
  Newton step, never on a gradient tolerance. Only a converged polish proposes
  a candidate, which competes with the attempt's raw point under the restart
  ranking. That candidate is what the failure-retry stop test, the ranking and
  the search records judge; nothing is polished after selection.
- **Attempt's candidate** (#328): `_attempt.finish_attempt(raw, start, ctx)`
  turns each raw result, auglag's (`_AuglagContext`) or SciPy's
  (`_ScipyContext`), into a frozen `Candidate`: full θ, the raw message and
  status, the stages that moved θ, and auglag's diagnostics at it.
  `_restart_loop` takes candidates and ranks them by `score_candidate` on the
  fit's `true_nll` and `gate`. `active_set_polish` and `_candidate_rank` are
  called in `_attempt` only, so a test patches each there. `_build_result`
  alone builds the `OptimizationResult`, the all-fixed one included. A rank is
  a `CandidateRank` (#333): certificate class, then original NLL, read by name.
  Where auglag's polish differs from SciPy's is on the context
  (`polishes_unusable`, `diagnostics_at`), not in `_polish`.
- **Kink-aware polish** (ADR 0008, amendment of 2026-12-08): on a Laplace
  fit with a positive-weight exact row, every usable attempt of every solver
  (SciPy after the SLSQP refinement) is polished with kink rows (movable,
  positive-weight exact rows, `_kink.laplace_kink_rows`) held at `h = 0`.
  It runs on the smooth part `_LAPLACE_SMOOTH_OPS`, and each kink multiplier
  is boxed, `|λᵢ| ≤ wᵢ/W`. Where the plain polish would not run, a candidate
  holding no kink row is not offered. Censored-only Laplace and every other
  fit keep the plain polish bit for bit.
- **auglag solver fallback:** an auglag fit on the shift path with a walled
  row (exponential base, not `OrdinalBasis`, a positive-weight interval or
  left-censored row) whose search yields no verified candidate, or no
  usable one, falls back to trust-constr, unless `solver_fallback=False`.
  The fallback is the direct trust-constr fit on the resolved config; its
  point competes under the restart ranking, a tie keeps auglag's, and
  `OptimizationResult.solver` names the winner (ADR 0016).
- **trust-constr barrier:** every attempt with the exact objective Hessian
  starts at `initial_barrier_parameter = 1e-6` on `F`, whatever `tol`. That
  includes interaction fits without support rows, on the design's `hessian`.
  BFGS attempts (exponential interval censoring, interaction support-row
  designs, interaction Laplace, an undefined start NLL) keep SciPy's default
  (ADR 0012).
- **trust-constr polish:** fits with observation-wise exponential support
  rows polish each attempt whose point is usable, whatever its raw status,
  with the auglag polish on full θ (pins as equality rows) and its candidate
  rule. When it proposes no accepted candidate, the SLSQP refinement
  (≤ 1000 rows) is the fallback; every other SciPy fit keeps that
  refinement. trust-constr fits without support rows (Laplace kink fits
  aside) also get the polish, but only on attempts the refinement skips: a raw
  failure, no `max_iter` budget left, or more than 1000 rows
  (`_refinement_skips`, shared with `_refine`). Interaction
  support-row designs stay on BFGS (ADR 0012). This routing, the kink-aware
  polish's and the warm start's live only in `_attempt.finish_attempt`,
  which both SciPy paths call on every attempt with their `_ScipyContext`
  (#298).
- **Warm starts and profile jumps** (ADR 0012, Decision 10; ADR 0019): on
  trust-constr a caller's `theta_start` (profile refits only), polished on its
  active set, competes with attempt 0's point: a better certificate class, or
  an NLL lower by more than 1e-8 per unit weight. Profile `confint()` treats as
  inner-fit failures a refit at `θ̂_j` more than 1e-4 nats per unit weight short
  of ℓ̂ (or with `f > 0`), and a root where `f` jumps: `f < −0.1` just inside
  it, on a bracket about 1e-9 wide. Smaller jumps and jumps before the root
  stay silent (documented). A refit starts only from θ̂ with entry j pinned;
  continuation from solved refits was measured and rejected (ADR 0019).
- **Profile bracket search** (ADR 0019, Decisions 5–9; `_profile.py`, whose
  refit the model's `_profile_loglik_at` adapts): a failed bracket
  point, whatever the inner-fit failure, makes the search bisect between it
  and the last point with `f ≤ 0`, at first θ̂_j, whose refit must succeed.
  Doublings and bisections share 24 points. So no failed refit lies between
  θ̂_j and a returned endpoint, and a successful retreat does not warn. A
  retreat that finds no `f > 0` is an inner-fit failure; `±inf` means that
  no refit failed. A failure inside the root search and "better solution
  found" are never retreated from.
- **Exponential base:** the support rule is `h(lower|x_i) ≥ −offset_i`
  (ADR 0005).
- **`InteractionBasis`** supports exact data only; combined with scaling it is
  experimental. Its observed information is closed form over
  `[vec_C(Θ) | γ]` (`_InteractionDesign.hessian`, #118): the eager
  `hessian_`, the active-set polish, trust-constr (no support rows, not
  Laplace) and `vcov()` use it; `_hessian_interaction_fd(design, θ, dist)`
  is a test reference only. On the Laplace kink `h = 0` it takes `ψ' = ψ = 0`, as the
  shift path does (R's `.mlt_hessian_exact` puts `c = -1` there).
- **Truncated fits** (a positive-weight row with a finite truncation bound)
  default to a K = 5 search with seed 0; all other fits default to K = 1
  (ADR 0007). Exploration starts use a spawned stream, so failure retries
  never depend on K. When every positive-weight response is exact, the
  package start is R's data-driven start (`.mlt_start`, solved as BVLS),
  pinned and projected, with the linear start as start 2 and perturbations
  around the data-driven start; otherwise, or if that projection is
  infeasible, it is the linear start (ADR 0013). Verification stays anchored
  at the linear start.
- **Covariance:** a matrix is singular when R's `solve()` refuses it (LAPACK
  1-norm reciprocal condition number below machine epsilon), not only when
  `np.linalg.inv` raises. A singular Hessian gets the active-set form on the
  binding rows (`mu / W > 1e-8`, `_covariance.binding_rows`) if that is not
  singular, else R `vcov.mlt`'s ridge `H + 1e-6·I`, then `2e-6·I`,
  with R's warning; never a pseudoinverse (ADR 0014). An accepted bordered
  matrix `K` is evaluated as `F Fᵀ`, `F = Z C⁻ᵀ` (`Z` the null space of the
  binding rows from a full QR, `ZᵀHZ = C Cᵀ`), so a zero variance never rounds
  negative; an indefinite `ZᵀHZ` keeps `inv(K)[:n, :n]`. `vcov()` then
  refuses (`RuntimeError`), in every `regularize` mode, any strictly
  negative diagonal entry of the returned matrix, as R `vcov.mlt` does: no
  tolerance, no eigenvalue test, fixed rows (exactly 0) pass. These rules
  live in `_covariance.covariance` (#322), which returns a `Covariance`
  (`matrix`, `form`, `ridge_message`, `refused`) and never warns. `_vcov`
  alone calls it, emits R's ridge warning and raises the refusal with the
  fit's verdict; every consumer (SEs, Wald `confint`, sandwich, `wald_test`,
  `confband`, the profile seed) goes through `_vcov`, and no other library
  code calls `covariance()`. No public consumer calls another or a private
  twin (#323): each emits its fit warnings, calls `_vcov` once from its own
  body (so R's ridge warning reaches its caller) and takes the sandwich,
  Wald statistic and delta-method variance from the module (`sandwich`,
  `wald`, `delta_method_variance`). Profile `confint()` alone does not inherit
  the refusal: where `_vcov` raises `_VcovRefusedError`, or with
  `refuse_ridge=True` `_VcovRidgedError` for R's ridge, the bracket is
  seeded with `1e-4·max(1, |θ̂_j|)` and nothing warns (Decisions 11–12).
  On a Laplace fit with a positive-weight exact row (`positive_exact_rows`)
  the Hessian omits the `|h|` terms, so every public covariance consumer,
  but not profile `confint()`, emits one `UserWarning` per call whatever
  the verdict; numbers, ridge and refusal do not change (Decision 13).
- **Fixed coefficients** (set by `lower`, `upper` or `fixed_params`, plus
  any basis coefficient squeezed between two equal ones, Decision 9, plus,
  on a fit with exponential support rows and a pin, any coefficient whose
  feasible range is at most `1e-8·max(1, |c|)` wide, Decisions 10 and 12;
  `_rows.FitRows`, built once per `_optimize_held` call, is the single
  source; every result carries a copy of its pins as
  `OptimizationResult.fixed_coefficients`, which the model reads for
  `_fixed_idx_`, `n_free_params_` and `_profile_bounds`, never deriving
  them again, #299) are not estimated (ADR 0010). The range comes from
  HiGHS LPs per coefficient over monotonicity, the support rows and the
  pins; scaled support rows enter through their tangent relaxation in
  (θ0, β, δ = θ0·γ_R), whose ends are valid but may be slack. A forced
  basis coefficient takes its right fixed neighbour's value, a forced β the
  range midpoint, and a forced γ (only on scaled rows with θ0 fixed below 0;
  a pass that forces θ0 runs once more) `d/a`. A row, linear or scaled,
  that only a forced pin makes constant is checked at the gate's normalised
  tolerance 1e-8, not exactly. auglag's scaled increment solve boxes every
  pinned θ0, β and γ at its value. `vcov()` is `P (Pᵀ H P)⁻¹ Pᵀ` over the
  free coordinates in
  every `regularize` mode, with exactly zero fixed rows and columns and the
  `(p+q, p+q)` shape kept; `confint()` gives `[nan, nan]` on a fixed row for
  both types, with no refit and no warning; a profile refit keeps every
  fixed coefficient, and the bracket of a free coefficient stops at an end
  `c` of its range (its nearest fixed basis neighbour; on fits with
  support rows its LP feasible range, Decisions 11–12), which is the endpoint
  when the likelihood ratio at `c` is below χ²₁. θ̂_j past an end by at most
  `1e-8·max(1, |c|)` starts the search from it, a zero SE on an end seeds
  the far side with `1e-4·max(1, |θ̂_j|)`, and a failed refit at an end makes
  the search bisect inward, as at any bracket point (ADR 0019); `wald_test()` refuses a row on
  fixed coefficients only; `n_free_params_`, AIC and BIC exclude them. A
  constraint row whose non-zeros all fall on fixed coefficients is checked
  at their values (`ConstantRowError`, a `ValueError`, before solver setup)
  and dropped. `FitRows` keeps the Reduced row set true by construction: the
  gate, the polish and every solver path take their rows from one instance
  (`.matrices`, `.scipy(solver)` without the pin rows SciPy removes), so
  `_A_ineq_` and `mu_ineq` describe it, and a boundary row on a pinned
  coefficient is dropped on every path. When the pins cover every coefficient, `optimize()`
  evaluates the pinned point on every solver with no solver run, and the
  gate certifies it (Decision 8). SciPy never sees an empty free vector.

## Where the detail lives

- `docs/adr/0001`–`0019`: interaction basis, scaling, scaling × interaction,
  auglag stall, exponential support rule, objective translation invariance,
  truncated search default, auglag active-set polish, convex KKT certificate
  for test-side acceptance, fixed-coefficient inference, MFCQ certificate for
  test-side acceptance, trust-constr initial barrier and active-set polish,
  data-driven start for truncated fits, singular Hessians and R's ridge, MFCQ
  in the library gate, trust-constr fallback for walled exponential auglag
  fits, kink certificate for test-side acceptance of Laplace kink points, kink
  certificate in the library gate, profile intervals on likelihoods with several
  maxima.
- `docs/dev/implementation-notes.md`: solver dispatch, the tram / Polr /
  profile-CI details, the scaling API, the exponential per-path map and
  test-side acceptance (strict verdict, convex KKT certificate, MFCQ
  certificate and kink certificate).
- `docs/examples/01`–`07`: worked notebooks.
- Verify numerical claims against the code and the independent likelihood oracle.

## Agent skills

### Issue tracker

Issues live in GitHub Issues. See `docs/agents/issue-tracker.md`.

### Triage labels

Use the default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, and `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

This is a single-context repo. See `docs/agents/domain.md`.
