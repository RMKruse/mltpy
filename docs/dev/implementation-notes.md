---
orphan: true
---

# Implementation notes

Developer-facing notes on solver internals and on how individual feature paths
grew, moved out of the agent guide (`CLAUDE.md`) on 2026-11-01. They describe the
code as of `v0.6.0`; when they disagree with the code or with an ADR, the code and
the ADR win. Design decisions live in `docs/adr/`; this file only keeps
the operational detail that has no ADR of its own.

## Solver dispatch (`optimizer.py`)

`OptimizerConfig.solver` defaults to `"auglag"`: the PHR augmented Lagrangian in
`_auglag.py`, which mirrors R `mlt`'s `alabama::auglag` for the closest
reference-implementation parity. `"slsqp"` and `"trust-constr"` remain opt-in
alternatives behind the same `OptimizerConfig`.
The inner solver intentionally differs: mltpy defaults to L-BFGS-B, while the
pinned alabama 2025.1.0 / mlt 1.8-4 reference stack defaults to BFGS.

`optimize()` is a thin validate-and-dispatch shell. It fails fast on the base
distribution, validates the inputs, and builds the fit's frozen problem once
(#297): `_ShiftProblem` or `_InteractionProblem`, which hold the rows, the
prepared designs, the solver weights, the read-only starts, the polish
problems and the kink gate. Every solver call then gets a fresh `_Run`: the
resolved config, the RNG, the `_Search`, the centred objective, the
perturbation, a writable copy of the start and the polish it uses. The four
solver paths take `(problem, run)`:

- `_optimize_auglag`: shift basis, PHR;
- `_optimize_scipy`: shift basis, SLSQP / trust-constr;
- `_interaction_auglag` / `_interaction_scipy`, dispatched by
  `_optimize_interaction`.

The ADR 0016 fallback reuses its fit's problem with a fresh trust-constr run.
Nothing holds a problem or a run once `_optimize` returns.

All four solver paths share `_restart_loop`. It first runs every exploration
start of the search budget `OptimizerConfig.search_budget` (K):
`theta_init`, then the starts in `_Search.perturbed`. `_optimize` resolves
the `"auto"` defaults first (`_resolve_search`, ADR 0007): a truncated fit
(`_is_truncated_fit`: a positive-weight row with a finite truncation bound)
gets K = 5 and seed `_DEFAULT_SEARCH_SEED = 0`; every other fit gets K = 1
and a fresh recorded seed. Solver paths read the resolved values only through
`_resolved_budget` and `_search_rng`. `fit()` raises
`CompetingSolutionsWarning` when `distinct_verified_objectives ≥ 2`. No start ends exploration
early. Only when none of them is verified do failure retries go through
`perturb_fn` up to `max_restarts`. A `LinAlgError` is caught and that attempt
skipped. SciPy's own arithmetic can also overflow: from a finite gradient of
3.4e143 on a far excursion, trust-constr's BFGS matrix reaches 2.5e141, its
conjugate-gradient products overflow, and the next triangular solve raises a
bare `ValueError("array must not contain infs or NaNs")`. `_minimize`
(`_attempt.py`) wraps every `minimize` call of the SciPy paths and the SLSQP
refinement (`run.solvers.minimize`: SciPy's, or the one a test scripted,
#329), and raises exactly that message as `LinAlgError`,
chained, so the attempt is skipped like any other
(#282). It does the same with an `InfeasibleParameterError`, which only the
exact-Hessian callback can raise there: trust-constr keeps the constraints only
through its slacks, so an iterate can break monotonicity, where the objective
returns its finite penalty but no Hessian exists (#284, shift and interaction
paths). Rerunning such an attempt on BFGS instead was measured on the 130 calls
(30 profile, 100 `fit()`) that raised the error in a replay. Every verified fit
was the same, 2 more of 464 profile sides were found, and the calls took 1.5
times as long, so it was not adopted. Every other `ValueError` propagates. Every candidate is rescored using
original NLL and the independent gate in full model coordinates, including restored pins.
Candidates with nonfinite original NLL or a failed final feasibility check are
excluded. `_candidate_rank` orders verified candidates first, then finite,
feasible but unverified candidates, using original NLL within each class. The
rank is a `CandidateRank` (#333), which orders by its `CertificateClass` and
then its NLL and is read by name (`verified`, `usable`, `nll`).
Backend results and raw statuses are kept separately from verification.

Only verified convergence ends failure retries early. Raw success with a
`rejected` or `inconclusive` certificate consumes the remaining attempts.
The budgets are unchanged. If none verifies, the best finite, feasible point is
returned with `converged=False`; if none is usable, `RuntimeError` names the
attempt count and last failure. There is no fallback fitted solution. The
raise is the private subclass `_NoUsableCandidate`, so the solver fallback
below can catch it without catching any other `RuntimeError`.

**auglag's trust-constr fallback** (ADR 0016, #248). An auglag fit on the
shift path with a *walled row* (`_walled_fit`: exponential base, not an
`OrdinalBasis`, and a positive-weight interval-censored or left-censored row)
falls back to trust-constr when its whole restart loop has no verified
candidate or no usable one, unless `OptimizerConfig.solver_fallback=False`.
Such a row's likelihood is `−inf` (R's `pexp`, #164) or undefined once
`h(u|x) ≤ 0`, which at high order lies only about 1e-4 (in `h`) past the
support rows of the linear start. PHR keeps the rows soft, so the first trial
of the inner L-BFGS-B lands there and its line search stalls at the start
(`nit=0`, `ABNORMAL`). `_optimize` then calls itself with
`solver="trust-constr", solver_fallback=False` on the resolved config: the
fallback is the direct trust-constr fit, bit for bit under an integer seed.
`_solver_fallback` ranks the two points with `_attempt.outranks` (a tie keeps
auglag's) and sets `OptimizationResult.solver`, `search` (auglag's records),
`fallback_search` (trust-constr's) and a `solver_message` that names both.
Every other fit sets `solver = config.solver` (`None` when every coefficient
is fixed) and is otherwise unchanged. Profile refits go through `_optimize`
and get the same rule.

Exploration starts (#208, contract: decisions 3–8 of #184) are drawn before the
solver path runs, when each `_Run` is built (`_Run.shift`,
`_Run.interaction`), from a child generator spawned from the fit's RNG (`_exploration_rng`, #209). Spawning
leaves the fit's own stream untouched, so the failure retries after K starts
draw exactly the K = 1 retries; with a shared stream, starts shifted the
retries, and one corpus fit lost the retry that verified it. Start `k + 1` is `center + r_k·z`, `z ~ N(0, I)` over all of θ, with
`r_k` cycling through the audit radii `0.1, 0.1, 1, 1`. The shift projection
(`_project_shift_start`) sets every pin, sorts θ_b and clips it between the
θ_b pins, and, when θ_b has no pin, raises θ_b by the smallest shift that
satisfies the exponential support rows. The interaction projection takes
column-wise running maxima and lifts columns to the support floor. A start is
accepted when the gate's normalised row violation (`primal_violation`) is at
most 1e-12; after 100 rejected draws it is recorded as not run. K = 1 draws
nothing, so failure retries consume the RNG exactly as before (the K = 1 fits
are bit-identical to the single-start loop). The package start always runs, as
before, without a feasibility check of its own. `_Search.records` holds each
start's radius, point, status and original NLL; `OptimizationResult.search`
summarises them as `SearchDiagnostics`. The five-start default for truncated
fits, its warning and its fixed default seed are #209 (ADR 0007).

The package start (#239, ADR 0013) is the *linear start* (`_initial_theta`)
except on a truncated fit whose positive-weight responses are all exact
(`_uses_data_driven_start`; zero-weight rows do not count, scaled and
interaction fits never qualify). There `_optimize` computes the
*data-driven start*, R's `mlt:::.mlt_start` before any lift
(`_data_driven_start`): the weighted ECDF of the exact responses
(`_weighted_ecdf`, normalised by its last cumulative sum so the largest
response gets exactly 1), `Z = DistOps.ppf_log_p(min(0, log P)) − offset` with
nonfinite rows dropped, and R's QP
`min ‖√w (M θ − Z)‖² + 1e-8 ‖θ‖²` s.t. `D θ_b ≥ √eps`, `M = [B(y) | X]`,
solved exactly as BVLS (`scipy.optimize.lsq_linear`) in the increments
`θ_b = cumsum(δ)`, `δ_k ≥ √eps`. Weights are the original, not unit-sum,
weights, as R's ridge sees them. R's quadprog retry loop and `coneproj`
fallback are not ported. The start then goes through `_project_shift_start`
(pins, monotone clip, parallel lift onto exponential support rows) and the
1e-12 start feasibility check; when no row has a finite `Z`, the least squares
fails, or the check fails, the linear start is the package start and nothing
else changes. With a data-driven package start the exploration set is the
data-driven start, then the linear start (radius `0.0`, its pins set), then
`_draw_starts(center, K − 1, …)` around the data-driven start, so the radii
start the cycle from `0.1`; the child stream is spawned exactly as before.
Failure retries perturb `theta_init`, the data-driven start. A caller's
`theta_start` (profile refits) replaces the package start and adds no linear
start. The verification anchor stays the linear start. The reference values
are `reference/mlt_start/` (`generate_mlt_start_reference.R`, all seven
links); evidence is in `research/truncated-data-driven-start/`.

The `random_state` plumbing and the `ConvergenceWarning` semantics are shared by
all paths. With `random_state=None`, `optimize()` draws a fresh integer seed
without mutating the caller's config and records it as
`OptimizationResult.random_seed` (also available on `model.result_`). Passing
that seed as `OptimizerConfig(random_state=...)`, with the same data and other
settings, replays the fit including its restarts on the same platform. Explicit
integer seeds are also recorded; supplied NumPy generators are used directly
and report `random_seed=None` because their state is not captured.

The auglag paths also report `n_outer_iter` and `kkt_residual` on
`OptimizationResult`; both are `None` for the scipy solvers. With `verbose`,
`_restart_loop` warns of each attempt that is not verified, with the
candidate's message and raw success, on every path (#328; the interaction paths
used to omit it).

`OptimizerConfig.max_iter` and `.tol` apply only to SLSQP / trust-constr; auglag
has its own outer and inner budgets in `AugLagOptions`.

Every fit backend and auglag's active-set polish minimises `F = NLL / W`, with
`W = sum(weights)` (or `n` without weights). Objective values, gradients,
Hessians use unit-sum weights, including
interaction fits, scaled fits and pinned refits. Absolute stopping thresholds
and auglag's penalty updates therefore act on the same objective scale under
a uniform weight multiplier. SLSQP previously minimised `n * F`: an explicit
`tol` now bounds changes in `F`, so callers requiring the former accuracy may
need a smaller value. The SciPy default is now `tol=1e-12`; trust-constr uses
it for both `gtol` and `xtol`, but not for its initial barrier (ADR 0012; see
below).

The fit-scoped auglag defaults use `rho_init=0.1` (`1` for exponential
interaction support rows), `outer_tol=feas_tol=1e-10`, `theta_tol=1e-12` and
inner `gtol=1e-12`, `ftol=0`, `maxiter=500`. Zero function tolerance avoids
premature relative-function exits that degrade support feasibility and multiplier
accuracy after centering. This balances penalty curvature
against the mean objective and retains reference precision. Standalone auglag
defaults and explicitly supplied `auglag_options` are unchanged. Saved outer
iterates prefer feasibility before KKT residual, so a pin-violating iterate
cannot displace a feasible one solely because its mixed residual is smaller.

**Finishing an attempt** (#298, #328). What happens to an attempt after its
solver returns is decided in one place, `_attempt.finish_attempt(raw, start,
ctx)`: on auglag the active-set polish (below); on SLSQP and trust-constr the
SLSQP refinement, the active-set polish, the kink-aware polish, or nothing, and
on trust-constr the warm start's competition. It returns the *attempt's
candidate*, a frozen `Candidate`: full θ, the solver's raw message, success and
status, `n_iter`, the text of each stage that moved θ (`message` joins them)
and, on auglag, its diagnostics at θ. `_restart_loop` takes candidates and
scores each with `score_candidate` on the fit's `true_nll` and `gate`, so no path
adapts its solver's result type. `_build_result` is the one place that builds
the `OptimizationResult` from the selected candidate, the pinned point of an
all-fixed fit included; it restores auglag's multipliers to NLL units.

Each path builds one frozen context per run, with `true_nll` and `gate` on
full θ, `W` and the polish and kink polish problems. auglag's `_AuglagContext`
adds `reevaluate`, and overrides the two points where its polish differs
(#333): `polishes_unusable`, so an unusable raw point is polished too and the
raw point is scored only after a converged polish has moved it, and
`diagnostics_at`, auglag's diagnostics at the polished θ. A SciPy path's
`_ScipyContext`, built after the path's own
coordinate handling, adds `polish`, `max_iter` and `tol`; the objective, `jac`
and constraints in solver coordinates (pins eliminated and support rows sparse
on the shift path); `to_full` / `to_free` (the identity on the interaction
path); `support_rows`; the run's `solvers`, for the refinement; and the
caller's start on a trust-constr fit with `theta_start`. Per-attempt
setup (the exact Hessian or BFGS, the barrier, the sparse options, BFGS on an
undefined start NLL) stays with each path. `_InteractionProblem.support_rows`
is `nonneg_lower`: an interaction fit always has `X`, the exponential base
refuses `q_s > 0` there and nothing is pinned, so the exponential base always
brings one support row per observation. The rules below are
`finish_attempt`'s.

With `polish=True`, a raw SciPy success gets one SLSQP refinement using the
same `F` callbacks and the remaining per-attempt iteration budget. Resetting
SLSQP's curvature avoids a measured false success after an early nearly flat
Bernstein step; refining trust-constr removes the small-problem sparse-route
parameter drift in the weight sweep. The polished point competes with its
original using `_candidate_rank`, so a cheaper unverified point cannot displace
a verified one, and a verified point can replace a cheaper unverified one.
The polish's raw success does not determine eligibility. Rejected refinement
iterations still count; accepted messages retain both stages and the original
backend's status. `polish=False` skips the refinement.
Dense SLSQP refinement is limited to at most 1000 constraint rows; larger
systems retain the sparse backend's point and budget. The 100,000-row probe
exposed a >90-second dense refinement.

trust-constr fits with observation-wise exponential support rows (the routes
that select CSR Jacobians, below) run the active-set polish first (ADR 0012),
inside each attempt (`finish_attempt`). It runs whenever the attempt's point is a
usable candidate, whatever the raw status; an infeasible point is not
polished, because `F` cannot be evaluated there. It solves on full θ: the
gate's `ConstraintMatrices` (the problem's `rows.matrices`) with every `fixed_params` pin
as an equality row, although the SciPy route eliminates the pins, and the
scaled support rows as the nonlinear block. The polished θ maps back to the
free vector, so the pins hold exactly. `_polish_problem` builds this
problem once per fit from the fit's solver-weight design, in
`_ShiftProblem.build` and `_InteractionProblem.build` alike, for auglag and
trust-constr; on the interaction path the design's `hessian` is the closed
form (#118, #327).
Only a converged polish proposes a candidate, and `_polish_competes` (auglag's
rule too) ranks it against the raw point with ADR
0008's allowance `W·(price + 1e-12)`. An accepted polish keeps the raw status
and success, and its message names both stages. When the polish proposes no
accepted candidate, the attempt falls back to the SLSQP refinement above (ADR
0012, amended). From a point whose support rows all sit 1e-4 to 1e-3 off their
boundary, no row enters the polish's 1e-6 working set and the local Newton
polish can stall, where a fresh SLSQP solve on at most 1000 rows still
converges. Above 1000 rows the fallback is skipped as before, which is where
the polish matters.

trust-constr fits without support rows, shift or interaction, run the same
polish on exactly the attempts the SLSQP refinement does not refine (ADR
0012, Decision 6). Laplace kink fits are the exception: they take the
kink-aware polish on every attempt (below). The attempts the refinement skips
are: a raw failure such as `maxiter`, no
`max_iter` budget left, or more than 1000 constraint rows.
`_refinement_skips` is that predicate, shared with `_refine` so the two
cannot drift apart. Every trust-constr run therefore carries the polish
problem. An attempt the refinement does refine is not
polished, because the refinement already finishes the point there and the
polish would only add its Hessian and Newton steps (×1.8–2.1 median cost on
shift fits at n = 10⁴, #258). When the polish proposes no accepted candidate,
`_refine` still runs but returns the raw point. On #255's witness every
attempt stops on `maxiter`, so the polish is what verifies the fit.

For every attempt and polish, `_convergence.py` verifies the
actual returned point independently of backend status. It recomputes the
original, unpenalised NLL and analytical gradient, using `gradient / W` for
stationarity. Canonical linear/equality rows have fixed scales
`max(1, abs(rhs), sum(abs(row)))`; nonlinear rows use
`max(1, abs(g(anchor)), sum(abs(J(anchor))))` at the common anchor, the
linear start (with pins restored; ADR 0013 keeps it on data-driven fits), never at the returned point. Pins and support rows are
included. No projection or extra solve changes the returned parameters.

Verification requires normalised primal violation <= `1e-8`, negative
inequality multiplier part <= `1e-8`, stationarity infinity norm <= `1e-6`
and the **sum** of absolute multiplier/slack products <= `1e-6`. Multipliers
are independently refitted by BVLS at slack thresholds `1e-8`, `1e-7`, `1e-6`,
with free equality multipliers and nonnegative inequality multipliers.
Failed refits and mixed threshold verdicts are inconclusive.

The smooth gate and the kink certificate (below) share everything up to the
verdict (#332). `_feasible_rows` screens the point: finite θ, then row values,
then the primal violation. `_sweep` is the one loop over the thresholds: active
rows, ranks, BVLS residual gates and MFCQ margins. A certificate passes it the
objective's side of the stationarity equation at each threshold and where MFCQ
is read. `_sweep` gives no verdict; `verify` and `verify_kink` each apply their
own ADR's rule to what it returns. Every threshold's record holds the `ranks`.

A point is verified only under a **constraint qualification** at every
threshold, recorded as `verification["constraint_qualification"]` (ADR 0015):

- **LICQ.** The active Jacobian `[Cᵀ | J_activeᵀ]` has full column rank under
  the audit's rank tolerance and its 10x/0.1x perturbations. Rank is checked
  before BVLS, threshold by threshold; this path is unchanged since before
  ADR 0015, apart from the recorded `"LICQ"` and `ranks`.
- **MFCQ**, only where LICQ fails at some threshold (`_read_mfcq`). The
  residual gates are fitted at all three thresholds, over every active row,
  and must pass at each; the equality and pin rows must have full rank; and
  the margin `t* = max{t : a_i·d ≥ t on the active canonical rows, C d = 0,
  −1 ≤ d ≤ 1}` must be at least `_MFCQ_FLOOR` = 1e-3 at each threshold. The
  LP (HiGHS, feasibility tolerances 1e-10) runs in the null space of `C`, once
  per distinct active set; t* is recomputed from its direction. A failed LP,
  dependent equality rows, a small margin or a residual failure leaves the
  point `inconclusive` (never `rejected`), with every failure in the reason.
  The record adds `t_star` per threshold, and per-threshold `t_star` and
  `lp_status`; ranks are diagnostics.

The MFCQ path is open to every objective smooth on its feasible set (ADR 0011's
class). `_verify_point(smooth_class=False)` keeps the rank veto for
exponential ordinal cutpoints (`Polr(distribution="exponential")`), whose
support rows do not keep them off the h = 0 kink. A Laplace point on
the kink is judged by the kink certificate (below), which has its own
constraint qualification. The floor, LP and row
normalisation are the library's own: they equal the test checker's values
(`MFCQ_FLOOR`, `LP_OPTIONS`) but are not shared, so the test-side certificate
stays independent. The composition mirrors the checker's `accept` minus the
convex certificate, so a library-verified point is one the checker accepts
whenever library and oracle derivatives agree. A verified point under MFCQ
ends the failure retries, ranks as verified, counts towards
`CompetingSolutionsWarning`, passes the profile-refit gate and gets no #229
warning; no consumer distinguishes the two qualifications.

**Constant rows (ADR 0010 Decision 7, #232).** A constraint row whose
non-zeros all fall on fixed coefficients (`FitRows.pins`) takes
one value wherever the pins hold, so it holds everywhere or nowhere on the
feasible set. `FitRows.shift` checks each such row at the fixed values
(`_ConstraintParts.reduced`), exactly, and drops it: an exact presolve that leaves the feasible set unchanged, as R's
`.mlt_setup` drops rows whose `ui` columns all belong to `fixed` (without
checking them). A violated one raises `ConstantRowError`, a `ValueError` naming
the row, its form, the bound and the value, from `_optimize` before solver
setup; pins that break monotonicity among themselves still get the earlier
`_validate_parameter_pins` message. The rule covers monotonicity rows, linear
support rows (θ0 fixed, plus every β with a non-zero covariate) and scaled
support rows, which are constant once θ0 and their β are fixed and either
`c_0 = 0` or their γ are fixed (`_fixed_only_support_rows`). Since #296 one
`_rows.FitRows`, built once per fit by its problem builder, holds the reduced row
set; the gate and start checks, `_optimize_auglag` and `_optimize_scipy` take
their views from it, so `_A_ineq_` and `mu_ineq` describe it. A `lower` /
`upper` boundary row on a coefficient that a pin row already fixes is dropped
on every path (auglag kept both before #296, a duplicate equality row). Before, an active
constant row, such as `0 ≥ 0` between two equal adjacent fixed coefficients or
`θ0 ≥ 0` under `lower=0` on an exponential fit, was dependent on the pin rows
and the gate returned `inconclusive` on all three solvers; profile refits at a
fixed neighbour's value failed the same way. The increment-coordinate auglag
route (scaled exponential) keeps the bounds `δ_k ≥ 0` and `θ_b[0] ≥ 0` of
dropped rows: the pins are only PHR equality rows there, the bounds keep the
subproblem bounded (#114, #161), and the pins imply them. Only the rows that
remain receive bound multipliers (`mono_rows`). A profile refit whose pin
violates a constant row, such as θ0 below the exponential support floor, is an
inner-fit failure, as when its solvers found no usable candidate. Fits without
a constant row are bitwise unchanged: a replay of 51 such fits (669 outputs,
including pinned fits, profile intervals, scaled, censored, truncated and tram
fits) matches `c430653`; the unequal-pins fit `{2: 2.3, 3: 2.5}`, whose row
`θ3 − θ2 ≥ 0` is a satisfied constant, moves by at most 3.6e-9 (relative).

`result.converged` is true only for a verified certificate. `raw_success`,
`raw_status` (the selected SciPy attempt's code before polish), and
`solver_message` retain backend termination; `verification` stores the separate
verdict, reason and raw/normalised residual evidence. A backend failure may
verify, and a backend success may fail verification. The production gate uses library
derivatives; the separately maintained, calibrated test oracle checks their
mathematical validity. This is first-order convergence, not full audit
acceptance, second-order sufficiency or global optimality.

**Kink certificate (ADR 0018, #279).** On a Laplace kink fit the smooth gate
does not apply where a movable positive-weight exact row sits at `h = 0`:
`sign(0) = 0` can make it reject a true minimum (`|t| + 0.5t`) or accept
through a chosen zero slope. The library then issues the kink certificate
(`_convergence.verify_kink`). `optimizer._verify_point` takes a `KinkGate`, the
fit's kink candidates (`_kink.laplace_kink_rows`, the polish's own) with
`∇F_s`, the gradient of the smooth part (`_LAPLACE_SMOOTH_OPS`). It is built
whatever `config.polish` is. `kink_point` evaluates the candidates: `h`,
`w∇h/W`, which rows are movable (`∇h` non-zero on a free coefficient) and which
signs are unresolved (`|h|` within `LaplaceKinkRows.roundoff`, the γ_m bound on
its summation error). A feasible point with a finite NLL is judged in this
order:

1. An unresolved row with `|h| > 1e-8` makes it `inconclusive`, with a reason
   starting `unverified: unresolved roundoff`. Both gates need that row's sign.
2. A smooth pass with every sign resolved is `verified`, as before.
3. Any other point with a kink row at τ = 1e-6 gets the certificate's verdict.
4. Any other point keeps the smooth verdict.

At τ ∈ {1e-8, 1e-7, 1e-6} the kink rows are the movable candidates with
`|h| ≤ τ`. The smooth gradient is `∇F_s + Σ sign(hᵢ) wᵢ∇hᵢ/W` over the other
candidates, whose signs step 1 has settled. One BVLS solve fits it over
`[Cᵀ | J_activeᵀ | −(wᵢ∇hᵢ/W)ᵀ]` with kink weights in `[−1, 1]`, under the
smooth gate's residual tolerances. A constraint qualification is needed on the
constraint rows only: LICQ, or at a threshold where it fails MFCQ with
`t* ≥ _MFCQ_FLOOR` and independent equality rows. All gates passing is
`verified`. Residual gates failing at every τ under a constraint qualification
is `rejected`. Mixed thresholds, no constraint qualification or a failed solve
is `inconclusive`. Unlike the smooth gate, which calls every rank-deficient
failure `inconclusive`, this one rejects a failure at every τ under MFCQ,
as ADR 0018, Decision 5 says. It also reads MFCQ only at the thresholds where
LICQ fails (ADR 0017, Decision 4), where the smooth gate reads it at all three
(ADR 0015, Decision 3). The active sets are nested and t* can only fall as rows
join, so in exact arithmetic both readings qualify the same points. They differ
in which margins are solved for and recorded, so neither ADR was reopened
(#332).

The record has `certificate = "kink"` (absent on a smooth verdict), and per
threshold `kink_rows` (observation indices), `kink_weights`, `ranks` and, where
LICQ failed, `t_star` and `lp_status`. A row that pins make constant is not a
candidate. Its `|h|` term's gradient is dropped from `∇F_s` too: it lies in the
span of the pin rows, whose multipliers are free, so every residual is the
same and only `lambda_eq` differs. Zero-weight rows and censored zero endpoints
are never candidates.

No consumer distinguishes the certificates. A kink-verified start ends the
failure retries, ranks with smooth verified points by F, counts towards
`CompetingSolutionsWarning` and passes the profile-refit gate. Nothing is
shared with the test checker's kink certificate (Test-side acceptance), which
stays the independent check. The covariance of a kink fit stays invalid,
verified or not, and warns (ADR 0014, Decision 13).

Raw auglag diagnostics describe the returned θ (#204). `_kkt_state` is the
single evaluation used both by the outer loop and by `auglag_reevaluate`. It
returns the KKT residual with the multipliers `(λ, μ, ρ)` in force, and the
updated estimates `λ − ρh(θ)` and `max(0, μ − ρg(θ))` that the residual's
stationarity term certifies. Those estimates are what the result reports.
Inner `success=False` is counted, not fatal. An inner `LinAlgError` stops the
run with its own message, and `_restart_loop` then sees an ordinary
unconverged attempt. Both paths set `initial_barrier_parameter` only alongside
trust-constr's exact Hessian. Interaction support-row designs run on BFGS, so
they take SciPy's default barrier; on BFGS a small barrier left the audit's
exponential offset case infeasible. SciPy's default barrier leaves interaction
support rows barrier-biased instead, which the active-set polish removes
(ADR 0012).

The active-set polish (`mltpy._polish`, ADR 0008) runs inside every auglag
attempt (#228), in `finish_attempt` (#328), which `_auglag_search` calls on
each raw result, on every route: shift,
interaction, the increment-coordinate scaled-support path, pinned fits and
profile refits. It works on the θ-coordinate problem: every row of the fit's
`ConstraintMatrices`, including the nonlinear scaled support block and the rows
the increment solve carries as bounds. Its objective is `F` itself, which
raises `InfeasibleParameterError` outside the domain; it never sees the
solver's recovery penalty. The Hessian is the solver-weight design's
`hessian`, the closed form on both paths (`_CensoredDesign`,
`_InteractionDesign`), on `F`. Only a converged polish is
offered. `_polish_competes` compares it with the attempt's raw point using
the restart ranking, allowing its NLL to exceed auglag's by `W·(price + 1e-12)`
within a class. A raw point that cannot be scored ranks as unusable, so a usable
polish replaces it; a nonfinite raw θ is not polished. The accepted point's raw
diagnostics are then re-evaluated as the next outer iteration would, with the
polish's multipliers in force. On the scaled exponential route, this happens in
increment coordinates through the closure that `_increment_auglag` returns
(`_linear_auglag` returns every other route's). The
attempt's candidate, raw or polished, is what the failure-retry stop test, the
ranking, `_Search.records` and so `CompetingSolutionsWarning` judge; nothing is
polished after selection. `raw_success` and the message keep the selected
attempt's raw auglag status, and an accepted polish's message names both stages.

On a *Laplace kink fit* (a Laplace fit with a positive-weight exact row), the
polish is kink-aware (ADR 0008, amendment of 2026-12-08, #274).
`mltpy._kink.laplace_kink_rows` builds the kink candidates: the movable,
positive-weight exact rows, with `h(θ)`, its Jacobian and, on scaled designs,
its curvature. Each candidate is weighted by the solver's unit-sum weight, so
its multiplier box `|λᵢ| ≤ wᵢ/W` is its weight inside `F`. A row that pins make
constant is not a candidate. The polish objective is the smooth part,
`likelihood._LAPLACE_SMOOTH_OPS`. It is the library's own Laplace kernels with
every positive-weight exact row's `w|h|` dropped (`DistOps.smooth_part`), so
`F_s` and `F` share one code path and the sign of `h` is never recomputed.
`_polish` adds the off-working-set candidates as linear pieces `wᵢσᵢhᵢ` on a
fixed side `σᵢ`. A step that would cross `hᵢ = 0` is cut there and the row
joins the working set. A kink row whose bounded least-squares multiplier
reaches its box is released, to the side the release direction points to.
`PolishResult.kink_working` and `multipliers_kink` report the held rows;
`working` stays the inequality rows. auglag passes this problem in place of
the plain one. On SLSQP and trust-constr, `finish_attempt` runs it on every
usable attempt after the SLSQP refinement (`_refine`). On an attempt where the plain polish
would not run, a candidate that holds no kink row is not offered
(`require_kink_rows`), so a point the refinement finished stays put. The
stage text names the kink rows held. Censored-only Laplace fits and all
other fits take the plain polish, unchanged bit for bit.

Candidate scoring, reported log-likelihood, observed information, row scores
and profile likelihood ratios retain the original weights. Auglag multipliers
are restored to original NLL units; `kkt_residual` and `rho_final` remain on
the solver's `F` scale. Active covariance tests multipliers divided by `W`,
so a uniform weight multiplier does not change the active rows.
Valid solver values are centered at their first valid evaluation; that fixed
reference is shared across restarts and polishing. Undefined trials return a
fixed finite recovery signal and cannot set the reference. Standalone auglag
also centers its inner objective, and the stall stationarity/gap tolerance is
absolute (ADR 0006). Reported likelihoods and candidate scores remain uncentered.
The independent gate evaluates the original, uncentered objective.

On the shift path, trust-constr receives `likelihood.hessian` as its objective
Hessian (#166), evaluated with the objective's weights, offset and scaling.
With `fixed_params`, it reconstructs the full θ and returns the free/free
block. Every attempt with the exact Hessian starts at
`initial_barrier_parameter = 1e-6` on `F` (`_TRUST_CONSTR_BARRIER`, ADR 0012),
whatever `tol`. A small barrier matters because exact curvature can otherwise
meet the gradient stopping rule before SciPy's default barrier (0.1) has
decayed (#166). It used to be `.tol` and followed `tol` to 1e-12 (#201). With
a negligible barrier nothing centres SciPy's slacks, which start at
`max(−1.5·c(x₀), 1)`, and from a strictly feasible start the iterate can leave
`F`'s domain and end with status 4. 1e-6 is the smallest tested barrier at
which no frozen #210 start loses feasibility; it has no derivation. Exponential
interval censoring retains BFGS because Newton steps at its `h(lower) = 0`
support kink can stall at the initial θ. The decision and before/after sweep
are in `research/trust-constr-hessian/README.md`.

Interaction trust-constr on a design without exponential support rows receives
the closed-form `_InteractionDesign.hessian` (#118) as its objective Hessian, the
same callable the active-set polish uses (`polish_problem.hess`, on `F`'s
mean-weight scale), with the same fixed barrier (ADR 0012, Decision 5). On
160 smooth-base configurations it matched BFGS on every verdict but one, which
it won, agreed in verified `F` to 1.4e-10 and ran 1.9–3.5× faster
(`research/interaction-trust-constr-hessian/`). Two interaction routes retain
BFGS. On designs with exponential support rows an exact Hessian makes the
Newton iterates leave the support (ADR 0012, Decision 4). On Laplace the
closed form puts ψ' = 0 off and on the kink, so Newton's model has no
curvature in `h`, and that route landed at a clearly worse `F`
(`_InteractionProblem.exact_hessian` is `False`).

On both paths an attempt starting at an undefined NLL also retains BFGS and its
original barrier options, so the finite objective penalty can recover from, for
example, a fixed parameter making the initial derivative zero. Where only a
later iterate is undefined, the attempt fails and the next one runs (#284).

When observation-wise exponential support rows are present, trust-constr uses
CSR Jacobians for every constraint block and pins
`factorization_method="AugmentedSystem"` (#210). This prevents SciPy's barrier
subproblem from allocating a dense slack block quadratic in the number of rows;
an optional scikit-sparse installation cannot change the selected factorization.
The switch covers shift linear rows, scaled nonlinear rows and interaction
support rows, with no sample-size threshold. Shift constraints convert after
fixed-parameter reduction, and a fallback to BFGS retains the sparse options.
Nonlinear constraint Hessians remain dense parameter-sized matrices. The
single-row intercept/scale-only simplifications and all non-exponential fits
keep their existing dense constraints and options. This changes representation,
not the feasible set. Numerical estimates can move at the stopping tolerance.
The resource tier, `research/sparse-support-acceptance/run.py`, runs each fit in
an isolated worker under an external RSS monitor. At `19f04f9` the 36 n = 10,000
memory-limit cells stay under 170 MiB and 9 s, and the test checker accepts
every returned point (convex KKT and MFCQ certificates). The scaled n = 10,000
probe stays under 174 MiB and returns an MFCQ-certified point. An n = 100,000
shift fit stays under 780 MiB. Until the library gate applied MFCQ (ADR 0015,
#247) it called these all-active points inconclusive on rank and reported
`converged=False`, so every failure retry ran: the n = 100,000 fit took four
attempts of about 22 s each (89 s, at the harness's 90 s kill). Since #247 the
library verifies all 36 cells and the scaled probe under MFCQ; the
n = 100,000 fit returns after one attempt in 26.5 s at 818 MiB, and the
interaction cells with `max_restarts=3` take 2.9 s instead of 8.4–9.4 s
(`research/mfcq-library-gate/`).

Auglag can report `converged=False` on degenerate active sets even when θ
matches R to many decimals. The stall exit requires projected stationarity and
the duality gap below absolute tolerances `1e-6` and `min(1e-6, outer_tol)`,
respectively (ADR 0006).
Fitted-value parity alone does not establish convergence.

Unless the data-driven start applies (above), the shift-basis optimiser starts
from the linear start `np.linspace(0, 1, p)`, lifted onto pins and support rows.
On failure it restarts from perturbed points projected back onto the
feasible set.

## Censoring dispatch (`likelihood.py`)

Both `likelihood.py` and `optimizer.py` dispatch on `CensoringType`. The private
`_ll_*` and `_grad_*` functions in `likelihood.py` each handle one censoring
type. `negative_log_likelihood(gradient=True)` returns `(nll, grad)`, which scipy
uses directly as the `jac=True` objective.

## tram convenience layer (`tram.py`)

`BoxCox`, `Coxph`, `Lehmann`, `Colr`, `Lm` and `Survreg` are thin `MLT` subclasses
built on `_TramModel`; the survival models also mix in `_SurvivalMixin`. Each
hard-codes its censoring and base distribution and adds domain methods such as
`fitted_transformation`, `survival` and `hazard`.

`_TramModel.__init__` builds every wrapper's model (#331). It makes the response
basis from `order` and `support`, the class attribute `_response_basis`
(`BernsteinBasis`, or `LogBernsteinBasis` on `Survreg`), and fits the shift
model on it, or with `interacting` the `InteractionBasis` of it and the
interacting basis. It calls `ConditionalTransformationModel.__init__` directly,
not `MLT.__init__`, whose own `BernsteinBasis` neither path can use, and stores
`order` and `support` as given for `__repr__` and `summary`.

The wrappers inherit the model's `plot()`, which needs
`pip install 'mltpy[plots]'`. It accepts a 2-tuple `(ax_cdf, ax_pdf)`, a single
`Axes` (CDF only), or `None`; on an interacting fit it needs `X`, one curve per
row.

### Polr

`Polr` (proportional-odds ordinal regression) does **not** go through `MLT`. Its
basis depends on the response level count `K`, which is only known at fit time,
so it subclasses `ConditionalTransformationModel` directly and defers `__init__`
until `fit()` has resolved `K`.

It uses `OrdinalBasis(K)`, a degenerate one-hot cutpoint basis, together with
`CensoringType.INTERVAL`. Level-1 rows have `lower=-inf` and level-K rows have
`upper=+inf`; the interval-censored likelihood handles these through an internal
mask split.

Sign convention: mltpy parameterises `h + X·beta`, so `Polr.coef_` is the
**negative** of R `tram::Polr`'s `beta`. Use `predict_proba` / `predict_class`
instead of `predict()`.

### Confidence intervals

`confint(level=0.95)` is the Wald default.

`confint(level=0.95, type="profile")` inverts the χ²₁ likelihood-ratio test. It
refits with `{j: v}` added to the fit's `OptimizerConfig.fixed_params`
(`lower` and `upper` carry over) and uses brentq to find each bracket
endpoint. A profile interval costs roughly 10× a Wald call per parameter;
pass `parm=[j]` to limit it to selected parameters.

Use profile intervals whenever a Bernstein coefficient sits on the monotonicity
boundary. There the bread `−H⁻¹` is near-singular along the active row, so Wald
widths can be 3–5× the truth, and the HC0 `sandwich_se()` inherits the same bad
bread. The worked comparison, covering the Coxph fixture, all three CI flavours
and a profile log-likelihood sweep, is `docs/examples/06_profile_likelihood.ipynb`.

**One covariance module (#322).** The rules below (R's `solve()` test, the
active-set form on the binding rows, R's ridge, the refusal flag and the
fixed-coefficient embedding) live in `_covariance.covariance(H, *, A_ineq,
mu_ineq, fixed, total_weight, regularize)`, on plain matrices; it returns a
frozen `Covariance` (`matrix`, `form`, `ridge_message`, `refused`), never warns,
and raises only the errors whose text does not depend on the fit.
`ConditionalTransformationModel._vcov` is its only caller: it passes the fitted
Hessian, `_A_ineq_`, `result_.mu_ineq`, `_fixed_idx_` and `_total_weight()`,
emits R's ridge warning (or raises `_VcovRidgedError` under `refuse_ridge=True`)
and turns `refused` into `_VcovRefusedError` with the message for the fit's
verdict. A row is *binding* when `mu / W > 1e-8` (`_covariance.binding_rows`,
`ACTIVE_MULTIPLIER_TOL`); the model computes `W` in one place,
`_total_weight_of(n, weights)`, which `fit()` also reads for its
competing-solutions warning (the optimiser's solver weights compute their own,
below the model). The consumers' arithmetic is in the module too
(#323), on plain matrices: the HC0 sandwich `B (SᵀS) B` (`sandwich`), the
Wald restrictions and chi-square (`restrictions`, `wald`, with R `multcomp`'s
`Chisqtest` as reference), the standard errors `sqrt(diag(V))`
(`standard_errors`) and `confband()`'s delta-method `diag(J V Jᵀ)`
(`delta_method_variance`). The rule tests are in `tests/test_covariance.py`;
the model's tests keep the wiring and the policy.

**Singular Hessians (ADR 0014, #241).** `vcov()` calls a matrix singular when
R's `solve()` would refuse it: its LAPACK reciprocal condition number (1-norm,
`dgetrf` + `dgecon`, `_covariance.solve_rcond`) is below machine epsilon. `np.linalg.inv`
alone misses this. On Laplace or unconditional exponential exact data the
log-density has no curvature, so `H` is singular along the shift `1` of every
Bernstein coefficient; the monotonicity rows are differences, so active rows
never remove that direction. Under `regularize="active"` a singular `H` gets the
bordered active-set form if R's test accepts the bordered matrix, tested as the
congruent `[[H/‖H‖₁, A_aᵀ], [A_a, 0]]` so the verdict does not depend on the
weight scale (#201), else R
`vcov.mlt`'s ridge: `inv(H + 1e-6·I)`, else `inv(H + 2e-6·I)`, with a
`UserWarning` that starts with R's "Hessian is not invertible, an approximation
is used", and `RuntimeError` when both are singular. `"auglag"` tries the
active-set form first, then bare `H`, then the ridge; `None` raises. The ridge
sets the variance along the flat direction, about `1/(p·λ)` per coefficient
(SE 447 for p = 5), as in R. The pseudoinverse is no longer used. Profile
brackets on such fits are not seeded from the ridge SE, which measures the
regulariser: where `vcov()` is ridged or refused, `_profile_seed_se` returns
`None` and both sides start from `1e-4·max(1, |θ̂_j|)`, with no ridge warning
(ADR 0014, Decisions 11–12, #266).

**Laplace kink fits warn (ADR 0014, Decision 13, #278).** On an exact row
`−log f(h) = log 2 + |h|` has zero second derivative off `h = 0`, so the
Hessian carries none of that term's information and the standard errors are
not valid, whether or not `H` is singular and whatever the verdict. On a
Laplace fit with a positive-weight exact row (`_kink.positive_exact_rows`),
`vcov`, `standard_errors`, Wald `confint`, `sandwich_vcov`, `sandwich_se`,
`wald_test` and `confband` each emit one `UserWarning` per call
(`_warn_if_laplace_kink_fit`), in addition to the unverified-fit warning, the
ridge warning and the refusal. The numbers stay R's. It points to profile
`confint()`, which does not emit it; on `InteractionBasis` models it says that
profile intervals are not supported.

**The bordered form in factored evaluation (ADR 0014, #252 / #254).** Where
`K = [[H, A_aᵀ], [A_a, 0]]` passes R's test,
`_covariance.bordered_covariance` returns its top-left block as
`Z (ZᵀHZ)⁻¹ Zᵀ`, with `Z` the last `n − m` columns of the
full QR factorization of `A_aᵀ`. If `ZᵀHZ = C Cᵀ` (Cholesky) it returns
`F Fᵀ`, `F = Z C⁻ᵀ` by a triangular solve; otherwise `inv(K)[:n, :n]`. The
matrix is the same; only the rounding changes. A coordinate the active rows
determine, such as θ₀ under the exponential support row, has variance 0,
which `inv(K)` returned at about −4e-17 on 29 of the 160 fits of
`research/sandwich-refusal/exp_rounding.py`; the factored diagonal is a sum of
squares and cannot go negative. Selection is unchanged in `"active"` and
`"auglag"`, and ADR 0010's free block goes through the same function.

**Fixed coefficients (ADR 0010, #231).** A coefficient set through
`OptimizerConfig.lower` (θ[0]), `upper` (θ[order]) or `fixed_params` is fixed:
not estimated. So is one that those pins squeeze or force onto a single value
(Decisions 9, 10 and 12, below). `optimize()` returns the pins of the fit's
`_rows.FitRows` as `OptimizationResult.fixed_coefficients`, a read-only copy, on
every path (#299); `fit()` takes their sorted indices into `_fixed_idx_` and
derives no pins of its own. It is empty for an `InteractionBasis`, whose path
pins nothing. With `P` selecting
the free coordinates, `vcov()` returns `V = P (Pᵀ H P)⁻¹ Pᵀ` in every
`regularize` mode. This is the top-left block of the bordered KKT inverse with
the pins `e_jᵀθ = c_j` as equality rows: substituting `x_F = 0` leaves the same
system on the free block, with each active row restricted to the free columns.
So `_covariance.covariance` runs the unchanged mode logic on `H_ff` and
`A_ineq[:, free]` and embeds the result with exactly zero fixed rows and columns: R's
`solve()` test and R's ridge act on `H_ff` (R's `Hessian()` is free-only), and
an active row restricted to zero, one on fixed coefficients only, is dropped
because it constrains nothing once the pins hold (since #232 the optimiser
drops such rows before solving, so none reaches `_A_ineq_`). Fits without fixed
coefficients take the old path unchanged; a replay of 21 unpinned fits (168
outputs: `vcov` in all three modes, SEs, Wald intervals, sandwich, Wald test,
AIC/BIC) is bitwise identical to `34001dd`. `standard_errors()` is 0 on a
fixed row; `sandwich_vcov`, `confband` and the profile bracket seed (where
`vcov()` is neither refused nor ridged) inherit the conditional `V`.

`confint()` decides the fixed rows before branching on `type`: they are
`[nan, nan]` for both types and both `parm` modes, with no refit and no
warning of their own (R's `NA NA`); only the free rows reach the Wald formula
or `_confint_profile`. The once-per-call unverified-fit warning (#229) is
unchanged. `wald_test()` raises `ValueError` naming the row and coefficients
when every non-zero of a restriction row is fixed; mixed rows are valid tests
and an all-zero row is left to the singular `R V Rᵀ` check. `n_free_params_`
excludes fixed coefficients, so `aic()`, `bic()` and `anova()` follow R's
`logLik` df, and a model nested by a pin (β fixed at 0) gets one degree of
freedom fewer than the full model.

**Profiles of free coefficients (ADR 0010 Decision 6, #233).** A refit keeps
every fixed coefficient and adds its own pin: `_profile_loglik_at` merges
`{j: v}` into the user's `fixed_params`, and `lower`/`upper` carry over
through `replace`. Before, it replaced `fixed_params`, so it profiled a larger
model and raised "better solution found". The interval is the likelihood-ratio
set inside the parameter space. Monotonicity makes the nearest fixed basis
coefficients bound a free basis coefficient, `c_l ≤ θ_j ≤ c_r`
(`_profile_bounds`, from the base fit's `result_.fixed_coefficients`), and every `v` in that range is
feasible for the monotonicity rows. The search (`mltpy._profile`, #324)
moves a bracket endpoint
past `c` onto `c`. If `f(c) ≤ 0`, the endpoint is `c`; otherwise brentq runs on
`[θ̂_j, c]`. When `θ̂_j` lies on `c`, or past it by rounding, the endpoint is
`c` without a refit. None of this warns, as for coefficients tied by active
monotonicity rows. Shift and scaling coefficients have no such bound
here. On fits with exponential support rows the bracket ends are instead the
ends of the coefficient's feasible range (next paragraph but one).

The refit at `v = c` can squeeze free coefficients between two equal fixed
values: on the #233 witness (θ2 fixed at `c`), pinning θ4 at `c` leaves
`c ≤ θ3 ≤ c`. Left as two inequality rows, they restrict to `e₃` and `−e₃` on
the free coordinates, a rank-deficient active Jacobian, and the gate reported
the refit `inconclusive` on every solver. `_squeezed_coefficients` pins such
coefficients to `c` as well. This is an exact presolve, like Decision 7: the
feasible set is unchanged, and #232's presolve then drops the constant rows.
Since #245 the rule is part of `FitRows.shift`, so a user fit with the same
squeeze (`fixed_params={2: c, 4: c}`) fixes θ3 too (ADR 0010, Decision 9).
Profiles of fits without fixed coefficients
take the old path unchanged: a replay of 21 unpinned fits (63 outputs: θ̂,
every profile and Wald interval, on all three solvers) is bitwise identical
to `5056ec4`.

**Feasible range and forced coefficients (ADR 0010 Decisions 10–12, #262,
#272).** On an exponential fit with support rows, `_range_rows` gives the rows
that bound a single coefficient: linear ones, or `_ScaledRows` for scaled rows
with a shift block or an offset. `_feasible_ranges` finds each coefficient's
minimum and maximum over them, monotonicity and the pins by HiGHS LP; scaled
rows enter through their linear relaxation, whose ends are valid but may be
slack. Two callers use it. `FitRows.shift` runs it on fits with at least one
pin, and pins every coefficient whose range is at most `1e-8·max(1, |c|)` wide
(`_forced_coefficients`), so the pin set depends on the data there.
`_profile_bounds` runs it for each profiled coefficient, with or without a pin,
on rows it rebuilds from the training data and the base fit's pins
(`result_.fixed_coefficients`, #299), and the ends are the bracket ends under
the rule above.

The R reference (`fixed_coef_*`, lower, upper and interior pins on the #231
witness) is compared at R's θ̂: R's auglag stops the tied coefficients about
3e-6 relative short (1.6e-5 on the upper design), with an NLL 1.9e-9 above
mltpy's on the lower design and a slope of 3.5e-4 along the tie, so mltpy's
Hessian at R's θ̂ gives the CLAUDE.md tolerance a meaning. At that point the
free block equals R's `vcov()` and the Wald rows R's `confint()`; the fitted
models match R's log-likelihood, df and AIC on all three solvers.

Each refit starts from `theta_` with entry `j` set to `v` (the private
`_optimize(theta_start=...)`; the verification anchor stays the default start)
with `search_budget=1`, whatever the fit's budget, and runs no multistart
beyond the configured failure retries. Endpoints are
therefore local to the fitted basin (#207).

**Several maxima (ADR 0019, #280).** trust-constr does not keep a warm start
with active rows: SciPy's slack start `max(−1.5·c, 1)` makes it infeasible by 1
per active row. So on trust-constr `finish_attempt` (`_warm_start_competes`)
polishes the caller's start and lets it compete with attempt 0's point (ADR 0012, Decision 10), with
a margin of 1e-8 per unit weight that keeps same-basin refits bit for bit.
auglag and SLSQP return to θ̂ on their own.

A refit at another `v` can still change basin, on every solver, and `f` jumps
there. The search's `_check_profile_crossing` reads `f` just inside brentq's
root. Below
−0.1, after a finer bracket has ruled out a steep continuous profile, the side
is an inner-fit failure. A jump of at most 0.1 and a jump before the root stay
silent. The witness is `trunc_exact_n100_o4_s0_w0_t1_seed43` on auglag: θ₂'s
lower end is 6.620, and a search with more starts gives 6.551. Errors are larger
on small, heavily truncated samples, and not only on the Laplace base.
Starting each refit from the nearest solved one as well was measured and
rejected: on auglag it leaves 10 of 13 short sides (ADR 0019, amendment of
2026-12-11; `research/profile-continuation/`).

**Failed bracket points (ADR 0019, Decisions 5–9, #286).** Where the SE is
large against the profile, the refit at `θ̂_j ± 3·se_j` fails although the
endpoint exists. The search (`_profile._profile_root`) then bisects between
the failed point and
the last one with `f ≤ 0`, at first `θ̂_j`. A later failure moves the outer
point in, `f ≤ 0` moves the inner point out, and `f > 0` hands over to brentq.
Doublings and bisections share the 24 bracket points. The end of the feasible
range follows the same rule (#262 had it there only). The first failure
evaluates `f(θ̂_j)`, which must solve and pass the shortfall test, or the side
fails with the bracket point's failure. The bracket that brentq gets lies
inside every failed point, which is the evidence that the failures lay beyond
the endpoint. Failures during brentq or the finer jump bracket are not
retreated from. A retreat that uses up its points is an inner-fit failure
that names the closest failed refit and keeps the optimiser's error as its
cause. This is typical of a flat side of a truncated fit.

A refit that cannot succeed is expensive on auglag, up to 350 s for one pin,
because every failure retry runs its full budget, and a retreat can meet
several. Flat sides take two to three times as long as when the first failure
ended them. `max_restarts` bounds the retries.

When the pin breaks a constraint row (θ_j pinned past a neighbour), that start
is replaced by `_project_shift_start`, the projection exploration starts use:
pins exact, θ_b sorted and clipped to the pin envelope. A start that satisfies
every row once pinned is used unchanged. SciPy failure retries of pinned fits
re-apply the pins after projecting onto the monotone cone and get the same
treatment. Before, such a start was outside the likelihood's domain, so
trust-constr dropped its exact Hessian for SciPy's BFGS (`_run`), and on Laplace
data BFGS warned `delta_grad == 0.0` on every step that left the gradient
unchanged (#242). BFGS remains the recovery only where a projected start still
has an undefined likelihood, for example when every coefficient collapses onto
the pin.

A fit's own default start gets the same projection. The linear start ignores
`fixed_params`, so a pin outside its spacing made attempt 0 non-monotone, and
trust-constr ran that attempt on BFGS (#246). A linear start that the pins
leave feasible is used unchanged, and the verification anchor stays the
unprojected linear start.

A refit's likelihood is used only if it is finite and the refit is
`converged=True` with a `verified` certificate. The gate includes the pin as an
equality row: auglag carries it as a row and SciPy eliminates it, so on every
solver a pin the refit could not honour is a primal violation. A missing or
inconclusive certificate is a failure. A refit on a Laplace kink counts when
the kink certificate verifies it (ADR 0018, Decision 8). There is no separate
KKT threshold or pin-drift tolerance.

The search itself is `mltpy._profile.profile_interval` (#324). Its input is a
refit `v ↦ ℓ_p(v)` that raises `InnerFitFailure` where no verified refit
exists, with `θ̂_j`, `ℓ̂`, the total weight, the seed SE and the coefficient's
range; it reads no model. The model's `_profile_loglik_at` is the one adapter:
it refits through `_optimize` and classifies the result as above. The module
owns the likelihood-ratio excess `f`, "better solution found", the anchor
shortfall, the jump check, and the warnings and errors below; the model passes
`ConvergenceWarning` as the warning category, since that class lives in
`model.py`. Tests script the refit (`tests/test_profile.py`).

The profile fails when:

- the bracket does not bracket although no refit failed (`parm is None`:
  `ConvergenceWarning` and a `±inf` endpoint);
- a refit at `θ̂_j` or inside the root search is unverified or has no usable
  candidate, or the retreat from a failed bracket point finds no `f > 0`, an
  "inner-fit failure" (`parm is None`: `ConvergenceWarning` and a `nan`
  endpoint). With no usable
  candidate, `_optimize` raises `RuntimeError("… no finite, feasible candidate
  …")` (#217). `_profile_loglik_at` turns any `RuntimeError` from the
  optimiser into the inner-fit failure for `(j, v)`, chained from it, with its
  message in the diagnostic (#230). An overflow inside SciPy, or an exact
  Hessian undefined at an iterate, fails only its attempt, so the refit's
  retries still run, and it is an inner-fit failure only if none survives
  (#282, #284). `ValueError`, `TypeError` (pin conflicts,
  bad input) and `NotImplementedError` (pins on an `InteractionBasis`)
  propagate unchanged;
- the refit at `θ̂_j` falls more than `_profile._PROFILE_BETTER_TOL` per unit of total
  weight short of `ℓ̂`, or so far that `f(θ̂_j) > 0`, or the profile jumps over
  zero at the root (ADR 0019): an inner-fit failure too;
- a verified refit's log-likelihood exceeds `ℓ̂` by more than
  `_PROFILE_BETTER_TOL = 1e-4` nats per unit of total weight, "better solution
  found", checked by the search on every refit value. This raises
  `RuntimeError` for any `parm`, because every interval's
  reference is wrong. The threshold is the agreed competing-minima gap; refits
  pinned near `θ̂` on the R-parity fixtures exceed `ℓ̂` by at most about 2e-10
  per observation.

With an explicit `parm`, the first three failures are raised as `RuntimeError`
naming the parameter and side; a refit with no usable candidate has the
optimiser's error as `__cause__`.

**Unverified fits (#229).** Inference proceeds on an unverified fit
(`result_.converged` is `False`), as in R: `confint.default`, `vcov.mlt` and
`profile.tram` never read `convergence`. Each public call of `confint` (both
types), `vcov`, `standard_errors`, `sandwich_vcov`, `sandwich_se`, `wald_test`
and `confband` emits one `ConvergenceWarning` naming the verdict and reason
from `result_.verification`. Nothing is refused and values are unchanged. No
entry point calls another: each emits its fit warnings, then calls `_vcov`
once from its own body and applies the module's arithmetic (#323), so every
warning comes once per call and R's ridge warning is attributed to the
caller. The tram and `Polr` `summary()` call `_vcov` directly and stay silent
on the fit. The refusal of `_vcov` below also names the verdict.

**The refusal (ADR 0014, Decisions 7–8, #253).** `_vcov` raises a
`RuntimeError` (`_VcovRefusedError`) when any diagonal entry of the matrix it
would return is strictly negative, in every `regularize` mode and with no
tolerance, as R's `vcov.mlt` stops with "Hessian is not invertible". Every
covariance consumer goes through `_vcov` and inherits it. Profile `confint()`
is the exception: it only loses its bracket seed (Decision 11, above).

The reference and the refits are treated asymmetrically. θ̂ is feasible, so
ℓ̂ ≤ ℓ\*, the maximum of the basin the verified refits reach. Then
2(ℓ̂ − ℓ_p(v)) ≤ 2(ℓ\* − ℓ_p(v)) for every v, and with a unimodal profile the
reported interval contains the interval at ℓ\*: conservative, never narrower.
An unverified *refit* has the opposite effect (ℓ_p too low, the interval too
narrow), which is why refits stay gated. brentq evaluates the anchor v = θ̂_j
on each side, so a gap off coordinate j above the better-solution tolerance
raises "better solution found". A gap along j widens the interval, and raises
too if the root search evaluates a refit near θ\*_j that beats ℓ̂ by more than
the tolerance. Wald-type outputs are centred on θ̂ and use H(θ̂), so they have
no such property.

## Right-censored quantile inversion (`model.py`, `_spline.py`; #301, #303)

Every right-censored shift fit without scaling (`Survreg` included) inverts
R `qmlt`'s grid in `model._invert_right_censored`. `F(h_0(y) + s)` is taken on
R's `mkgrid`: 50 points on `[0, b]`, with `F = 0` at `y = 0`. It is inverted,
for each distinct shift `s`, as R's `mlt:::.invf` does:

1. Drop non-finite grid values and all but the innermost point of each flat
   run at the ends (within `√eps` of the extreme finite CDF values).
2. `spline(q, F, method = "hyman")`, ported in `_spline.hyman_spline` from R
   4.6.1. The steps:
   - regularise: sort by `q`, merging tied `q` by the mean of their `F`;
   - fit FMM coefficients (C `fmm_spline`, including its rules for 2 and 3
     points);
   - clamp the slopes with `hyman_filter`;
   - rebuild `c, d` with `spl_coef_conv`;
   - evaluate at `seq.int(min q, max q, length.out = 3n)`, where `n` counts
     the regularised points.

   `spline_eval` copies R's segment walk, including the case where a point
   exactly on a node stays in the segment before it. R's arm64 build fuses
   `seq.int`'s `from + i·by` into one multiply-add, so the output points can
   differ from R's in the last bit.
3. `approx(x = s$y, y = s$x, xout = p, yleft = -Inf, yright = Inf)`. Spline
   values are sorted and tied values merged by the mean of their `q`
   (`regularize_values`). Each `p` then gets R `approx1`'s linear formula,
   with a node returning its own value (`approx_sorted`).

A probability left (right) of the table is saturated at `0` (`b`) with the
existing warning; R returns interval-censored `response` objects there instead.
At R's coefficients the quantiles match R's `predict(type = "quantile")` to
`rtol = 1e-6` (`tests/test_model_quantile_grid.py`). SciPy's not-a-knot
`CubicSpline`, used before #303, differed from R by up to 7.5e-4 (≈2%) in
the issue's measurement and 1.3e-2 on the `coxph_steep` reference, where the
CDF rises over a few grid points and `hyman_filter` clamps.

**Non-monotone grids (departure from R).** A fitted transformation is monotone
only to the solver's feasibility tolerance, so after step 1 the grid can drop
below its running maximum by a hair, and R's Hyman method then stops with
`'y' must be increasing or decreasing`. mltpy instead replaces a grid that
drops at most `_QMLT_DECREASE_TOL = 1e-7` below its running maximum by that
running maximum. A larger drop raises `InfeasibleParameterError`, naming
`theta_`, the drop, its `y` and the shift. The drop is measured against the
running maximum, not step by step, so several small steps add up. Where R
returns a result the grid is already non-decreasing, and nothing changes.

R warns "collapsing to unique 'x' values" when `spline` or `approx` merges
ties. The port does not.

## Intentional differences from R

R `mlt` / `tram` / `alabama` are the reference (R 4.6.1, mlt 1.8.4, tram 1.4.7).
The differences below are decided, not open discrepancies.

**Solver and status**

- **`converged`.** It reports the library gate's verdict on the returned point,
  while R's `convergence` reports the backend's. The two can disagree at the
  same θ. An R point that fails the gates is not a reference: R's stored scaled
  Cox fit stops about 4e-7 in log-likelihood short of mltpy's (ADR 0008).
- **Inner solver and polish.** auglag's inner solver is L-BFGS-B, where alabama
  defaults to BFGS. R has no active-set polish, no trust-constr path and no
  solver fallback (ADR 0008, 0012, 0016).
- **Start and search.** R starts every fit from `.mlt_start`. mltpy does so only
  on truncated fits with exact responses, and sets pins afterwards where R
  moves fixed coefficients into the offset (ADR 0013). Truncated fits run five
  starts, so mltpy may reach a strictly higher verified log-likelihood than R
  (ADR 0007).
- **No usable point.** `fit()` raises when no attempt ends at a finite, feasible
  point. R `mlt` has no such check on the point it returns.
- **Unverified fits.** Inference proceeds, as in R, which never reads
  `convergence`, but each call warns (#229).

**Model**

- **Exponential base.** mltpy enforces the support rule
  `h(lower|x_i) ≥ −offset_i`, which raw `mlt()` does not, so the two can have
  different feasible sets. The R references are explicit-constraint
  `alabama::auglag` fits (ADR 0005).
- **Right-censored quantiles on a non-monotone grid.** A CDF grid at most 1e-7
  below its running maximum is inverted on that running maximum; a larger drop
  raises `InfeasibleParameterError`. R's Hyman spline stops on both (#303).
- **Zero-width censored intervals** raise `ValueError`. R's convention for them
  was never established, and no parity is claimed (#196).
- **Missing responses** raise `ValueError` in `fit()` and `score()`, before
  any optimisation: NaN in a plain `y` or in `CensoredData` bounds. R's model
  frame drops NA rows through `na.omit`, which would change `n` and the
  weights without telling the caller. An infinite exact response (`±inf` in a
  plain `y` or in `CensoredData.exact`) raises there too (#308).
- **Sign of β.** mltpy always fits `h + x·β`. `tram` fits `h − x·β` for
  `BoxCox`, `Lm`, `Survreg`, `Lehmann` and `Polr`, so β is negated there, but
  `h + x·β` for `Coxph` and `Colr`, as does plain `mlt::ctm`, where the signs
  agree. Each wrapper's `beta_` has R's sign (#330). `Lm.coef_` is on the
  `lm` scale and sign; `Polr.coef_` has mltpy's.

**Inference**

- **Covariance.** The refusal and the ridge are R's. Where the Hessian is
  singular, mltpy first tries the bordered active-set form, which R lacks (ADR
  0014). On a Laplace exact row at `h = 0` the Hessian takes `ψ' = 0`, where R
  takes −1. Laplace fits with exact rows warn; the numbers stay R's.
- **Fixed coefficients.** They keep zero rows in `vcov()` and an SE of 0, where
  R drops them. Coefficients that the pins squeeze or force are fixed too; R
  counts them as free unless they are written into `fixed=`. A violated
  constant row raises, where R drops it unchecked. With every coefficient fixed,
  `vcov()` is zero and intervals are `nan`, where R fails (ADR 0010).
- **Profile intervals.** `profile.tram` profiles `coef(tram)` only, steps by
  `vcov()` and stops where that does. mltpy profiles every free coefficient,
  needs no covariance (ADR 0014, Decision 11), ends at the feasible range (ADR
  0010), and reports a side it cannot trust as `nan` (ADR 0019).
- **`confband()`** is pointwise; R's is simultaneous.

**Where R is not a valid reference**

- `Hessian()` and `vcov()` of scaled models: R's `optimHess` route ignores
  `parm`, and the result need not be symmetric (ADR 0003, #127 amendment).
- The upper tail of ordinal likelihoods (#183, limitation R2).
- Censored or truncated Laplace likelihoods, which raise an error in mlt 1.8.4.

There the independent oracle in `tests/_likelihood_oracle.py` is the reference.

## Scaling terms (ADR 0002, ADR 0003)

`BoxCox`, `Coxph`, `Colr`, `Lm` and `Survreg` accept `scaling=`, a pre-built
`(n, q_s)` design. This mirrors R `tram::*(scale = ~x_s)`. `Polr` does not accept
it.

- **`gamma_`** is the single γ accessor across the hierarchy. It raises
  `NotFittedError` before fit and `ValueError` without `scaling=`, the same
  contract as `coef_`, `sigma_` and `intercept_`. It replaces the older,
  `None`-returning `gamma_coef_`, which has been removed. The scaling column
  names are in `feature_names_scaling_`.
- **`summary()`** adds a *Scaling coefficients* block with Wald SEs.
- **Prediction:** predict-side methods take a parallel `X_scale_new=` of shape
  `(m, q_s)`; `survival` and `hazard` call it `X_scale=`.
- **Worked notebooks:** `docs/examples/05_scaling_terms.ipynb` (shift basis) and
  `docs/examples/07_stratified_heteroskedastic.ipynb` (with `InteractionBasis`:
  LR test on γ, `Theta_` / `gamma_`, prediction with `X_scale_new`, R `stram`
  parity).
- **Positive logLik on censored scaled fits (#162):** check the data first.
  `CensoredData.right_censored(y, censored)` and `left_censored` take a
  *censored* flag, the opposite of R `Surv(y, event)`. Passing the event
  indicator ties every exact row at the censoring time, and the likelihood
  becomes unbounded; R fits that data to a positive logLik too. The former `±30` clip
  on `h` was ruled out as the cause (ADR 0005, #162 amendment; fixtures
  `reference/scaling_fixed_time_*`).

### Scaling with `InteractionBasis` (issue #103, ADR 0003)

R `tram` supports this combination (formula `y | s ~ 1 | z`, class `stram`;
γ-parity uses the raw `coef(fit)[scalecoef]`) but flags it "highly experimental".
mltpy therefore treats it as supported but experimental and emits a `UserWarning`
at fit.

- **Scope:** implemented for exact data only. Censored data on this path is out
  of scope, and `base_distribution="exponential"` stays rejected (ADR 0003
  Decision 5).
- **Parameter layout:** `theta_ = [vec_C(Θ) | γ]` with no β block. `Theta_`
  reshapes the leading `p·q` block and `gamma_` returns the trailing γ block.
- **γ standard errors** come from the closed-form observed information
  `_InteractionDesign.hessian` over `[vec_C(Θ) | γ]` (#118; ADR 0003, #127
  amendment). `_hessian_interaction_fd(design, θ, dist)` is a test reference
  only.
- **Lifted guards:** the guards in `MLT.__init__`, `optimize()`, the two
  likelihood dispatchers, `hessian` and `score_matrix` no longer block this path.
- **R parity:** the `stram_bs_bs_normal_*` fixture is wired into
  `reference/generate_reference.R`, and its `.txt` fixtures are committed
  (#125). `tests/test_interaction_scaling.py::TestStramRParity` compares them.

## `base_distribution="exponential"` support rule (ADR 0005)

The rule is `h(lower | x_i) ≥ −offset_i` for every training row. ADR 0005 and its
amendments (#113–#165, #194) are the record; the notes below are a quick map of where
the code enforces the rule on each path.

### Interval rows below the support (#164)

A both-finite interval row uses R's `pexp`, `F(h) = 0` for `h ≤ 0`:
`log P = log F(h_u)` when `h_l < 0 < h_u`, and `−inf` when `h_u ≤ 0`.
`_log_diff_ndtr` applies the value, and `_pair_density_weights` zeroes an
endpoint's Mills weight below `−_EXPON_SUPPORT_TOL`. Both helpers serve every
both-finite block (likelihood, gradient, Hessian, scores, truncation), so no
kernel changes. Within `1e-7` of the boundary the weight keeps its
feasible-side value. Without that, SLSQP iterates sitting on an active support
row to round-off saw the kink at `h_l = 0` and stopped early. Exact rows,
right-censored rows and `DistOps` keep the `−h` extension. The `−inf` value
is a wall just past the support rows that auglag's inner L-BFGS-B cannot
cross back from; walled auglag fits that end unverified fall back to
trust-constr (ADR 0016, see Solver dispatch).

### Shift basis, no scaling (#160)

The fit's rows (`FitRows.shift`, from `constraints._constraint_parts`) add
`θ_b[0] + x_i·β ≥ −offset_i`. Without covariates this collapses to a single row,
`θ_b[0] ≥ max_i(−offset_i)`. Starts and restarts lift `θ_b[0]` to
`max(0, max_i(−offset_i))`.

### Scale-only, zero or no offset (#161)

The rule collapses to the linear row `θ_b[0] ≥ 0`, and the fit works on all three
solvers.

Under the smooth extension `log f(h) = −h`, the auglag subproblem is unbounded
below once `θ_b[0] < 0`. Auglag therefore enforces the row as a hard bound and
runs through `_increment_auglag` (`support_nl=None`, `intercept_lower=b`):

- `θ_b[0] ≥ 0` bounds `δ_0`;
- `D θ_b ≥ 0` bounds each `δ_k ≥ 0`.

These were previously PHR rows only. Censored rows in a y-region that no exact
row covers then drove the NLL down exponentially in γ.

Bound multipliers `ν_lo` fold into `mu_ineq`. Unscaled and non-exponential fits
keep the solve in θ coordinates.

### Scaling with a shift block or a non-zero offset (#115)

The rule is nonlinear in γ: `θ_b[0]·exp(0.5·x_s,i·γ) + x_d,i·β + offset_i ≥ 0`.

- **Building the rows:** `FitRows.shift` (with the scaling design) returns them
  as `ConstraintMatrices.nonlinear_ineq` (`ScaledSupportConstraint`, with an
  analytic Jacobian). At `γ = 0` they equal the linear #160 rows.
- **Auglag:** it carries them through `auglag_minimize(nonlinear_ineq=…)`.
  `mu_ineq` lists the linear rows first, then the support rows, and
  `constraint_A_ineq` reports the support rows as `J(θ̂)`.
- **Increment coordinates:** `_increment_auglag` solves in
  `δ = (θ_b[0], Δθ_b, β, γ)`, so `D θ_b ≥ 0` is a hard box in every inner solve.
  Without this, censored rows (which have no `log h'` barrier) let the NLL fall
  exponentially in γ once monotonicity is violated.
- **Other solvers (#116):** `FitRows.scipy(solver)` passes the same
  rows natively: an SLSQP `ineq` dict, or a trust-constr
  `NonlinearConstraint` with `jac=J` and the closed-form
  `hess=ScaledSupportConstraint.hessian`. The BFGS default for the constraint
  Hessian stalled and warned `delta_grad == 0.0`. SLSQP's θ stops about
  3.5e-6 relative short along the flat `θ_b[1:]` direction, so tests compare
  it at 1e-5.
- **Start (#165):** `_initial_theta(..., support_floor=c)` lifts `θ_b` in
  parallel to `θ_b[0] = c = max(0, max_i(−offset_i))`. The old
  `np.maximum(θ_b, c)` flattened the leading coefficients, so `h'` vanished
  at `a` and ‖∇ℓ‖ was ~8e7. SLSQP's first step then overflowed
  `exp(0.5·x_s·γ)`, and unscaled SLSQP and trust-constr reached their
  iteration limits. On the #115 fixture both scipy solvers now converge on
  their first attempt.
- **R parity:** R `mlt` has no support rule, so the parity fixture
  `mlt_exponential_scaling_shift_*` is an explicit-constraint `alabama::auglag`
  reference.

`MLT.__init__` rejects scaling + exponential only for `InteractionBasis`.

### `InteractionBasis`, no scaling, exact data (#158)

`build_constraint_matrices_interaction(nonneg_lower=True, X=..., offset=...)`
appends one linear row per training observation below the Kronecker rows:

```
(a(a) ⊗ b(x_i))ᵀ vec(Θ) ≥ −offset_i
```

All three interaction solvers honour the non-zero `b_ineq`.

Because `b(x)` is nonlinear in `x`, these rows do not cover new `x` values, even
inside the training hull. Interaction prediction therefore runs the #157
`h(a|x) < 0` warning. `_predict_quantile_interaction` uses the shared
`_warn_quantile_saturation` (with support-atom wording), which `simulate()`
drops.

## Unclipped likelihood evaluation (#194)

The likelihood, its derivatives and row/intercept scores evaluate the stated
transformation without the former ±30 clip. Prediction, residuals, confidence
bands and Polr use the same distribution kernels. Polr differences are evaluated
in log space, including its final survival probability. Extreme-value tail
weights and curvatures use their exact exponential identities. Normal Mills
ratios use `erfcx`, with inverse-Mills expansions for tail curvature and interval
divided differences so large, nearly equal terms are never subtracted; small log-CDF /
log-survival values stay evaluable even when the corresponding probability
underflows. Cauchy tails use reciprocal angles and a scaled density formula.

A finite log-probability is valid even when its probability underflows to zero.
Genuine zero-probability observations, invalid exact Jacobians and nonfinite
numerical evaluations raise `InfeasibleParameterError`. Nonfinite transformed
finite endpoints are rejected before a distribution can turn an overflow into
probability one. The optimizer's finite recovery penalties remain trial values;
final candidates are checked against the true likelihood.

The old exact-normal h=40.5 witness now has NLL 821.0439385332047, rather than
450.9189385332047. Extreme scaled Coxph/Weibull prediction tests intentionally
accept infinite hazards when the actual `exp(h) * h'` exceeds float64 range;
the corresponding log-hazards remain finite. Intervals beyond 30 retain their width, and the audited
logistic coefficient ray follows the increasing, unclipped objective. Historical
clipped-objective descriptions in ADR 0005 are superseded by its #194 amendment.
The #162 R fixtures remain valid: the affected censored terms are flat in those
tails, while exact terms stay central. Simulation uniform clipping, finite
quantile brackets, exponential support conventions and Laplace kink conventions
are unchanged. Truncation combined with scaling or with an `InteractionBasis`
raises `NotImplementedError` before solver setup (#197).

## Test-side acceptance (ADR 0009, ADR 0011, ADR 0017)

The test suite judges a returned point with the independent checker in
`tests/_solver_checker.py`, against the oracle in `tests/_likelihood_oracle.py`.
Neither imports `mltpy`, and neither reads solver status. A point is an
*accepted solution* when at least one of the four verdicts below establishes
it. `accept(prob, theta)` returns all four, the strict record with all of its
per-threshold evidence, and the combined `accepted` flag.

- **Strict** (`check`): `accepted`, `rejected` or `inconclusive`. Oracle
  agreement (same-parameter F ≤ 1e-9, gradient atol 1e-7 / rtol 1e-6), primal
  ≤ 1e-8 over every row, then BVLS multipliers at τ = 1e-8, 1e-7 and 1e-6 with
  dual ≤ 1e-8, stationarity ≤ 1e-6 and complementarity sum ≤ 1e-6. Dependent
  or rank-sensitive active rows, mixed threshold results and declared kinks are
  `inconclusive`.
- **Convex KKT certificate** (`certify_convex`): `certified`, `not certified`
  or `out of class`. It takes the strict record's gates minus only the rank
  veto: `certified` needs oracle agreement, primal feasibility and a residual
  pass at all three thresholds. It reads that record rather than refitting, so
  the two cannot drift apart. Ranks and singular values stay diagnostics.
- **MFCQ certificate** (`certify_mfcq`): `certified`, `not certified` or
  `out of class`. The same gates as the convex certificate, from the same
  strict record, plus the Mangasarian–Fromovitz constraint qualification at
  every threshold (below). Its class is any objective smooth on its feasible
  set.
- **Kink certificate** (`certify_kink`): `certified`, `not certified` or
  `out of class`. Clarke stationarity at a Laplace kink point, with its own
  gradient gate and multiplier solve (below). Its class is any Laplace
  likelihood, or the analytic `QuadraticKink`, at a point with a kink row.

Class membership comes from `Problem.definition`, never from library state, for
every certificate. The definition is the oracle's `Design`, `InteractionDesign`
or `OrdinalDesign`, or for closed-form calibration problems a `Quadratic(H)` or
a `QuadraticKink(H, g, a, c, w)`. A missing definition is out of class for all
three.

### Convex KKT certificate (ADR 0009)

In class means:

- an exponential base, no scaling columns and nonnegative weights;
- every positive-weight row exact or right-censored, with no finite truncation
  bound;
- affine rows only (`nl is None`) and no declared nonsmoothness;
- for `Quadratic`, an exactly symmetric `H` with no negative computed
  eigenvalue.

A point is out of class when any positive-weight observation's h (exact rows at
the observation, right-censored rows at the lower endpoint, offset included) is
at or below 1e-8. That is the h = 0 kink within the checker's primal tolerance,
or outside the support, and the same band as ADR 0011. An ordinal definition is
out of class. `Problem` rejects a definition whose coefficient count differs
from the anchor's.

Limitations:

- No objective-gap bound is established (ADR 0009, Decision 4).
- The certificate trusts the caller to attach the definition its oracle
  evaluates.
- Interval or left censoring, truncation, scaling and other bases stay out of
  class until each has its own convexity proof.

The library gate does not issue the convex KKT certificate (ADR 0015); it
applies its own MFCQ qualification, coded independently of the MFCQ certificate
below (see the library gate under Solver dispatch).

Calibration lives in `tests/test_solver_checker.py`:

- the report's adversaries: duplicate rows at the optimum are certified, the
  same rank defect off the optimum is not, and a nonlinear singleton is out of
  class;
- a closed-form exponential optimum with eight active support rows of rank 2,
  and perturbed feasible points;
- scaled, interval, truncated and kink designs whose residuals all pass;
- the 36 frozen `106cb8c` points, none certified;
- the 57 returned points of the nonzero-offset exponential interval designs,
  all out of class.

Wherever the strict checker accepts an in-class fixture, the certificate
certifies it. Replaying the 36 frozen sparse-support cells at `69b5901` gave
22 certified, 11 not certified and 3 raising (`research/convex-kkt-certificate/`).
Since ADR 0012 (`19f04f9`) all 36 are certified
(`research/sparse-support-acceptance/`).

### MFCQ certificate (ADR 0011, #236)

**Class.** Every objective smooth on its feasible set: any `Quadratic`, and any
oracle likelihood, whatever its base, censoring, truncation, scaling, shift or
interaction, under linear or nonlinear rows. Censored exponential terms are
smooth there through the feasible-side derivative below, and exact exponential
rows through log f = −h. Out of class are:

- a declared kink (`nonsmooth=True`) or a missing definition;
- weights that are not finite and nonnegative;
- a positive-weight exact Laplace row with |h| ≤ 1e-8 (the kink of #205, in
  the band of `KINK_BAND`), with scaling and offset included in h. Censored
  Laplace terms are continuously differentiable at h = 0 and stay in class, as
  in the library's `_kink.laplace_kink_rows`;
- exponential ordinal cutpoints, which no support row keeps on one side of the
  kink.

**MFCQ.** At each τ, with the checker's normalised rows (linear rows by
max(1, |b_i|, ‖A_i‖₁), nonlinear rows at the anchor):

- the equality and pin rows, all active, must have full rank under the strict
  checker's rank rule (all three cut-offs);
- the LP margin t* = max{t : a_i·d ≥ t on the active inequality rows, C d = 0,
  −1 ≤ d ≤ 1} must be at least `MFCQ_FLOOR` = 1e-3.

The LP runs on d = Z u, with Z an orthonormal basis of null(C), through HiGHS
with feasibility tolerances 1e-10. The recorded t* is recomputed in float64 as
min_i a_i·d at the returned direction, rescaled into the box, so it never
exceeds the margin that direction attains. A failed LP records t* = NaN and
fails. With no active inequality row, t* = ∞. A failure at any threshold means
`not certified`. The record keeps t*, the LP status and direction, and the
equality rank per threshold.

**The floor.** With normalised rows (‖a_i‖₁ ≤ 1), t* is at most about 1. Any
multipliers that meet stationarity with residual r satisfy
Σμ ≤ (‖G‖₁ + ‖r‖₁) / t*. A floor of 1e-3 therefore bounds the multiplier mass
by 1e3 (‖G‖₁ + ‖r‖₁), and it sits between the calibration points:

| point | t* | verdict |
|---|---|---|
| failed-CQ singleton (min x, x² ≤ 0) at 0; opposing rows x ≥ 0, −x ≥ 0 | 0 | not certified |
| the singleton at x = −1e-6: the strict checker accepts, with multiplier 1e6 | 1e-6 | not certified |
| smallest margin of the 62 all-active scaled exponential fits | 0.097 | certified |
| frozen sparse-support cells: interaction / shift | 0.20 / 0.33 | as the residuals decide |
| smallest margin at a strict acceptance anywhere in the suite | 0.34 | certified |
| the four nonzero-offset interval designs | 0.8218, 1.0, 0.8475, 1.0 | certified |

The strict rank rule is relative to the largest singular value, while the floor
is absolute. Strict acceptance therefore does not imply this certificate when
the active gradients nearly vanish, as at the singleton at −1e-6. No fixture in
the suite is such a point.

**Calibration** (`tests/test_solver_checker.py`): duplicate active rows at the
optimum are certified (t* = 1); the same rank defect off the optimum is not, on
its residuals (t* = 1); the failed-CQ singleton is not certified (t* = 0); a
positive-weight exact Laplace row at h = 0 is out of class. Beyond the ticket's
adversaries:

- opposing rows fail on the margin alone, while the convex certificate
  certifies them;
- a pin stated twice fails on dependent equality rows;
- the singleton at −1e-6 shows the floor refusing a strict acceptance;
- an indefinite quadratic's saddle is certified, since the certificate is
  first-order only.

**Agreement.** Every test that calls `accept` on a fitted point asserts that a
strict acceptance is also MFCQ-certified. A suite-wide log of every `check` call
(657 calls) found 345 strict acceptances. 342 are certified, all with
t* ≥ 0.34. The other three are deliberate adversaries in
`tests/test_solver_checker.py`: no definition, a failed LP, and the singleton
at −1e-6. Before this change, the binary fits of
`tests/test_empty_constraints.py` (18 strict acceptances) had no definition.
They now carry their `OrdinalDesign` and are certified.

**Corpus record** (`research/mfcq-certificate/`), recorded evidence and not
acceptance of those fits:

- the 57 returned nonzero-offset points: 56 certified at the common vertex, and
  the rejected trust-constr point not certified;
- the 36 frozen sparse-support cells, refitted at `91a64cd`: 22 certified,
  11 not certified and 3 raising, the same split as the convex certificate,
  cell by cell (all 36 certified since ADR 0012);
- the 62 all-active scaled exponential fits of
  `research/degenerate-support-mle/structure/breadth.json`: all 62 certified,
  as saved and as refitted on current code. Until ADR 0015 (#247) the library
  reported them `converged=False`; refitted since, all 62 are
  `converged=True` under MFCQ (`research/mfcq-library-gate/`).

**Limitations.** First-order only: it claims no local or global minimum, and
establishes no objective-gap bound (ADR 0011, Decision 5). Like the convex
certificate, it trusts the caller to attach the definition its oracle
evaluates, and it does not check that a censored exponential problem carries
its support rows.

### Kink certificate (ADR 0017, #271)

**Class.** Any Laplace `Design` or `InteractionDesign` (any censoring,
truncation, scaling, shift or interaction, weights finite and nonnegative), and
the calibration definition `QuadraticKink(H, g, a, c, w)`, whose total
objective is `½θᵀHθ + gᵀθ + Σ wᵢ|aᵢᵀθ − cᵢ|` (its `objective` method takes
`sign(0) = 0`, as the library does). A point is in class when some *kink row*
exists at the widest threshold. At τ ∈ {1e-8, 1e-7, 1e-6} the kink rows are the
positive-weight exact rows with `|hᵢ| ≤ τ` whose ∇hᵢ is not constant on the
equality and pin rows: its component in null(C) exceeds `MOVABLE_RTOL` = 1e-10
of its largest entry. Otherwise the point is `out of class` and the smooth
certificates judge it. `QuadraticKink` is out of class for the convex
certificate, and for the MFCQ certificate only on its kink (|h| ≤ 1e-8).

**The oracle's smooth gradient.** At τ it is `∇F_smooth` over τ's kink set,
evaluated as that of `mean_nll_smooth` over *every* positive-weight exact row
(`grad_nll_smooth`), plus each non-kink row's `sign(hᵢ) wᵢ∇hᵢ/W`
(`kink_jacobian`). The two are equal wherever those rows have h ≠ 0. Both parts
are complex steps, so there is no finite-difference stencil to cross a nearby
row's kink, or the h = 0 of a censored or truncated Laplace term, where the
second derivative jumps (#277). For `QuadraticKink` it is `(Hθ + g)/W`, in
closed form.

**Gates**, at every τ; a failure anywhere is `not certified`:

1. same-parameter F ≤ 1e-9, from the strict record, which computes it before
   its own gradient gate (which a kink point may fail);
2. the oracle's smooth gradient against the library gradient less each kink
   row's `sign(hᵢ) wᵢ∇hᵢ/W`, atol 1e-7 / rtol 1e-6. The library's Laplace
   score is `np.sign(h)`, 0 at h = 0, and the oracle's h decides the sign.
   Only where that fails is the sign of a *roundoff row* left open (#275):
   a row with `|hᵢ| ≤ 2γ_m (|∇hᵢ|·|θ| + |cᵢ|)`, `m = 2·len(θ) + 10`, `cᵢ` the
   row's constant (offset, or `QuadraticKink.c`), within which the library's
   h and the oracle's can round to opposite sides of 0. One HiGHS MILP
   (`_roundoff_agreement`) picks the library's signs σᵢ ∈ {−1, 0, 1} on those
   rows that minimise the scaled gap, and the gate is rerun with them.
   Integer σ forgives only another rounding of the sign: a library error
   along `∇hᵢ` that is not a sign still fails. The signs are recorded
   (`roundoff_rows`, `roundoff_sigma`, `roundoff_err_max`); the BVLS below
   is unchanged;
3. primal ≤ 1e-8;
4. one BVLS solve against the smooth gradient over `[Cᵀ | J_activeᵀ |
   −(wᵢ∇hᵢ/W)ᵀ]` with λ free, μ ≥ 0 and s ∈ [−1, 1]: stationarity ≤ 1e-6,
   dual ≤ 1e-8, complementarity sum ≤ 1e-6 over the constraint rows;
5. LICQ on `[Cᵀ | J_activeᵀ]` (the strict rank rule), else MFCQ on the
   constraint rows: independent equality rows and t* ≥ `MFCQ_FLOOR`.

Kink rows need no constraint qualification, and there is no kink
complementarity gate (`Σ wᵢ|hᵢ|/W ≤ τ`). Diagnostics per τ: s, the number
strictly inside (−1, 1), `s_dim` (the rank of the s-block of a null-space basis
of the stationarity matrix: an upper bound on the dimension of the s-set before
the box and sign bounds), the rank, t* where MFCQ was needed, `kink_sum` and
`grad_err_max`.

**Calibration and holdout** (`tests/test_solver_checker.py`,
`research/kink-certificate/`): K1 as pre-registered, plus the gates' adversaries
(a wrong value, a wrong smooth gradient, a wrong library sign off roundoff,
a library term of 2 w∇h on roundoff, an infeasible kink point, opposing constraint rows, duplicate active bounds under
MFCQ, a pinned row). On the 118-design holdout K2 and K3 pass. Of the
lower held candidates on 41 truncated fits, 14 certify. The rest lie short of
the kink, or failed by the step error of the Richardson rule used until #277,
near the C¹ truncation and censored Laplace terms (1.1e-7 to 1.1e-6).

**Limitations.** First-order only: a certified point is directional
stationary, not a claim of a local or global minimum, and there is no
second-order gate (ADR 0017, Decision 7). The library gate issues its own
kink certificate since ADR 0018 (Solver dispatch above). The two share no code
and no constants, so this one stays an independent check.

### The oracle at the exponential support kink (ADR 0011, #235)

The oracle gives censored exponential terms R's `pexp` values, with F = 0 and
S = 1 for h ≤ 0. An endpoint whose h lies in the band −1e-8 ≤ Re h ≤ 0
(`KINK_BAND`) keeps that value but is differentiated from the feasible side:

- an interval's lower endpoint as log(e^{−h_lo} − e^{−h_hi}), so the score
  keeps −f(h_lo)/P;
- a survival term as −h.

The same rule holds where a truncation correction uses these terms. On the
feasible set h(a|x_i) ≥ 0 the likelihood equals the smooth extension, so its
KKT conditions are the extension's. An active support row that is also an
observation's lower endpoint therefore no longer reads as a gradient
disagreement. Below the band nothing changes, and exact rows keep log f = −h.

The band is the checker's primal tolerance, not the library's
`_EXPON_SUPPORT_TOL` (1e-7). It applies to raw h, while the primal gate reads
normalised slacks. The library and the oracle still differ in two places:

- **Survival values.** The library keeps −h on the whole line, where `pexp`
  gives 0 for h ≤ 0. Inside the band the values differ by |h| ≤ 1e-8 per row
  while the derivatives agree; below it both differ.
- **Interval weights.** For −1e-7 ≤ h_lo < −1e-8 the library keeps the
  feasible-side weight and the oracle does not.

Such points can fail oracle agreement. Calibration:

- `tests/test_likelihood_oracle.py` tests the interval, survival, exact and
  left-truncated terms at points just above the kink, inside the band, at its
  closed end, and below it from the next float down;
- `tests/test_solver_checker.py` replays the 57 returned nonzero-offset points
  through the strict checker. None shows a gradient disagreement, and the 56 at
  the common vertex are inconclusive on rank only, as in the feasible-side
  recheck of `research/exp-offset-remeasure/`.

### The oracle's smooth part on Laplace kink rows (ADR 0017, #270)

The kink certificate needs two oracle evaluations, both in
`tests/_likelihood_oracle.py` and for a kink set `K` that the caller passes in
as row indices or a boolean mask. The oracle never infers `K`. It accepts only
exact rows, and only on the Laplace base when `K` is nonempty. Zero-weight
rows may be members and contribute nothing.

- `mean_nll_smooth(d, θ, K)` is `F_smooth`, the mean NLL with the `|h|` term
  of each row in `K` dropped. Each such row keeps `−log 2 + log h′`, and every
  other term stays, truncation corrections included. On shift and interaction
  designs `F_smooth = F − Σ_{i∈K} wᵢ|hᵢ| / W`, but the oracle drops the term
  rather than subtract it. An empty `K` gives `mean_nll` (or
  `InteractionDesign.F`) bit for bit. Near a point whose kink rows are all in
  `K`, `F_smooth` is C¹.
- `grad_nll_smooth(d, θ, K)` is `∇F_smooth` by complex step (#277). `K` must
  hold every positive-weight exact row, since a complex step loses the
  derivative of a remaining `|h|`; otherwise it raises. What is left is
  `−log h′`, analytic, and the censored and truncated Laplace terms, which are
  C¹ in h and analytic on either side of h = 0. `logcdf` and `logsf` write
  `|h|` as `±h` on the side h lies on, bit for bit `np.abs` on real input, so
  the complex step takes that side's derivative; at h = 0 the two agree. It has
  no truncation error (O(step²) = 1e-60) and no subtractive cancellation. A
  central difference whose stencil crosses such an h = 0 errs by O(step):
  Richardson at step 1e-3 was off by up to 2.6e-6, against a gate of 1e-7.
  `logpdf` keeps `np.abs`, and Laplace stays outside `ANALYTIC`: the gradient
  of the full F is still Richardson's.
- `kink_jacobian(d, θ, K)` is the `|K| × len(θ)` matrix of `∇hᵢ` by complex
  step, since h is analytic in θ on every design the oracle covers. `kink_h`
  gives the h values themselves.

Calibration in `tests/test_likelihood_oracle.py` covers:

- the identity `F_smooth + Σ wᵢ|hᵢ|/W = F` to 1e-12 relative on shift,
  scaled, interaction, truncated and weighted designs;
- the empty set, bit for bit on every link;
- Richardson against the closed-form smooth gradient at kink rows with
  `|h|` of 0, 1e-13 and 1e-6. The 1e-6 case also shows Richardson of the
  full F failing there, since a central difference of `|h|` at exactly 0 is
  0 and cannot tell the two apart;
- the complex-step Jacobian against its closed form (scaled shift and
  interaction) to 1e-12;
- the complex-step derivatives of the Laplace tails and intervals against
  their closed forms, on both sides of h = 0 and at it, and `grad_nll_smooth`
  against the closed-form gradient to 1e-14 with a truncation or censoring
  endpoint at |h| of 0, 1e-9 and 3e-4, where Richardson at 1e-3 is off by more
  than 2e-7;
- zero-weight rows and malformed kink sets.
