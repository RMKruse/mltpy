# Optimizer audit

Language for assessing fitted solutions and completion of optimizer remediation.

## Language

**Raw solver status**:
The backend's termination verdict and reason, including success, stall or budget
exit. It does not establish convergence of the returned point.
_Avoid_: Verified convergence

**Verified first-order convergence**:
The returned point passes all applicable smooth feasibility, stationarity,
multiplier-sign and complementarity checks at every activity threshold, and its
active rows meet a constraint qualification at every threshold, with
inconclusive checks excluded. At a point on the kink of a Laplace kink fit the
kink certificate takes the place of the smooth checks (ADR 0018). This is
neither full audit acceptance nor a claim of local or global optimality.
_Avoid_: Raw solver success, accepted solution

**Constraint qualification**:
The regularity of the active rows that lets first-order checks count as
evidence: either the active rows have full rank (LICQ), or they satisfy the
Mangasarian–Fromovitz condition with a calibrated margin (MFCQ), in either case
at every activity threshold. Dependent active rows alone do not void it.
_Avoid_: Full rank (as a synonym), regularity (unqualified)

**Accepted solution**:
A fitted point that passes the applicable independent model, evaluation and
constrained-solution checks. Resource compliance or raw solver success alone
does not establish acceptance.
_Avoid_: Successful fit (when referring only to backend status)

**Resource compliance**:
A fit's measured memory and time satisfy the declared workload budgets.
Resource compliance is one acceptance requirement, not numerical certification
or completion of a remediation package.
_Avoid_: Accepted solution, completed fix

**Search budget**:
The number K of exploration starts a fit always runs, with no early stopping:
the package start; then, when the package start is the data-driven start, the
linear start; then seeded, feasible perturbations of the package start. Distinct from
failure retries (`max_restarts`), which run only when no exploration start
yields a verified candidate.
_Avoid_: Restarts, retries (for exploration starts)

**Failure retry**:
A perturbed rerun from the package start, run only when no exploration start
yields a verified candidate. The first verified retry ends them; raw solver
success does not. Their number is `max_restarts`.
_Avoid_: Exploration start, restart (for exploration starts)

**Usable candidate**:
A point returned by an optimisation attempt whose original NLL is finite and
which passes the final feasibility check. Only usable candidates can be
selected; a finite trial penalty never makes a point usable. When a fit has no
usable candidate it fails explicitly rather than returning a fallback.
_Avoid_: Valid fallback

**Solver fallback**:
A second solver run after the configured solver's whole search yields no
verified candidate. Its candidate competes with the first solver's under the
usual ranking. Today only auglag has one: trust-constr, on exponential
shift-path fits with a walled row (a positive-weight interval or
left-censored row, whose likelihood ends just past the support rows). A
solver fallback is a whole fit by another solver, never a fallback point.
_Avoid_: Fallback (alone), solver switch

**Unverified fit**:
A returned fit without verified first-order convergence: its final certificate
is rejected or inconclusive, but it is a usable candidate. A fit with no usable
candidate raises instead of returning one.
_Avoid_: Failed fit

**Package start**:
The start of a fit's first attempt when the caller supplies none. It is the
data-driven start for a truncated fit whose positive-weight responses are all
exact, and the linear start for every other fit. Exploration starts and failure
retries perturb it.
_Avoid_: Default start, initial values

**Data-driven start**:
R `mlt`'s start (`.mlt_start`): a constrained least-squares fit of the model
matrix to the base-distribution quantiles of the responses' weighted empirical
CDF, minus the offset. Pins are then set and the start is projected onto every
constraint, exponential support rows included; when that projection is not
feasible, the linear start is used instead. R starts every fit from it; mltpy
starts only truncated fits with exact responses from it.
_Avoid_: R start, ECDF start

**Linear start**:
Increasing, equally spaced basis coefficients with zero shift and scale
coefficients, chosen without looking at the responses and lifted onto pins and
support rows; h is linear in the rescaled response there. Verification is
anchored at it.
_Avoid_: Fixed start (a fixed coefficient is something else), default start

**Best-known solution**:
The lowest original NLL among the verified candidates of one finite, recorded
search. It is not a global optimum, and `converged=True` still means verified
local first-order convergence.
_Avoid_: Global optimum, global minimum

**Truncated fit**:
A fit in which some row with positive weight has a finite truncation bound, so
the objective carries the non-convex normaliser `−log(F(h(b)) − F(h(a)))`. Its
search budget defaults to 5 with a fixed seed; every other fit defaults to 1.
_Avoid_: Censored fit

**Competing solutions**:
One search's verified candidates hold two or more distinct objective values,
more than 1e-4 nats per unit weight apart. They are competing local minima or
weakly identified directions, and the evidence does not say which. A repeated
best basin does not hide a worse one: the test is not the runner-up gap.
_Avoid_: Multiple optima (claims more than is known)

**Attempt's candidate**:
The point one optimisation attempt offers the restart ranking: the solver's raw
point, its SLSQP refinement or its accepted active-set polish, and, on a
warm-started trust-constr fit, the polished warm start where it wins (ADR 0012,
Decision 10). It is decided inside the attempt, so the stop test, the ranking
and the search records all see the same point.
_Avoid_: Polished result, refined result (each names one route)

**Active-set polish**:
The refinement of an optimisation attempt's point by Newton's method on the
rows active at it (ADR 0008). It runs inside the attempt, so the restart loop
judges the attempt's candidate: the solver's point or its accepted polish. It
offers a new candidate only when the Newton step has become negligible and the
multiplier signs hold; the restart ranking, not the polish, decides whether
that candidate replaces the solver's point. On a Laplace kink fit its working
set also holds kink rows at `h = 0`, with bounded weights in place of
multiplier signs, so a point that stops short of the kink is moved onto it
(ADR 0008, amendment of 2026-12-08).
_Avoid_: Newton-CG polish (the earlier, interior-only trust-ncg step)

**SLSQP refinement**:
An SLSQP re-solve from a SciPy attempt's point, within the attempt's remaining
iteration budget. It runs only on a raw success with budget left and at most
1000 constraint rows, and its point competes with the attempt's under the
restart ranking. On trust-constr fits with exponential support rows the
active-set polish runs first, and the refinement runs only when the polish
offers no accepted candidate; on other trust-constr fits the polish runs only
on the attempts the refinement does not refine (ADR 0012). On a Laplace kink
fit the refinement runs first, then the kink-aware polish from its point.
_Avoid_: SLSQP polish (the active-set polish is the polish)

**Laplace kink fit**:
A Laplace fit with at least one positive-weight exact row, so its likelihood
has `|h|` kinks and its point can lie on `h = 0`, where the smooth first-order
checks do not apply and the kink certificate does. Censored and truncated
Laplace terms are continuously differentiable, so a censored-only Laplace fit is
not a kink fit. A kink fit is judged by its objective against other routes, not
by verification alone: a verified point can lie above a lower one in another
basin that the search did not find. Its Hessian omits the exact rows' `|h|`
terms, so its standard errors are not valid, verified or not (ADR 0014,
Decision 13).
_Avoid_: Laplace fit (when meaning only those with exact rows), nonsmooth fit

**Inconclusive solution validity**:
The available independent evidence cannot establish whether a fitted point meets
the applicable validity requirements. It establishes neither acceptance nor a
demonstrated mathematical failure.
_Avoid_: Accepted, rejected

**Convex KKT certificate**:
Evidence that a fit of a problem proven convex, with affine constraints, meets
the first-order optimality conditions with nonnegative multipliers over every
original row at every activity threshold. Convexity, not active-row rank,
justifies it: dependent active rows and non-unique multipliers do not void it.
It can establish an accepted solution, not verified first-order convergence.
_Avoid_: Rank-aware certificate

**MFCQ certificate**:
Evidence that a fit of a problem smooth on its feasible set meets the
first-order optimality conditions, with nonnegative multipliers over every
original row at every activity threshold, where the active rows satisfy the
Mangasarian–Fromovitz constraint qualification with a calibrated margin. The
constraint qualification, not active-row rank, justifies it: dependent active
rows and non-unique multipliers do not void it. Like strict acceptance it is
first-order evidence, not a claim of local or global optimality. The library
gate accepts the same evidence as verified first-order convergence; the
test-side certificate is its independent check.
_Avoid_: Rank-aware certificate, relaxed checker

**Kink row**:
A positive-weight exact row of a Laplace kink fit whose `|h|` lies within the
activity threshold of 0 and depends on a free coefficient. Its `|h|` term is
nonsmooth there, so it enters the first-order conditions with a bounded
weight in `[−1, 1]` instead of a gradient. A row that pins make constant is
not a kink row. The active-set polish uses the same definition with its own
1e-6 band, and also takes a row as a kink row when a step would cross its
`h = 0`.
_Avoid_: Active Laplace row, kink constraint

**Kink certificate**:
Evidence that a point of a Laplace kink fit with kink rows meets the
first-order optimality conditions at every activity threshold: zero lies in the
subdifferential of the objective plus the cone of the active constraint rows,
with each kink row's weight in `[−1, 1]`, and the constraint rows satisfy a
constraint qualification. The objective is regular there, so this is the
strongest first-order condition, that no feasible direction decreases it. Like
the MFCQ certificate it is first-order evidence, not a claim of local or
global optimality, and dependent kink rows do not void it. The library gate
accepts the same evidence as verified first-order convergence (ADR 0018); the
test-side certificate is its independent check.
_Avoid_: Clarke certificate, nonsmooth certificate

**Fixed coefficient**:
A coefficient whose value the user sets before fitting, through `lower`, `upper`
or `fixed_params`, or one whose feasible range those pins and the
constraint rows shrink to a single point, which no data can move: squeezed by
monotonicity between two equal pins, or forced by a pin onto the exponential
support floor, or onto the one shift or scaling value the floor leaves. It is
not
estimated: it has no sampling variance, adds no degree of freedom and gets no
confidence interval. It is distinct from a coefficient held on its boundary by
an active monotonicity row, which is still estimated, and from the value a
profile refit pins, which is the profile's own hypothesis.
_Avoid_: Bound, constrained coefficient, forced coefficient

**Feasible range**:
The interval of values one coefficient can take on the feasible set, given the
fixed coefficients. Its ends come from pins, monotonicity and the exponential
support floor. Under a scaling term the floor is nonlinear, and the library
knows only ends that enclose the range, which may lie beyond it. A profile
interval never leaves it. A coefficient on an end of its feasible range is
still estimated unless the range is a single point.
_Avoid_: Profile bound, parameter bounds

**Reduced row set**:
The constraint rows of one fit once every row that touches only fixed
coefficients has been checked and dropped, with one equality row per pin and
no boundary row for a coefficient a pin already fixes. The gate judges this
set and every solver solves it, whether it holds the pins as equality rows or
removes them from the free vector.
_Avoid_: Constraint matrices, row set (unqualified)

**Inner-fit failure**:
A side of a profile interval that gets no endpoint because a pinned refit it
rests on cannot be trusted: the refit fails, or a profile jump stands where the
endpoint should be. It says the endpoint is unknown. It does not say that the
interval is unbounded on that side. A failed refit beyond a returned endpoint
is none: the endpoint does not rest on it.
_Avoid_: Infinite endpoint, open side

**Profile jump**:
A value of a profiled coefficient at which the computed profile likelihood is
discontinuous, because the pinned refits on its two sides reach different local
maxima. It belongs to the search, not to the model: the profile over all maxima
is continuous. A jump over the critical value is not an endpoint, and that side
of the interval is an inner-fit failure.
_Avoid_: Kink (of the likelihood), discontinuity of the likelihood

**Binding row**:
A constraint row whose multiplier at the fitted θ exceeds 1e-8 per unit
weight. The active-set covariance borders on the binding rows; a binding row
that touches only fixed coefficients constrains nothing once the pins hold and
is not one. It is distinct from an active row, which the gate counts by its
distance from the boundary at an activity threshold, whatever its multiplier.
_Avoid_: Active row (for this sense), tied row

**Active-set covariance**:
The covariance of the fitted θ conditioned on its binding rows: the top-left
block of the inverse of the bordered matrix [[H, Aᵀ], [A, 0]], which equals
Z(ZᵀHZ)⁻¹Zᵀ for Z a basis of the null space of the binding rows. A coordinate
the binding rows determine gets a variance of zero. R `mlt` has no such form;
it is used where R's `solve()` refuses H, or always under
`regularize="auglag"`.
_Avoid_: Constrained vcov, penalty vcov

**Ridged covariance**:
R `mlt`'s fallback for a Hessian its `solve()` refuses: the inverse of H + λI,
λ = 1e-6, else 2e-6, the first that `solve()` accepts. Its variances along the
singular direction measure λ, not the data. It comes with R's warning "Hessian
is not invertible, an approximation is used", and a profile interval does not
seed from it.
_Avoid_: Regularised vcov, pseudoinverse

**Refused covariance**:
A covariance matrix with a strictly negative diagonal entry, the case in which
R `mlt` stops with "Hessian is not invertible". No inference is computed from
it: no standard errors, sandwich, Wald test, Wald interval or confidence band.
It is a statement about the matrix, not about the fit, which may still be
verified. A profile interval does not depend on the covariance, so it is still
computed there.
_Avoid_: Negative variance, indefinite vcov

**Transformation**:
The fitted h(y|x) itself: the baseline transformation times the scale factor
exp(0.5·x_s·γ), plus the shift x_d·β and the offset. Its value, its
y-derivative and its derivative in θ describe the same parameters.
_Avoid_: Fitted transformation (tram's `fitted_transformation()` returns the
baseline transformation)

**Baseline transformation**:
The part of the transformation that the scale factor multiplies: h₀(y) on the
shift layout, a(y)ᵀΘb(x) on the interaction layout. On the shift layout it does
not depend on x.
_Avoid_: h₀ (on the interaction layout), fitted transformation

**Parameter layout**:
How a parameter vector splits into blocks: `[θ_b | β | γ]` on the shift layout,
`[vec_C(Θ) | γ]` (Θ row-major) on the interaction layout. γ is the trailing
block on both; the interaction layout has no β.
_Avoid_: Shift block (for the whole vector), theta split
