# Theory

This page states the model that mltpy fits, the likelihood it maximises and
how the fitted coefficients map to R's. Hothorn, Möst & Bühlmann (2018) and
Hothorn (2020) give the full theory; the formulas below are the ones the code
evaluates.

## 1. The model and the transformation function

A conditional transformation model describes the whole conditional
distribution of a response $Y$ given covariates $x$ through one monotone
function $h(y \mid x)$, the transformation function:

$$
P(Y \le y \mid x) = F\bigl(h(y \mid x)\bigr).
$$

$F$ is the CDF of a fixed base distribution, chosen with
`base_distribution`:

| `base_distribution` | $F(z)$ |
|---|---|
| `"normal"` | $\Phi(z)$ |
| `"logistic"` | $1 / (1 + e^{-z})$ |
| `"min_extreme_value"` | $1 - \exp(-e^{z})$ |
| `"max_extreme_value"` | $\exp(-e^{-z})$ |
| `"exponential"` | $1 - e^{-z}$, $z \ge 0$ |
| `"laplace"` | standard Laplace |
| `"cauchy"` | standard Cauchy |

Because $h$ is non-decreasing in $y$, $F(h(y \mid x))$ is a distribution
function. Everything else follows from $h$ and $F$, with $f = F'$ and
$h' = \partial h / \partial y$:

- density $f(h)\,h'$ and survivor function $1 - F(h)$;
- hazard $f(h)\,h' / (1 - F(h))$ and cumulative hazard $-\log(1 - F(h))$;
- quantiles, by inverting $F(h(y \mid x))$ in $y$.

mltpy evaluates all of these in log space.

In the *linear transformation model* the covariates shift a baseline
transformation $h_Y$:

$$
h(y \mid x) = h_Y(y) + x^\top \beta = a(y)^\top \theta + x^\top \beta .
$$

An `offset` passed to `fit` or `predict` adds a fixed term $o_i$ to $h$.
mltpy uses $+\,x^\top\beta$ for every model. A larger $x^\top\beta$ raises
$P(Y \le y \mid x)$ for every $y$, so a positive coefficient makes $Y$
stochastically smaller and a negative one makes it larger.

The papers write the opposite sign. Hothorn, Möst & Bühlmann (2018, Section
4.3, "Linear Transformation Model") use the parameter
$(\vartheta_1^\top, -\beta^\top)^\top$, that is
$F_Z(h_Y(y) - \tilde{x}^\top \beta)$. Hothorn (2020, Section 2.2) writes
$P(Y \le y \mid X = x) = F_Z(h_Y(y) - \tilde{x}^\top \beta)$ and names the
Cox model as the exception with a positive shift. Both were checked against
the papers. In R, `mlt::ctm()` fits $+\,x^\top\beta$ unless the shift basis
is built with `negative = TRUE`. `tram` sets `negative = TRUE` for `BoxCox`,
`Lm`, `Survreg`, `Lehmann` and `Polr`, and `negative = FALSE` for `Coxph`
and `Colr` (checked in `tram` 1.4.7). {ref}`Section 4 <theory-tram-models>` lists
the consequences for each model.

## 2. The Bernstein basis and monotonicity

The baseline transformation is a polynomial in Bernstein form of order $M$
on the support $[a, b]$, with $u = (y - a)/(b - a)$:

$$
a_j(y) = \binom{M}{j} u^j (1 - u)^{M - j}, \qquad j = 0, \ldots, M,
\qquad h_Y(y) = \sum_{j=0}^{M} \theta_j\, a_j(y).
$$

The coefficients are ascending, from $a_0$ to $a_M$, as in R's
`basefun::Bernstein_basis`. That is the opposite of `numpy.poly1d`. The
derivative is again a Bernstein polynomial:

$$
h_Y'(y) = \frac{M}{b - a} \sum_{j=0}^{M-1} (\theta_{j+1} - \theta_j)
\binom{M-1}{j} u^j (1 - u)^{M - 1 - j}.
$$

So $h_Y$ is non-decreasing on $[a, b]$ whenever $\theta_0 \le \theta_1 \le
\cdots \le \theta_M$. With the $M \times (M+1)$ forward-difference matrix
$D$, this is the linear constraint

$$
D\theta \ge 0 .
$$

The fit imposes it as an inequality constraint; there is no
reparametrisation and no clipping. The condition is sufficient, not
necessary, for monotonicity.

`Survreg` uses the same basis in $\log y$ on $[\log a, \log b]$
(`LogBernsteinBasis`). `Lm` fixes $M = 1$, so $h_Y$ is affine. `Polr`, for
$K$ ordered levels $y_1 < \cdots < y_K$, has one cutpoint per level but the
last: $h(y_k) = \theta_k$ for $k < K$, with
$\theta_1 \le \cdots \le \theta_{K-1}$, and $h(y_K) = +\infty$.

## 3. The likelihood

Parameters are estimated by maximum likelihood under $D\theta \ge 0$. With
$h_i(\cdot) = h(\cdot \mid x_i)$, observation $i$ contributes:

| Observation | Contribution $\ell_i$ |
|---|---|
| exact, $Y = y$ | $\log f(h_i(y)) + \log h_i'(y)$ |
| right-censored, $Y > c$ | $\log\bigl(1 - F(h_i(c))\bigr)$ |
| left-censored, $Y \le c$ | $\log F(h_i(c))$ |
| interval-censored, $l < Y \le u$ | $\log\bigl(F(h_i(u)) - F(h_i(l))\bigr)$ |

mltpy evaluates the interval term with a stable log-difference of the two
CDFs, never by subtracting two rounded probabilities. An
observation truncated to $[t_l, t_r]$ (`trunc_lower`, `trunc_upper` in
`CensoredData`) is only seen when it falls in that window, so its
contribution is divided by the window's probability:

$$
\ell_i - \log\bigl(F(h_i(t_r)) - F(h_i(t_l))\bigr),
$$

with $F(h_i(-\infty)) = 0$ and $F(h_i(+\infty)) = 1$. With weights $w_i$ the
log-likelihood is $\ell(\theta) = \sum_i w_i\, \ell_i(\theta)$.

Standard errors come from the observed information, and confidence intervals
from it (Wald) or from the profile likelihood; see the
{doc}`profile-likelihood vignette <examples/06_profile_likelihood>`.

(theory-tram-models)=

## 4. The `tram` models

Each `tram` model fixes $F$ and the basis of a linear transformation model,
$P(Y \le y \mid x) = F(h_Y(y) + x^\top \beta)$. In the table, $\beta$ is
mltpy's coefficient: `theta_[p:]` with `p = order + 1`, except where an
accessor is named. "R's coefficient" is what `coef()` of the corresponding
`tram` fit estimates, and what the model's `beta_` returns. Its sign is
$-\beta$ where `tram` fits $h_Y(y) - x^\top\beta$.

| Model | $F$ | Interpretation of $\beta$ | R's coefficient |
|---|---|---|---|
| `BoxCox` | normal | shift of $Y$ on the normal scale of $h_Y$ | $-\beta$ |
| `Lm` | normal, $M = 1$ | `coef_` $= -\sigma\beta$ is the `lm` coefficient | $-\beta$; `coef(fit, as.lm = TRUE)` $=$ `coef_` |
| `Coxph` | minimum extreme value | log hazard ratio: $\Lambda(y \mid x) = \Lambda_0(y)\, e^{x^\top\beta}$ | $\beta$ |
| `Lehmann` | maximum extreme value | $F(y \mid x) = F_0(y)^{\exp(-x^\top\beta)}$ | $-\beta$ |
| `Colr` | logistic | log odds ratio of $P(Y \le y \mid x)$ | $\beta$ |
| `Survreg` | min. extreme value (Weibull), normal (log-normal), logistic (log-logistic) | shift on the scale of $h_Y(\log y)$ | $-\beta$ |
| `Polr` | logistic (default), normal, min. extreme value | `coef_`; with the logistic $F$, log odds ratio of $P(Y \le y_k \mid x)$ | $-$`coef_` |
| `MLT` (`mlt::ctm`) | any | shift on the scale of $F^{-1}$ | $\beta$ |

Notes on the table:

- **`Lm`.** With $h(y \mid x) = \theta_0 + (\theta_1 - \theta_0)(y - a)/(b - a)
  + x^\top\beta$, $Y \mid x$ is normal with
  $\sigma = (b - a)/(\theta_1 - \theta_0)$, intercept
  $\mu = a - \theta_0 \sigma$ and slope $\delta = -\sigma\beta$:
  $P(Y \le y \mid x) = \Phi\bigl((y - \mu - x^\top\delta)/\sigma\bigr)$.
  `sigma_`, `intercept_` and `coef_` return $\sigma$, $\mu$ and $\delta$;
  `sigma_` is the maximum-likelihood estimate.
- **`Survreg`.** mltpy's default is `order=6`. With `order=1` (R's affine
  baseline), $h(y \mid x) = c_0 + c_1 \log y + x^\top\beta$ with $c_1 > 0$.
  For $Z \sim F$, $\log T = (Z - c_0 - x^\top\beta)/c_1$ is an accelerated
  failure time model, and `survival::survreg`'s coefficient is
  $-\beta/c_1$.
- **`Polr`.** $P(Y \le y_k \mid x) = F(\theta_k + x^\top\beta)$ with
  $\theta_k$ = `cutpoints_[k-1]` and $\beta$ = `coef_`. `Polr` has no
  `predict()`; `predict_proba()` returns the level probabilities.

In every model a negative $\beta$ moves the conditional distribution to
larger $y$. `tests/test_tram.py::test_documented_shift_formula_and_sign` and
its `Lm` and `Polr` siblings rebuild these formulas from the public
attributes and compare them with the fitted model's CDF.

## 5. Interacting and scaling terms

**Interacting terms.** With `interacting=` (an x-basis $b(x)$ of length
$q$), the transformation itself depends on $x$ through a tensor product:

$$
h(y \mid x) = \bigl(a(y) \otimes b(x)\bigr)^\top \operatorname{vec}(\Theta)
= a(y)^\top \Theta\, b(x),
$$

with $\Theta$ of shape $(p, q)$. This gives stratified models
(`OneHotBasis`) and non-proportional effects (`BernsteinBasis` in $x$). If
every entry of $b(x)$ is non-negative, as for a non-negative partition of
unity, $h$ is non-decreasing in $y$ whenever each column of $\Theta$ is
ascending:

$$
(D \otimes I_q)\operatorname{vec}(\Theta) \ge 0 .
$$

This path takes exact responses only and has no separate $\beta$ block.

**Scaling terms.** With `scaling=` (a design $x_s$ of $q_s$ columns), the
baseline is multiplied by a positive factor:

$$
h(y \mid x_d, x_s) = h_Y(y)\, \exp\bigl(0.5\, x_s^\top \gamma\bigr)
+ x_d^\top \beta .
$$

The factor 0.5 is R's (`mlt` evaluates `exp(0.5 * ...)` on the scaling
term), so $\gamma$ has the sign and magnitude of R's scaling coefficient. In
`Lm` the conditional standard deviation becomes
$\sigma \exp(-0.5\, x_s^\top \gamma)$. Scaling combines with interacting
terms as
$\bigl(a(y) \otimes b(x)\bigr)^\top \operatorname{vec}(\Theta)\,
\exp(0.5\, x_s^\top\gamma)$; that combination is experimental, as it is in
`tram`, and `fit` warns.

## 6. mltpy's parametrisation

| Model | `theta_` | Accessors |
|---|---|---|
| shift (`MLT`, `tram` models) | $[\theta \mid \beta \mid \gamma]$, with $\theta$ of length $p = M + 1$ | `gamma_`; `tram` models: `beta_` (R's sign); `Lm`: `sigma_`, `intercept_`, `coef_` |
| interacting terms | $[\operatorname{vec}_C(\Theta) \mid \gamma]$ | `Theta_` (shape $(p, q)$), `gamma_` |
| `Polr` | $[\theta_1, \ldots, \theta_{K-1} \mid \beta]$ | `cutpoints_`, `coef_` ($\beta$), `beta_` ($-\beta$, R's sign) |

$\beta$ is absent without covariates and $\gamma$ without `scaling=`.
$\operatorname{vec}_C$ is row-major: `theta_[i * q + j] == Theta_[i, j]`.

Where this differs from R:

- **Sign of $\beta$.** R's coefficient is $-\beta$ for `BoxCox`, `Lm`,
  `Survreg`, `Lehmann` and `Polr`, and $\beta$ for `Coxph`, `Colr` and
  `mlt::ctm` ({ref}`Section 4 <theory-tram-models>`). Every `tram` model's
  `beta_` is R's coefficient. $\gamma$ and the basis coefficients have R's
  sign.
- **Order of $\Theta$.** R stores $\Theta$ column-major, with the $y$ index
  running fastest: R's vector is `Theta_.ravel(order="F")`.
- **Affine baselines.** `tram::Lm` and `tram::Survreg` parametrise the
  baseline as $c_0 + c_1 y$ (or $c_0 + c_1 \log y$); mltpy uses the order-1
  Bernstein basis on the support. Both span the same affine functions, with
  $\theta_0 = c_0 + c_1 a$ and $\theta_1 = c_0 + c_1 b$ (in $\log$ for
  `Survreg`).

## Further reading

- Design decisions: {doc}`interaction basis (ADR 0001)
  <adr/0001-tensor-product-interaction-basis>`, {doc}`scaling terms (ADR 0002)
  <adr/0002-scaling-terms>`, {doc}`scaling with interaction (ADR 0003)
  <adr/0003-scaling-with-interaction>` and the other ADRs listed in the
  navigation.
- {doc}`Implementation notes <dev/implementation-notes>`: solver dispatch,
  the `tram` layer and the intentional differences from R.
- {doc}`Profile-likelihood vignette <examples/06_profile_likelihood>`.
- Hothorn, T., Möst, L. and Bühlmann, P. (2018). Most Likely
  Transformations. *Scandinavian Journal of Statistics*, 45, 110–134.
  <https://doi.org/10.1111/sjos.12291>
- Hothorn, T. (2020). Most Likely Transformations: The mlt Package.
  *Journal of Statistical Software*, 92(1), 1–68.
  <https://doi.org/10.18637/jss.v092.i01>
