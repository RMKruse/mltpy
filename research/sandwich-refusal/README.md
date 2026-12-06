# Sandwich and other consumers of a refused covariance (#251)

Code `7bd0622`, `.venv` Python, run from the repository root.

- `consumers.py` → `consumers.out`: at the two verified witnesses of #240
  where R `mlt::vcov.mlt` stops with "Hessian is not invertible" (the shallow
  truncated point and the scaled exponential vertex), the bread `vcov()` has
  negative diagonal entries (down to −0.21 and −1.84). `sandwich_se()` and
  `wald_test(vcov="sandwich")` return finite values; `wald_test(vcov=
  "information")` returns W < 0 with p = 1 on several coordinates (W = −65.6
  on the truncated θ₄, −1411 on the scaled vertex's θ₆); `confband()` clips
  the variance to 0 and returns a zero-width band. (The scaled vertex's
  `confband()` call errors on its missing `X`; not a finding.)
- `exp_rounding.py` → `exp_rounding.out`: 160 unconditional exponential
  default fits (seeds 0–39, n ∈ {50, 200}, order ∈ {3, 6}). On 29 the default
  `vcov()` (bordered active-set form; R would use its ridge) has one diagonal
  entry below zero, at worst −4.0e-17: the variance of θ₀, which the active
  support row pins and whose exact value is 0. Under R's rule
  `any(diag < 0)` these fits would be refused although R refuses none of them.
