# mltpy — Conditional Transformation Models in Python

[![CI](https://github.com/RMKruse/mltpy/actions/workflows/ci.yml/badge.svg)](https://github.com/RMKruse/mltpy/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-latest-blue)](https://rmkruse.github.io/mltpy/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

mltpy is a Python port of Torsten Hothorn's R package
[`mlt`](https://doi.org/10.18637/jss.v092.i01) and of the regression models
in `tram`. It estimates the whole conditional distribution of a response,
not only its mean. It fits a monotone Bernstein transformation `h(y|x)`
by maximum likelihood, so that `h(Y|X)` follows a chosen base distribution.
The fitted model gives the CDF, density, quantiles, hazard and simulated
samples.

**Documentation:** <https://rmkruse.github.io/mltpy/>

## The model

```
P(Y ≤ y | x) = F( h(y | x) ),   h(y | x) = a(y)ᵀθ + xᵀβ
```

F is the CDF of the chosen base distribution (normal, logistic, extreme
value, …), and a(y) is a Bernstein basis whose ascending coefficients θ make
h monotone in y. θ and β are estimated by maximum likelihood, for exact and
censored data alike. This is the sign of R `mlt::ctm`, and mltpy uses it for
every model; `tram`'s `BoxCox`, `Lm`, `Survreg`, `Lehmann` and `Polr` write
h − xᵀβ, so their R coefficients have the opposite sign. The
[theory page](https://rmkruse.github.io/mltpy/theory.html) gives the details.

## Installation

```bash
pip install mltpy
```

mltpy needs Python ≥ 3.12, numpy and scipy. Optional extras (`plots`,
`pandas`, `examples`, `docs`) are listed in the
[installation guide](https://rmkruse.github.io/mltpy/installation.html).

## Quick start

```python
import numpy as np
import mltpy

rng = np.random.default_rng(0)
y = rng.lognormal(mean=3.5, sigma=0.8, size=200).clip(0, 200)

model = mltpy.MLT(order=6, support=(0, 200))
model.fit(y)

cdf = model.predict(np.linspace(10, 180, 100), what="distribution")
median = model.predict(np.array([0.5]), what="quantile")[0]
```

## Features

- Exact, right-, left- and interval-censored responses, with optional
  covariates, weights and offsets.
- Seven base distributions: normal, logistic, minimum and maximum extreme
  value, exponential, Laplace and Cauchy.
- `tram`-style models: `BoxCox`, `Lm`, `Coxph`, `Lehmann`, `Colr`, `Polr`
  and `Survreg`. `BoxCox`, `Lm`, `Coxph`, `Colr` and `Survreg` also take
  stratified (`interacting=`) and heteroskedastic (`scaling=`) terms.
- Inference: covariance, Wald and sandwich standard errors, Wald and
  profile-likelihood confidence intervals, confidence bands, residuals,
  likelihood-ratio tests (`anova`) and Wald tests.
- Fourteen prediction types from one fitted model, computed in log space.
- Results checked against R `mlt` and `tram`.

The [vignettes](https://rmkruse.github.io/mltpy/examples/01_boxcox_regression.html)
cover Box-Cox regression, survival analysis, covariates, interacting and
scaling terms, and profile likelihood.

## Citation

If you use mltpy in scientific work, please cite the package:

```bibtex
@software{mltpy,
  author  = {Kruse, Ren{\'e}-Marcel},
  title   = {mltpy: Conditional Transformation Models in Python},
  year    = {2026},
  url     = {https://github.com/RMKruse/mltpy},
  version = {0.4.0}
}
```

and the methodological papers below; their BibTeX entries are on the
[citation page](https://rmkruse.github.io/mltpy/citation.html).

- Hothorn, T. (2020). Most Likely Transformations: The mlt Package.
  *Journal of Statistical Software*, 92(1), 1–68.
  <https://doi.org/10.18637/jss.v092.i01>
- Hothorn, T., Möst, L. and Bühlmann, P. (2018). Most Likely
  Transformations. *Scandinavian Journal of Statistics*, 45, 110–134.
  <https://doi.org/10.1111/sjos.12291>
- Hothorn, T., Kneib, T. and Bühlmann, P. (2014). Conditional
  Transformation Models. *JRSS B*, 76, 3–27.
  <https://doi.org/10.1111/rssb.12017>

## License

MIT © RMKruse
