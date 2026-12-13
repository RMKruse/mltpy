mltpy — Conditional Transformation Models
==========================================

Python port of Hothorn's R ``mlt`` package. Fit flexible conditional
distributions to continuous, censored, or covariate-dependent data using
monotone Bernstein-polynomial transformations.

From a single fitted model, mltpy exposes the cumulative distribution,
density, quantile, and hazard functions — and can simulate synthetic
observations. The methodology is described in Hothorn, Kneib & Bühlmann
(2014) and Hothorn (2020).

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   installation
   quickstart
   theory

.. toctree::
   :maxdepth: 1
   :caption: Vignettes

   examples/01_boxcox_regression
   examples/02_survival_analysis
   examples/03_regression_covariates
   examples/04_interacting_terms
   examples/05_scaling_terms
   examples/06_profile_likelihood
   examples/07_stratified_heteroskedastic

.. toctree::
   :maxdepth: 1
   :caption: API Reference

   api/variables
   api/basis
   api/constraints
   api/likelihood
   api/optimizer
   api/model
   api/tram

.. toctree::
   :maxdepth: 1
   :caption: Design decisions

   adr/0001-tensor-product-interaction-basis
   adr/0002-scaling-terms
   adr/0003-scaling-with-interaction
   adr/0004-auglag-stall-acceptance
   adr/0005-exponential-scaling-constraint
   adr/0006-objective-translation-invariance
   adr/0007-truncated-search-default
   adr/0008-auglag-active-set-polish
   adr/0009-convex-kkt-certificate
   adr/0010-fixed-coefficient-inference
   adr/0011-mfcq-certificate
   adr/0012-trust-constr-barrier-polish
   adr/0013-truncated-data-driven-start
   adr/0014-singular-hessian-r-ridge
   adr/0015-mfcq-library-gate
   adr/0016-trust-constr-fallback-walled-exponential
   adr/0017-kink-certificate
   adr/0018-kink-certificate-library-gate
   adr/0019-profile-basin-jumps

.. toctree::
   :maxdepth: 1
   :caption: Project

   citation
