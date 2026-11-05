likelihood
==========

Zero-weight observations
------------------------

At fixed parameters and model geometry, a row with weight zero contributes
zero to the likelihood, gradient and Hessian, including supported truncation
corrections. Its entries in the score matrix and intercept score remain
aligned with the input rows and are zero. Potentially undefined numerical
contributions, such as a zero probability or invalid exact Jacobian, are
skipped for these rows.

This is likelihood neutrality. Zero-weight rows still undergo structural
validation and participate in fitting setup, including support inference,
constraint construction and initialization. They can therefore affect the
feasible set, starting values and fitted result. To obtain row-deletion
behavior, filter the response and all corresponding covariates, scaling
designs, offsets, weights and truncation bounds consistently before fitting.
Weights must remain finite and nonnegative, with positive total weight.

.. automodule:: mltpy.likelihood
   :members:
   :show-inheritance:
