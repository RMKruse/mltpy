"""Write the issue-#272 scaled forced-coefficient design for the R reference.

Run with: python reference/write_forced_scaled_coef_data.py

The #240 scaled exponential vertex draws its data with NumPy's PCG64
generator, which R cannot replay, so the response is drawn here and read back
by the ``forced_scaled_coef`` block of ``reference/generate_reference.R``.
With θ0 pinned at the floor −0.2 the scaled support rows force β = 0 and
γ = 0 (ADR 0010, Decision 12), so the fit is the unconditional one with
offset 0.2 and ``Bs1(y) = -0.2``, which R fits without the covariates.

Writes (one number per line, 17 significant digits so R parses the exact
doubles):

    reference/forced_scaled_coef_y.txt — the 1000 responses

``tests/test_fixed_coefficients.py`` redraws the data with :func:`draw` and
checks the response against this file before comparing to R.
"""

from __future__ import annotations

import pathlib

import numpy as np

N = 1000
SEED = 1
OFFSET = 0.2
OUT_DIR = pathlib.Path(__file__).parent


def draw() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw the #240 scaled exponential vertex witness.

    Returns
    -------
    tuple of np.ndarray
        ``(y, X, X_scale)``: the response, shape ``(N,)``; two shift
        covariates, shape ``(N, 2)``; one scaling covariate, shape ``(N, 1)``.
    """
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(N, 2))
    X_scale = rng.normal(size=(N, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    return y, X, X_scale


def main() -> None:
    """Write ``forced_scaled_coef_y.txt``."""
    np.savetxt(OUT_DIR / "forced_scaled_coef_y.txt", draw()[0], fmt="%.17g")


if __name__ == "__main__":
    main()
