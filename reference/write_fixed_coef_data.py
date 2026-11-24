"""Write the issue-#231 fixed-coefficient design for the R reference.

Run with: python reference/write_fixed_coef_data.py

The issue's witness draws its response with NumPy's PCG64 generator, which R
cannot replay, so the data are drawn here and read back by the ``fixed_coef``
block of ``reference/generate_reference.R``. That block fits R ``mlt`` with
``fixed=`` (a ``lower``, an ``upper`` and an interior pin) and writes the
free-only ``Hessian``/``vcov``, ``confint`` with its ``NA`` row and the
``logLik`` df.

Writes (one number per line, 17 significant digits so R parses the exact
doubles):

    reference/fixed_coef_y.txt — 120 draws of ``lognormal(0, 1)``, seed 8917

``tests/test_fixed_coefficients.py`` redraws the data with :func:`draw` and
checks it against this file before comparing to R.
"""

from __future__ import annotations

import pathlib

import numpy as np

N = 120
SEED = 8917
OUT_DIR = pathlib.Path(__file__).parent


def draw() -> np.ndarray:
    """Draw the issue-#231 witness response.

    Returns
    -------
    np.ndarray
        Response of shape ``(N,)``.
    """
    return np.random.default_rng(SEED).lognormal(size=N)


def main() -> None:
    """Write ``fixed_coef_y.txt``."""
    np.savetxt(OUT_DIR / "fixed_coef_y.txt", draw(), fmt="%.17g")


if __name__ == "__main__":
    main()
