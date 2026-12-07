"""Write the issue-#262 forced-coefficient design for the R reference.

Run with: python reference/write_forced_coef_data.py

The support-floor witness of #257 draws its response with NumPy's PCG64
generator, which R cannot replay, so the data are drawn here and read back by
the ``forced_coef`` block of ``reference/generate_reference.R``. That block
fits R ``mlt`` with the forced coefficients written out in ``fixed=`` and
writes the coefficients and the ``logLik`` with its df.

Writes (one number per line, 17 significant digits so R parses the exact
doubles):

    reference/forced_coef_y.txt — 40 draws of ``exponential(1)``, seed 0

``tests/test_fixed_coefficients.py`` redraws the data with :func:`draw` and
checks it against this file before comparing to R.
"""

from __future__ import annotations

import pathlib

import numpy as np

N = 40
SEED = 0
OUT_DIR = pathlib.Path(__file__).parent


def draw() -> np.ndarray:
    """Draw the issue-#257 support-floor witness response.

    Returns
    -------
    np.ndarray
        Response of shape ``(N,)``.
    """
    return np.random.default_rng(SEED).exponential(size=N)


def main() -> None:
    """Write ``forced_coef_y.txt``."""
    np.savetxt(OUT_DIR / "forced_coef_y.txt", draw(), fmt="%.17g")


if __name__ == "__main__":
    main()
