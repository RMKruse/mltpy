"""Write the issue-#249 truncated vcov witness for the R reference.

Run with: python reference/write_trunc_vcov_data.py

The witness is ``features_27_s1`` from issue #240: 100 responses in (0, 1),
two-sided truncation at (0.01, 0.99), offset 0.3, normal link, Bernstein
order 4 on support (0, 1). Its response is drawn with NumPy's PCG64
generator, which R cannot replay, so the data are drawn here and read back by
the ``trunc_vcov`` block of ``reference/generate_reference.R``. That block fits
R ``mlt`` and writes ``coef``, ``Hessian`` and ``vcov`` at R's fit, and
``Hessian`` and R's refusal at the shallow point below.

Writes (one number per line, 17 significant digits so R parses the exact
doubles):

    reference/trunc_vcov_y.txt — the 100 responses
    reference/trunc_vcov_shallow_mltpy_theta.txt — mltpy's auglag θ̂ from the
        linear start, the verified shallow basin (NLL/n −0.3027) whose Hessian
        is indefinite. Since ADR 0013 the default fit starts from R's
        data-driven start and reaches the lower basin instead, so the fit here
        disables the data-driven start, as ``SimpleWitness.fit`` in
        ``tests/test_unverified_inference.py`` does. This file is an input to
        R, not an expected value: R evaluates its ``Hessian`` and ``vcov``
        there.

``tests/test_vcov.py`` redraws the data with :func:`draw` and checks both files
against a fresh draw and fit before comparing to R.
"""

from __future__ import annotations

import pathlib
import warnings

import numpy as np

from mltpy import MLT, CensoredData, OptimizerConfig, optimizer

N = 100
SEED = 1
OFFSET = 0.3
TRUNCATION = (0.01, 0.99)
OUT_DIR = pathlib.Path(__file__).parent


def draw() -> np.ndarray:
    """Draw the issue-#240 witness response ``features_27_s1``.

    Returns
    -------
    np.ndarray
        Response of shape ``(N,)`` in ``(0.05, 0.95)``.
    """
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(N, 2)) * 0.5
    latent = 1 / (1 + np.exp(-(X[:, 0] + rng.logistic(size=N)) / 2))
    return np.asarray(0.05 + 0.9 * latent, dtype=np.float64)


def censored(y: np.ndarray) -> CensoredData:
    """Exact responses with the witness's two-sided truncation."""
    n = y.size
    return CensoredData(
        exact=y.copy(),
        lower=y.copy(),
        upper=y.copy(),
        trunc_lower=np.full(n, TRUNCATION[0]),
        trunc_upper=np.full(n, TRUNCATION[1]),
    )


def shallow_fit(y: np.ndarray) -> MLT:
    """auglag from the linear start: the verified shallow basin.

    The data-driven start (ADR 0013) is disabled for this fit only.
    """
    model = MLT(
        order=4,
        support=(0.0, 1.0),
        optimizer_config=OptimizerConfig(solver="auglag"),
    )
    saved = optimizer._data_driven_start
    optimizer._data_driven_start = lambda *a, **k: None  # type: ignore[assignment]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(censored(y), offset=np.full(y.size, OFFSET))
    finally:
        optimizer._data_driven_start = saved  # type: ignore[assignment]
    return model


def main() -> None:
    """Write ``trunc_vcov_y.txt`` and ``trunc_vcov_shallow_mltpy_theta.txt``."""
    y = draw()
    model = shallow_fit(y)
    if model.result_ is None or not model.result_.converged:
        raise RuntimeError(
            "expected the linear-start auglag fit to verify the shallow basin, "
            "received an unverified fit"
        )
    np.savetxt(OUT_DIR / "trunc_vcov_y.txt", y, fmt="%.17g")
    np.savetxt(
        OUT_DIR / "trunc_vcov_shallow_mltpy_theta.txt", model.theta_, fmt="%.17g"
    )


if __name__ == "__main__":
    main()
