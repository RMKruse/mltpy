"""Shared pytest fixtures."""

import _survreg_residual_ref
import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def survreg_residual_ref() -> dict[str, np.ndarray]:
    """R's shift-path ``Survreg`` residual and trafo reference (#291)."""
    return _survreg_residual_ref.load_ref()
