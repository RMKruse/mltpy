"""The suite's warning configuration (#307)."""

import tomllib
import warnings
from pathlib import Path

from mltpy import ConvergenceWarning

_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_convergence_warning_is_ignored_inside_tests() -> None:
    assert any(
        action == "ignore" and category is ConvergenceWarning
        for action, _, category, _, _ in warnings.filters
    )


def test_ini_filterwarnings_does_not_import_mltpy() -> None:
    # pytest resolves an ini filter's category while it reads its
    # configuration, before pytest-cov starts. A filter naming an mltpy class
    # imports mltpy unmeasured, and every import-time line reads as missed.
    with _PYPROJECT.open("rb") as fh:
        ini = tomllib.load(fh)["tool"]["pytest"]["ini_options"]
    assert not any("mltpy" in entry for entry in ini.get("filterwarnings", []))
