"""Shared designs of #280: the fresh kink holdout's shift designs at n = 100."""

from __future__ import annotations

import pathlib
import sys
import warnings
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "kink-library-gate"))

import profiles  # noqa: E402

from mltpy.model import ConditionalTransformationModel  # noqa: E402
from mltpy.optimizer import OptimizerConfig  # noqa: E402


def specs() -> dict[str, Any]:
    return {s.name: s for s in profiles.designs()}


def fit(spec: Any, solver: str) -> ConditionalTransformationModel:
    case = profiles.K.make_design(spec)
    model = ConditionalTransformationModel(
        case["basis"],
        censoring=case["censoring"],
        base_distribution="laplace",
        scaling=case.get("scaling"),
        optimizer_config=OptimizerConfig(solver=solver, random_state=0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(case["y"], X=case.get("X"), weights=case.get("weights"))
    return model
