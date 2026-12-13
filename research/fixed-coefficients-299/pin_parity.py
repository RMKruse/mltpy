"""pytest plugin: compare the fit result's pins with the model's own derivation.

Run with ``PYTHONPATH=<tree>/src:research/fixed-coefficients-299
PIN_LOG=<dir> pytest tests/ -p pin_parity``. Each xdist worker writes
``<dir>/<worker>.jsonl``; ``summary.py`` counts the lines.

Before #299 the model derived its fixed coefficients from the training data a
second time (``fit()``) and a third (``_profile_bounds``). This plugin keeps
that derivation, copied from ``model.py`` at ``cb442ff``, and checks it
against ``OptimizationResult.fixed_coefficients``:

* ``kind = "fit"``: after every successful ``ConditionalTransformationModel.fit``,
  ``sorted(result_.fixed_coefficients)`` against ``_fixed_idx_`` (the
  acceptance criterion), and the full ``{index: value}`` mapping against the
  old derivation on ``optimizer_config``.
* ``kind = "profile"``: on every ``_profile_bounds(j)`` call, the result's
  pins against the old derivation on ``_profile_base_config()``, and the
  returned bounds against the bounds the old code computes from its own pins.

Every line records ``ok``; any ``ok = false`` is a disagreement.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

_DIR = os.environ["PIN_LOG"]


def _write(rec: dict[str, Any]) -> None:
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    with open(os.path.join(_DIR, f"{worker}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def _test() -> str:
    return os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]


def _pins_dict(pins: Any) -> dict[str, float]:
    return {str(int(k)): float(v) for k, v in sorted(dict(pins).items())}


def pytest_configure(config: Any) -> None:
    from mltpy._rows import _feasible_ranges, _parameter_pins
    from mltpy.basis import InteractionBasis
    from mltpy.model import ConditionalTransformationModel as CTM

    def old_fit_pins(model: Any) -> dict[int, float]:
        """``fit()``'s derivation at cb442ff, on the cached training data."""
        if model.optimizer_config is None or isinstance(
            model.basis, InteractionBasis
        ):
            return {}
        rows = model._profile_rows()  # the same rows, on the cached data
        c = model.optimizer_config
        return _parameter_pins(
            model.basis.order + 1,
            rows,
            fixed_params=c.fixed_params,
            lower=c.lower,
            upper=c.upper,
        )

    def old_profile(model: Any, j: int) -> tuple[dict[int, float], Any]:
        """``_profile_bounds``'s pins and bounds at cb442ff."""
        if isinstance(model.basis, InteractionBasis):
            return {}, (None, None)
        n_params = model.basis.order + 1
        rows = model._profile_rows()
        c = model._profile_base_config()
        if rows is not None:
            pins = _parameter_pins(
                n_params,
                rows,
                fixed_params=c.fixed_params,
                lower=c.lower,
                upper=c.upper,
            )
            lo, hi = _feasible_ranges(pins, rows, [int(j)])[int(j)]
            return pins, (
                float(lo) if np.isfinite(lo) else None,
                float(hi) if np.isfinite(hi) else None,
            )
        pins = _parameter_pins(
            n_params, fixed_params=c.fixed_params, lower=c.lower, upper=c.upper
        )
        if j >= n_params:
            return pins, (None, None)
        left = [i for i in pins if i < j]
        right = [i for i in pins if j < i < n_params]
        lower = float(pins[max(left)]) if left else None
        upper = float(pins[min(right)]) if right else None
        return pins, (lower, upper)

    orig_fit = CTM.fit

    def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig_fit(self, *args, **kwargs)
        if getattr(self, "result_", None) is None or self._fixed_idx_ is None:
            return out
        new = self.result_.fixed_coefficients
        idx = [int(i) for i in self._fixed_idx_]
        old = old_fit_pins(self)
        ok_idx = sorted(int(k) for k in new) == idx
        ok_map = _pins_dict(new) == _pins_dict(old)
        _write(
            {
                "kind": "fit",
                "test": _test(),
                "model": type(self).__name__,
                "n_pins": len(new),
                "ok": ok_idx and ok_map,
                "ok_idx": ok_idx,
                "ok_map": ok_map,
                "new": _pins_dict(new),
                "old": _pins_dict(old),
                "fixed_idx": idx,
            }
        )
        return out

    CTM.fit = fit  # type: ignore[method-assign]

    orig_bounds = CTM._profile_bounds

    def profile_bounds(self: Any, j: int) -> Any:
        out = orig_bounds(self, j)
        old_pins, old_bounds = old_profile(self, j)
        new = self.result_.fixed_coefficients
        ok_pins = _pins_dict(new) == _pins_dict(old_pins)
        ok_bounds = tuple(out) == tuple(old_bounds)
        _write(
            {
                "kind": "profile",
                "test": _test(),
                "j": int(j),
                "n_pins": len(new),
                "ok": ok_pins and ok_bounds,
                "ok_pins": ok_pins,
                "ok_bounds": ok_bounds,
                "new": _pins_dict(new),
                "old": _pins_dict(old_pins),
                "bounds": list(out),
                "old_bounds": list(old_bounds),
            }
        )
        return out

    CTM._profile_bounds = profile_bounds  # type: ignore[method-assign]
