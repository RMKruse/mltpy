"""Run mltpy's quantile tests with 07-independent-spline.py patched in.

Patches three names of the imported module mltpy.model, in this process only.
No file under src/ or tests/ is written.
"""

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
new = runpy.run_path(str(Path(__file__).with_name("07-independent-spline.py")))

import mltpy.model as m  # noqa: E402

m.hyman_spline = new["monotone_spline"]
m.regularize_values = new["merge_ties"]
m.approx_sorted = lambda x, y, u: np.interp(u, x, y, left=-np.inf, right=np.inf)

tests = ["test_model_quantile_grid.py", "test_model_predict_quantile.py"]
args = ["-n", "0", "-q", "-p", "no:cacheprovider", "--no-header"]
sys.exit(pytest.main(args + [str(REPO / "tests" / t) for t in tests]))
