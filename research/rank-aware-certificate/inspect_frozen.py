"""Extract research evidence at saved points; never run or replace a solver/checker."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "frozen_builder", ROOT / "research/sparse-support-acceptance/run.py"
)
assert SPEC is not None and SPEC.loader is not None
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)
S = BUILDER.S


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def polynomial(y, degree):
    """Direct binomial formula, independent of the library and oracle bases."""
    return np.column_stack(
        [
            math.comb(degree, j) * y**j * (1 - y) ** (degree - j)
            for j in range(degree + 1)
        ]
    )


def closed_form(z, theta, interaction):
    """Exponential exact/right NLL, gradient, Hessian; support fixed at [0, 1]."""
    exact = np.isfinite(z["y_exact"])
    y = np.where(exact, z["y_exact"], z["y_lower"])
    degree = 8 if interaction else 2
    B = polynomial(y, degree)
    low = polynomial(y, degree - 1)
    D = degree * (np.pad(low, ((0, 0), (1, 0))) - np.pad(low, ((0, 0), (0, 1))))
    if interaction:
        bx = polynomial(z["X"][:, 0], 1)
        Q = (B[:, :, None] * bx[:, None, :]).reshape(len(y), -1)
        R = (D[:, :, None] * bx[:, None, :]).reshape(len(y), -1)
        w = np.ones(len(y))
    else:
        Q = np.column_stack([B, z["X"]])
        R = np.column_stack([D, np.zeros_like(z["X"])])
        w = z["weights"]
    h, hp = Q @ theta + z["offset"], R @ theta
    assert np.all(h >= 0) and np.all(hp[exact] > 0)
    assert np.all(np.isinf(z["y_upper"][~exact]))
    F = (w @ h - w[exact] @ np.log(hp[exact])) / w.sum()
    grad = (w @ Q - (w[exact] / hp[exact]) @ R[exact]) / w.sum()
    H = (R[exact].T * (w[exact] / hp[exact] ** 2)) @ R[exact] / w.sum()
    return F, grad, np.linalg.eigvalsh(H), float(h.min()), float(hp[exact].min())


def adversaries():
    def quadratic(t):
        return (t[0] + 1) ** 2 + t[1] ** 2, 2 * (t + [1.0, 0.0])

    prob = S.Problem(
        1,
        quadratic,
        quadratic,
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        np.zeros(2),
        np.zeros((0, 2)),
        np.zeros(0),
        np.zeros(2),
    )
    optimum = S.check(prob, np.zeros(2))
    descent = S.check(prob, np.array([0.0, 1.0]))
    assert optimum["verdict"] == descent["verdict"] == "inconclusive"
    assert all(r["pass"] for r in optimum["per_threshold"].values())
    assert all(
        not r["pass"] and r["stationarity"] == 2
        for r in descent["per_threshold"].values()
    )

    def linear(t):
        return float(t[0]), np.ones(1)

    def nonlinear(t):
        return -(t**2), np.array([[-2 * t[0]]])

    degenerate = S.Problem(
        1,
        linear,
        linear,
        np.zeros((0, 1)),
        np.zeros(0),
        np.zeros((0, 1)),
        np.zeros(0),
        np.zeros(1),
        nl=nonlinear,
    )
    cq = S.check(degenerate, np.zeros(1))
    assert cq["verdict"] == "inconclusive"
    assert all(r["stationarity"] == 1 for r in cq["per_threshold"].values())
    return {
        "duplicate_optimum": optimum,
        "duplicate_descent": descent,
        "failed_CQ_singleton": cq,
    }


def serialize(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    saved_path = ROOT / "research/sparse-support-acceptance/results.json"
    frozen = json.loads(saved_path.read_text())
    arrays, records = {}, []
    original_check = S.check
    for index, saved in enumerate(frozen["records"]):
        if saved["job"][0] == "shift_100000":
            continue  # Resource-only probe has no saved independent certificate.
        theta = np.array(saved["theta"])
        point = SimpleNamespace(
            theta=theta,
            converged=saved["converged"],
            solver_message=saved["message"],
            n_iter=saved["n_iter"],
            log_likelihood=saved.get("log_likelihood"),
        )
        captured = {}

        def observe(prob, returned):
            assert np.array_equal(returned, theta)
            captured.update(prob=prob, certificate=original_check(prob, returned))
            return captured["certificate"]

        def frozen_fit(model, *args, **kwargs):
            model.result_ = point
            return model

        with (
            patch.object(BUILDER.opt, "optimize", return_value=point),
            patch.object(BUILDER.opt, "_restart_loop", BUILDER.opt._restart_loop),
            patch.object(BUILDER.MLT, "fit", frozen_fit),
            patch.object(S, "check", observe),
        ):
            replay = BUILDER.worker(saved["job"])
        cert, prob = captured["certificate"], captured["prob"]
        assert cert["verdict"] == saved["gate"]["verdict"]
        if "data_sha256" in saved:
            assert replay["data_sha256"] == saved["data_sha256"]
        assert len(cert["per_threshold"]) == 3
        summary = {
            "job": saved["job"],
            "frozen_theta": saved["theta"],
            "original_gate": saved["gate"],
            "certificate": cert.copy(),
            "array_prefix": f"r{index}_",
            "n_constraints": len(prob.b) + len(prob.s_nl),
            "n_parameters": len(theta),
        }
        f, grad = prob.f_ind(theta)
        arrays[f"r{index}_gradient_mean"] = grad / prob.W
        for key in (
            "raw_slack",
            "raw_equality",
            "normalized_slack",
            "normalized_equality",
        ):
            arrays[f"r{index}_{key}"] = summary["certificate"].pop(key)
        for tau, row in cert["per_threshold"].items():
            summary["certificate"]["per_threshold"][tau] = row.copy()
            for key in ("active", "lambda_eq", "mu_ineq"):
                arrays[f"r{index}_{tau}_{key}"] = row[key]
                summary["certificate"]["per_threshold"][tau].pop(key)
            summary["certificate"]["per_threshold"][tau]["min_mu"] = (
                float(row["mu_ineq"].min()) if row["mu_ineq"].size else None
            )
        summary["all_residual_thresholds_pass"] = all(
            row["pass"] for row in cert["per_threshold"].values()
        )
        if "data_sha256" in saved:
            path = BUILDER.CORPUS / "data" / (saved["job"][0] + ".npz")
            with np.load(path) as z:
                F, G, eigenvalues, h_min, hp_min = closed_form(
                    z, theta, "interaction" in saved["job"][0]
                )
                label = saved["job"][1]
                start_key = None if label == "package default" else "start_" + label
                summary["start"] = {
                    "key": start_key,
                    "theta": None if start_key is None else z[start_key].tolist(),
                    "canonical_anchor": z["anchor"].tolist(),
                    "package_default_not_saved": label == "package default",
                }
            dF, dG = abs(F - f / prob.W), float(np.max(np.abs(G - grad / prob.W)))
            assert dF < 1e-10 and dG < 1e-8
            summary["closed_form_calibration"] = {
                "value_error": dF,
                "gradient_max_error": dG,
                "hessian_eigenvalues": eigenvalues,
                "h_min": h_min,
                "h_prime_exact_min": hp_min,
                "data_sha256": saved["data_sha256"],
            }
        records.append(summary)
    assert len(records) == 37
    np.savez_compressed(HERE / "certificates.npz", **arrays)
    source_paths = [
        Path(__file__),
        saved_path,
        ROOT / "research/sparse-support-acceptance/run.py",
        ROOT / "tests/_solver_checker.py",
        ROOT / "tests/_likelihood_oracle.py",
        ROOT / "src/mltpy/likelihood.py",
    ]
    payload = {
        "inspection_base": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "frozen_base": frozen["base"],
        "frozen_optimizer_sha256": frozen["optimizer_sha256"],
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "gates": S.GATES,
        "records": records,
        "adversaries": adversaries(),
        "certificates_sha256": digest(HERE / "certificates.npz"),
    }
    (HERE / "results.json").write_text(
        json.dumps(payload, default=serialize, indent=2) + "\n"
    )
    with (HERE / "thresholds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "start",
                "restarts",
                "threshold",
                "n_active",
                "rank",
                "rank_x10",
                "rank_x0.1",
                "primal_violation",
                "stationarity",
                "min_mu",
                "dual_violation",
                "complementarity_sum",
                "complementarity_max",
                "residual_pass",
                "checker_verdict",
            ]
        )
        for record in records:
            for tau, row in record["certificate"]["per_threshold"].items():
                writer.writerow(
                    [
                        *record["job"],
                        tau,
                        row["n_active"],
                        row["rank"],
                        *row["rank_x10"],
                        record["certificate"]["primal_viol"],
                        row["stationarity"],
                        row["min_mu"],
                        row["dual_viol"],
                        row["complementarity_sum"],
                        row["complementarity_max"],
                        row["pass"],
                        record["certificate"]["verdict"],
                    ]
                )
    print(
        json.dumps(
            {
                "records": len(records),
                "residual_pass_all": sum(
                    r["all_residual_thresholds_pass"] for r in records
                ),
                "output": str(HERE),
            }
        )
    )


if __name__ == "__main__":
    main()
