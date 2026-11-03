"""Build matrix.md and summary.json from results/*.json and mechanism.json."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
type Record = dict[str, Any]
CODE = {"accepted": "A", "rejected": "R", "inconclusive": "I"}


def _fit_cell(f: Record, best: float | None) -> str:
    if "final_common_anchor" not in f:
        o = str(f.get("outcome", "?"))
        return (
            "timeout"
            if o == "timeout"
            else ("n/r" if o.startswith("not run") else "exc")
        )
    fin = f["final_common_anchor"]
    mark = "✓" if f.get("converged") else "✗"
    cell = f"{mark}{CODE.get(fin['verdict'], '?')}"
    if best is not None and fin.get("F_ind") is not None:
        gap = fin["F_ind"] - best
        cell += f" {gap:+.1e}" if abs(gap) > 1e-9 else " ≈best"
    calls = f.get("trust_constr_calls") or []
    if calls:
        pen = max(c.get("max_penalty", 0.0) for c in calls)
        cell += f" ρ{pen:.0e}"
    return cell


def main() -> None:
    rows: list[Record] = []
    for p in sorted((HERE / "results").glob("*.json")):
        rows.append(json.loads(p.read_text()))
    labels = [f["fit"] for f in rows[0]["fits"]] if rows else []
    lines = [
        "# Gated reproduction matrix (#189)",
        "",
        "Cell = solver status (✓ converged / ✗ not) + independent verdict at the "
        "case's common package-default anchor (A accepted / R rejected / "
        "I inconclusive) + mean-NLL gap to the case's best accepted point "
        "(`≈best` within 1e-9) + `ρ` = largest SciPy merit penalty over the "
        "trust-constr calls. `timeout` = 90 s audit cap; `n/r` = dense "
        "trust-constr above n = 2,000 (the resource contract's case).",
        "",
        "| case | " + " | ".join(labels) + " | peak RSS MiB |",
        "|---" * (len(labels) + 2) + "|",
    ]
    summary: Record = {"cases": [], "counts": {}}
    counts: dict[str, Counter[str]] = {lab: Counter() for lab in labels}
    for r in rows:
        acc = [
            f["final_common_anchor"]["F_ind"]
            for f in r["fits"]
            if f.get("final_common_anchor", {}).get("verdict") == "accepted"
        ]
        best = min(acc) if acc else None
        cells = []
        for f in r["fits"]:
            cells.append(_fit_cell(f, best))
            fin = f.get("final_common_anchor")
            key = (
                f"{'conv' if f.get('converged') else 'noconv'}/{fin['verdict']}"
                if fin
                else str(f.get("outcome", "?"))[:20]
            )
            counts[f["fit"]][key] += 1
        lines.append(
            f"| `{r['case']}` | " + " | ".join(cells) + f" | {r['peak_rss_mib']:.0f} |"
        )
        summary["cases"].append(
            {
                "case": r["case"],
                "best_accepted_F": best,
                "fits": {
                    f["fit"]: {
                        "outcome": f.get("outcome"),
                        "converged": f.get("converged"),
                        "verdict": f.get("final_common_anchor", {}).get("verdict"),
                        "F_ind": f.get("final_common_anchor", {}).get("F_ind"),
                        "stationarity": f.get("final_common_anchor", {}).get(
                            "stationarity"
                        ),
                        "elapsed_s": f.get("elapsed_s"),
                        "trust_constr_calls": [
                            {
                                k: c.get(k)
                                for k in (
                                    "status",
                                    "sqp_iterations",
                                    "raw_rejected",
                                    "soc_tried",
                                    "max_penalty",
                                    "median_linearisation_error_rejected",
                                )
                            }
                            | {
                                "jump_min_theta_b_gap": (
                                    c.get("penalty_jump") or {}
                                ).get("min_theta_b_gap")
                            }
                            for c in f.get("trust_constr_calls") or []
                        ],
                    }
                    for f in r["fits"]
                },
            }
        )
    summary["counts"] = {k: dict(v) for k, v in counts.items()}
    lines += ["", "## Outcome counts per fit", ""]
    for k, v in counts.items():
        lines.append(f"- `{k}`: " + ", ".join(f"{a} {b}" for a, b in sorted(v.items())))
    mech_path = HERE / "mechanism.json"
    if mech_path.exists():
        mech = json.loads(mech_path.read_text())
        lines += [
            "",
            "## One-factor mechanism probes (n = 1,000)",
            "",
            "Base: scaled rows, zero offset, sparse CSR route, exact Hessian, "
            "analytic constraint Hessian, `initial_barrier_parameter = tol`, "
            "package start. Each row changes the listed factor(s). `gap@jump` = "
            "smallest θ_b difference at the first SQP step whose penalty exceeds "
            "1e6 (negative: first monotonicity row violated).",
            "",
            "| variant | seed | status / verdict | F_ind | SQP its | rejected | "
            "max ρ | gap@jump |",
            "|---|---|---|---|---|---|---|---|",
        ]
        base = mech["base"]
        for m in mech["records"]:
            diff = {k: m[k] for k in base if m[k] != base[k]} or {"base": ""}
            var = ", ".join(f"{k}={v}" if v != "" else k for k, v in diff.items())
            jump = m.get("penalty_jump") or {}
            gap = jump.get("min_theta_b_gap")
            lines.append(
                f"| {var} | {m['seed']} | {'✓' if m['converged'] else '✗'}"
                f"{CODE[m['verdict']]} (status {m['status']}) | {m['F_ind']:.9f} | "
                f"{m['sqp_iterations']} | {m['raw_rejected']} | "
                f"{m['max_penalty']:.2g} | {'—' if gap is None else f'{gap:.2g}'} |"
            )
    (HERE / "matrix.md").write_text("\n".join(lines) + "\n")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
