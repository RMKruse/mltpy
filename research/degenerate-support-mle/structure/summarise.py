"""Tables for the #225 structure facts, from the three JSON files.

    .venv/bin/python research/degenerate-support-mle/structure/summarise.py \
        > research/degenerate-support-mle/structure/summary.md
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


def short(case: str) -> str:
    return case.replace("coverage_interval_", "")


def g(x: Any, f: str = ".3g") -> str:
    return "–" if x is None else format(x, f)


def facts_1_3() -> None:
    d = json.loads((HERE / "kkt_structure.json").read_text())
    print("## Facts 1–3 per design (tau = 1e-7; every point, every tau)\n")
    groups: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for p in d["points"]:
        groups[(p["case"], p["point"].startswith("reconstructed"))].append(p)
    print(
        "| design | points | active rows | rank | MFCQ t* | r* (LP) | Σμ range "
        "(tight) | max-min μ | positive rows in a vertex μ | dim C | "
        "max abs(Z) on θ0,β,γ | min eig Zᵀ∇²L Z | min eig ∇²L (full) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (case, exact), pts in sorted(groups.items(), key=lambda kv: (kv[0][0], not kv[0][1])):
        rows = [q for p in pts for q in p["per_threshold"].values()]
        t = [r["mfcq"]["t_star"] for r in rows]
        rs = [r["multipliers"]["r_star"] for r in rows]
        smin = [r["multipliers"]["tight"]["sum_min"] for r in rows]
        smax = [r["multipliers"]["tight"]["sum_max"] for r in rows]
        mm = [r["multipliers"]["tight"]["maxmin_t"] for r in rows]
        so = [r["second_order"] for r in rows]
        vert = rows[0]["multipliers"]["tight"]["positive_pattern"]["mu_sum_min"]
        full = [
            min(v["eig_HL_full"][0] for v in s["per_multiplier"].values()) for s in so
        ]
        label = "reconstructed vertex" if exact else f"{len(pts)} solver fits"
        print(
            f"| `{short(case)}` | {label} | {set(r["n_active"] for r in rows)} | "
            f"{set(r['rank'] for r in rows)} | {min(t):.4f}–{max(t):.4f} | "
            f"{max(rs):.1e} | {min(smin):.4f}–{max(smax):.4f} | "
            f"{min(mm):.2e}–{max(mm):.2e} | {vert['n_positive']} "
            f"(support rank {vert['rank_positive_support_on_block']}) | "
            f"{set(s['dim_span_C'] for s in so)} | "
            f"{max(s['Z_weight_on_theta0_beta_gamma'] for s in so):.1e} | "
            f"{min(s['sosc_min_eig'] for s in so):.6f}–"
            f"{max(s['sosc_min_eig'] for s in so):.6f} | {min(full):.3f} |"
        )
    print()
    print("Reconstructed vertices:\n")
    for case, e in d["exact_points"].items():
        print(
            f"- `{short(case)}`: θ = {np.round(e['theta'], 12).tolist()}, "
            f"F = {e['F']:.15f}, Newton steps {e['newton_iterations']}, "
            f"reduced gradient {e['reduced_grad_inf']:.1e}, "
            f"monotonicity slacks {np.round(e['mono_slacks'], 6).tolist()}"
        )
    print()
    print("Per-row multiplier ranges (reconstructed vertex, tight ε):\n")
    for p in d["points"]:
        if not p["point"].startswith("reconstructed"):
            continue
        m = p["per_threshold"]["1e-07"]["multipliers"]["tight"]
        mn, mx = np.array(m["mu_row_min"]), np.array(m["mu_row_max"])
        so = p["per_threshold"]["1e-07"]["second_order"]
        print(
            f"- `{short(p['case'])}`: monotonicity row μ ∈ [{mn[0]:.7f}, {mx[0]:.7f}]; "
            f"support rows: min μ_i = {mn[1:].max():.1e} for all 150, "
            f"max μ_i ∈ [{mx[1:].min():.3f}, {mx[1:].max():.3f}]; "
            f"eig Zᵀ∇²F Z = {np.round(so['eig_ZHFZ'], 6).tolist()}; "
            f"Hessian check (analytic vs FD of oracle gradient) "
            f"{p['hess_analytic_vs_fd_of_oracle_grad']:.1e}; G = "
            f"{np.round(p['G'], 6).tolist()}"
        )
    print()


def fact_4() -> None:
    d = json.loads((HERE / "gamma_profile.json").read_text())
    print("## Fact 4: γ profile\n")
    print(
        "| design | v(0) | min over γ≠0 of v(γ)−v(0) | v(±0.1)−v(0) | v(±1)−v(0) | "
        "v(±6)−v(0) | slope right (DQ 1e-5 / LP) | slope left (DQ 1e-5 / LP) | "
        "worst rel. stationarity | worst primal | max start spread | "
        "abs(F_s − F_oracle) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in d["designs"]:
        grid = {x["gamma"]: x for x in r["grid"]}
        gs = np.array(sorted(grid))
        v = np.array([grid[x]["v_minus_v0"] for x in gs])

        def at(x: float) -> float:
            return float(v[np.argmin(np.abs(gs - x))])

        dq = r["difference_quotients"]["1e-05"]
        lp = r["one_sided_lp"]["tight"]
        print(
            f"| `{short(r['case'])}` | {r['v0']:.13f} | {v[gs != 0].min():.2e} | "
            f"{at(-0.1):.4f} / {at(0.1):.4f} | {at(-1):.3f} / {at(1):.3f} | "
            f"{at(-6):.4g} / {at(6):.4g} | {dq['right']:+.5f} / "
            f"{lp['v_right_slope']:+.5f} | {dq['left']:+.5f} / "
            f"{lp['v_left_slope']:+.5f} | {r['worst_best_rel_stationarity']:.1e} | "
            f"{r['worst_best_primal']:.1e} | {r['max_spread_over_kkt_starts']:.1e} | "
            f"{r['max_abs_F_smooth_minus_original_oracle']:.1e} |"
        )
    print()
    for r in d["designs"]:
        grid = sorted(r["grid"], key=lambda x: x["gamma"])
        gs = np.array([x["gamma"] for x in grid])
        v = np.array([x["v_minus_v0"] for x in grid])
        act = sorted({x["best_n_active_support"] for x in grid})
        right = bool(np.all(np.diff(v[gs >= 0]) > 0))
        left = bool(np.all(np.diff(v[gs <= 0][::-1]) > 0))
        print(
            f"- `{short(r['case'])}`: {len(grid)} slices; v strictly increasing in |γ| "
            f"on each side: {right and left}; active support rows at the slice "
            f"optimum: {act} (150 only at γ = 0); slices with no KKT-confirmed start: "
            f"{len(r['slices_without_kkt_start'])}"
        )
    print()


def fact_5() -> None:
    d = json.loads((HERE / "breadth.json").read_text())
    fits = d["fits"]
    print("## Fact 5: breadth\n")
    cls: dict[str, list[dict]] = defaultdict(list)
    for r in fits:
        if not r["support_form"].startswith("nonlinear"):
            key = "A. linear single row θ0 ≥ 0 (zero offset, no shift)"
        elif r["offset"] == "varying":
            key = "B. nonlinear rows, varying offset"
        elif r["offset"] == "constant":
            key = "C. nonlinear rows, constant nonzero offset"
        else:
            key = "D. nonlinear rows, zero offset + shift"
        cls[key].append(r)
    print(
        "| class | fits | converged | verdicts | all support rows active | "
        "active support rows (τ=1e-7) | rank / columns |"
    )
    print("|---|---|---|---|---|---|---|")
    for key in sorted(cls):
        rs = cls[key]
        verdicts = defaultdict(int)
        for r in rs:
            verdicts[r["verdict"]] += 1
        act = [r["per_threshold"]["1e-07"]["n_active_support"] for r in rs]
        rc = sorted(
            {
                f"{r['per_threshold']['1e-07']['rank']}/"
                f"{r['per_threshold']['1e-07']['columns']}"
                for r in rs
            }
        )
        print(
            f"| {key} | {len(rs)} | {sum(r['converged'] for r in rs)} | "
            f"{dict(verdicts)} | {sum(r['all_support_active_1e-7'] for r in rs)} | "
            f"{min(act)}–{max(act)} | {', '.join(rc)} |"
        )
    print()
    print("Structure of the all-active fits (library gradient and Hessian, τ = 1e-7):\n")
    print(
        "| class | fits | θ0 + c, β at fit | γ at fit | MFCQ t* | max-min μ | "
        "dim C | max abs(Z) on γ | min eig Zᵀ∇²L Z | min eig ∇²L full |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key in ("C. nonlinear rows, constant nonzero offset",
                "D. nonlinear rows, zero offset + shift"):
        rs = [r for r in cls[key] if "structure" in r]
        s = [r["structure"] for r in rs]
        c = [0.0 if r["offset_value"] is None else r["offset_value"] for r in rs]
        dev = max(
            max(abs(r["theta0"] + ci), float(np.max(np.abs(r["beta"]), initial=0.0)))
            for r, ci in zip(rs, c, strict=True)
        )
        gam = [float(np.max(np.abs(r["gamma"]))) for r in rs]
        print(
            f"| {key} | {len(rs)} | ≤ {dev:.1e} | |γ| ∈ [{min(gam):.2g}, "
            f"{max(gam):.2g}] | {min(x['mfcq_t_star'] for x in s):.3f}–"
            f"{max(x['mfcq_t_star'] for x in s):.3f} | "
            f"{min(x['maxmin_t'] for x in s):.1e}–{max(x['maxmin_t'] for x in s):.1e} | "
            f"{sorted({x['dim_critical_subspace'] for x in s})} | "
            f"{min(x['Z_weight_on_gamma'] for x in s):.1e}–"
            f"{max(x['Z_weight_on_gamma'] for x in s):.1e} | "
            f"{min(x['min_eig_reduced_lagrangian'] for x in s):.1e}–"
            f"{max(x['min_eig_reduced_lagrangian'] for x in s):.1e} | "
            f"{min(x['min_eig_full_lagrangian'] for x in s):.3f}–"
            f"{max(x['min_eig_full_lagrangian'] for x in s):.1e} |"
        )
    print()
    print("Every fit:\n")
    print(
        "| family | design | n | censoring | q_d | offset | support rows | "
        "converged | verdict | active support | rank/cols |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in fits:
        p = r["per_threshold"]["1e-07"]
        off = r["offset"] if r["offset_value"] is None else f"{r['offset_value']:+g}"
        print(
            f"| {r['family']} | `{r['name']}` | {r['n']} | {r['censoring']} | "
            f"{r['q_d']} | {off} | {r['support_form']} | {r['converged']} | "
            f"{r['verdict']} | {p['n_active_support']}/{r['support_rows']} | "
            f"{p['rank']}/{p['columns']} |"
        )


def main() -> None:
    print("# Summary tables (generated by summarise.py)\n")
    facts_1_3()
    fact_4()
    fact_5()


if __name__ == "__main__":
    main()
