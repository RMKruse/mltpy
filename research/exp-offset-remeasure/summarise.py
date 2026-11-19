"""Tables for #212 from ``results.json``, ``diagnosis.json`` and the audit.

    .venv/bin/python research/exp-offset-remeasure/summarise.py > \
      research/exp-offset-remeasure/summary.md
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "solver-correctness-audit" / "results.json"
SOLVERS = ("auglag", "slsqp", "trust-constr")
SHORT = {"accepted": "A", "rejected": "R", "inconclusive": "I"}
GATES = {"stationarity": 1e-6, "dual_viol": 1e-8, "complementarity_sum": 1e-6}

type Record = dict[str, Any]


def _f(x: Any) -> float:
    return float("nan") if x is None or isinstance(x, str) else float(x)


def _short(case: str) -> str:
    return case.removeprefix("coverage_interval_")


def _label(start: str) -> str:
    return start.split(" (")[0].split(":")[0]


def residuals_pass(diag: Record) -> bool:
    """Every residual gate at every activity threshold (rank aside)."""
    per = diag["feasible_side"]["per_threshold"]
    return bool(per) and all(
        _f(v[k]) <= tol for v in per.values() for k, tol in GATES.items()
    )


def main() -> None:
    d = json.loads((HERE / "results.json").read_text())
    diag = json.loads((HERE / "diagnosis.json").read_text())
    recs: list[Record] = d["records"]
    prov = d["provenance"]
    cases = list(dict.fromkeys(r["case"] for r in recs))
    labels = list(dict.fromkeys(_label(r["start"]) for r in recs))
    dkey = {(x["case"], x["solver"], x["start"]): x for x in diag}

    def dg(r: Record) -> Record:
        return dkey[(r["case"], r["solver"], r["start"])]

    returned = [r for r in recs if r["outcome"] == "returned"]
    feasible = [
        r for r in returned if _f(dg(r)["feasible_side"]["primal_viol"]) <= 1e-8
    ]
    best = {
        c: min(_f(dg(r)["feasible_side"]["F_ind"]) for r in feasible if r["case"] == c)
        for c in cases
    }

    print("## Provenance\n")
    for k in ("evidence_checkout", "library_source_sha256", "design_data_sha256"):
        print(f"- {k}: `{prov[k]}`")
    print(f"- src dirty: {bool(prov['dirty'])}")
    print(
        f"- Python {prov['python'].split()[0]}, NumPy {prov['numpy']}, "
        f"SciPy {prov['scipy']}, BLAS {prov['blas'].get('name')}"
    )
    print(f"- {prov['platform']} ({prov['machine']}), threads {prov['threads']}")
    print(f"- seeds: {prov['seeds']}")
    print("\n## Starts\n")
    for c, starts in d["starts"].items():
        print(f"- `{_short(c)}`: " + "; ".join(s["label"] for s in starts))

    print("\n## Verdicts per start\n")
    print(
        "Ported checker verdict (A/R/I), then raw `converged` (✓/✗); "
        "n/r = no feasible draw in 100.\n"
    )
    head = ["design", "solver", *labels, "accepted", "at best F (≤1e-9)"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for c in cases:
        for s in SOLVERS:
            row = [f"`{_short(c)}`", s]
            n_acc = n_best = n_run = 0
            for lab in labels:
                r = next(
                    x
                    for x in recs
                    if x["case"] == c and x["solver"] == s and _label(x["start"]) == lab
                )
                if r["outcome"] == "not run":
                    row.append("n/r")
                    continue
                n_run += 1
                if r["outcome"] != "returned":
                    row.append(r["outcome"][:20])
                    continue
                v = r["check"]["verdict"]
                n_acc += v == "accepted"
                fs = dg(r)["feasible_side"]
                n_best += (
                    _f(fs["primal_viol"]) <= 1e-8 and _f(fs["F_ind"]) - best[c] <= 1e-9
                )
                row.append(f"{SHORT[v]} {'✓' if r['converged'] else '✗'}")
            row += [f"{n_acc}/{n_run}", f"{n_best}/{n_run}"]
            print("| " + " | ".join(row) + " |")

    print("\n## Best feasible objective per design\n")
    for c in cases:
        fs = [
            _f(dg(r)["feasible_side"]["F_ind"])
            for r in feasible
            if r["case"] == c and _f(dg(r)["feasible_side"]["F_ind"]) - best[c] <= 1e-6
        ]
        print(
            f"- `{_short(c)}`: F = {best[c]:.12f}; {len(fs)} feasible points "
            f"within 1e-6, spread {max(fs) - min(fs):.1e}"
        )

    print("\n## Why nothing is accepted\n")
    at = [r for r in returned if dg(r)["support_active_1e-8"] == dg(r)["n_rows"]]
    print(
        f"- {len(at)}/{len(returned)} returned points have every support row "
        f"active (normalised slack ≤ 1e-8); the remaining "
        f"{len(returned) - len(at)}: "
        + ", ".join(
            f"{_short(r['case'])} {r['solver']} {_label(r['start'])} "
            f"(F − best {_f(dg(r)['feasible_side']['F_ind']) - best[r['case']]:.2f}, "
            f"`{r['message'][:50]}`)"
            for r in returned
            if r not in at
        )
    )
    mx = max(
        max(
            abs(_f(dg(r)["theta0_plus_offset"])),
            max((abs(_f(v)) for v in dg(r)["beta"]), default=0.0),
            max(abs(_f(v)) for v in dg(r)["gamma"]),
        )
        for r in at
    )
    print(f"- On those points max(|θ₀ + offset|, |β|, |γ|) = {mx:.1e}.")
    ranks = Counter(
        (
            len(dg(r)["beta"]) > 0,
            dg(r)["feasible_side"]["per_threshold"]["1e-07"]["rank"],
            dg(r)["feasible_side"]["per_threshold"]["1e-07"]["n_columns"],
        )
        for r in at
    )
    print(
        "- Active Jacobian at τ = 1e-7 (shift, rank, columns): "
        + ", ".join(f"{k}: {v}" for k, v in sorted(ranks.items()))
    )
    k_vs = sorted(
        {
            (
                dg(r)["lowest_bin_at_or_below_kink"],
                round(_f(r["check"].get("grad_err_max")), 4),
            )
            for r in at
        }
    )
    print(
        "- Lowest-bin rows at h ≤ 0 → ported-oracle gradient error: "
        + ", ".join(f"{k}→{e:g}" for k, e in k_vs)
    )
    fe = max(_f(dg(r)["feasible_side"]["grad_err_max"]) for r in at)
    print(f"- Feasible-side oracle: max gradient error {fe:.1e}.")
    rp = [r for r in at if residuals_pass(dg(r))]
    print(
        f"- Feasible-side oracle: {len(rp)}/{len(at)} points pass every "
        f"residual gate (stationarity ≤ 1e-6, dual ≤ 1e-8, complementarity "
        f"≤ 1e-6) at all three activity thresholds; verdicts: "
        + str(dict(Counter(dg(r)["feasible_side"]["verdict"] for r in at)))
    )
    worst = max(
        _f(v["stationarity"])
        for r in at
        for v in dg(r)["feasible_side"]["per_threshold"].values()
    )
    print(f"- Worst stationarity over thresholds: {worst:.1e}.")

    print("\n## Status against the checker\n")
    tab: dict[str, Counter[str]] = defaultdict(Counter)
    for r in returned:
        tab[r["solver"]][
            f"{'✓' if r['converged'] else '✗'}{SHORT[r['check']['verdict']]}"
        ] += 1
    keys = ["✓A", "✓I", "✓R", "✗A", "✗I", "✗R"]
    print("| solver | " + " | ".join(keys) + " |")
    print("|---|" + "---|" * len(keys))
    for s in SOLVERS:
        print(f"| {s} | " + " | ".join(str(tab[s][k]) for k in keys) + " |")
    lib = Counter((r["library_verdict"], r["library_reason"]) for r in returned)
    print(
        "\nLibrary gate: " + "; ".join(f"{v}× {k[0]} ({k[1]})" for k, v in lib.items())
    )
    raw = Counter((r["solver"], bool(r["raw_success"])) for r in returned)
    print(
        "Raw backend success: "
        + ", ".join(f"{s} {ok}: {v}" for (s, ok), v in sorted(raw.items()))
    )
    warn = Counter(
        w
        for r in returned
        if _label(r["start"]) == "package default"
        for w in r["warnings"]
    )
    print(
        "Warnings on the package-default fits: "
        + "; ".join(f"{v}× {k}" for k, v in warn.items())
    )

    if AUDIT.exists():
        print("\n## Before and after\n")
        old = [
            r
            for r in json.loads(AUDIT.read_text())["records"]
            if r["case"] in cases and r.get("outcome") != "not run"
        ]
        ob = {
            c: min(
                _f(r["final"]["F_ind"])
                for r in old
                if r["case"] == c and r["final"].get("verdict") == "accepted"
            )
            if any(
                r["case"] == c and r["final"].get("verdict") == "accepted" for r in old
            )
            else None
            for c in cases
        }
        print(
            "| design | solver | before: accepted | before: feasible at best F "
            "| now: accepted | now: feasible at best F |"
        )
        print("|---|---|---|---|---|---|")
        for c in cases:
            for s in SOLVERS:
                o = [r for r in old if r["case"] == c and r["solver"] == s]
                oa = sum(r["final"].get("verdict") == "accepted" for r in o)
                obest = sum(
                    _f(r["final"].get("primal_viol")) <= 1e-8
                    and abs(_f(r["final"].get("F_ind")) - best[c]) <= 1e-9
                    for r in o
                )
                n = [r for r in returned if r["case"] == c and r["solver"] == s]
                n_runs = len(
                    [
                        r
                        for r in recs
                        if r["case"] == c
                        and r["solver"] == s
                        and r["outcome"] != "not run"
                    ]
                )
                na = sum(r["check"]["verdict"] == "accepted" for r in n)
                nb = sum(
                    _f(dg(r)["feasible_side"]["primal_viol"]) <= 1e-8
                    and _f(dg(r)["feasible_side"]["F_ind"]) - best[c] <= 1e-9
                    for r in n
                )
                print(
                    f"| `{_short(c)}` | {s} | {oa}/{len(o)} | {obest}/{len(o)} | "
                    f"{na}/{n_runs} | {nb}/{n_runs} |"
                )
        print(
            "\nBefore = audit #174 at `3e67ae9` (7 runs per cell: R0, R3, common, "
            "4 perturbed; R0 equals common). Now = 6 runs per cell (common, 4 "
            "perturbed, package default R3). Best accepted F before: "
            + ", ".join(
                f"{_short(c)} {v:.12f}" if v is not None else f"{_short(c)} none"
                for c, v in ob.items()
            )
        )

    print("\n## Acceptance (#212)\n")
    every = all(
        any(r["check"]["verdict"] == "accepted" for r in returned if r["case"] == c)
        for c in cases
    )
    aug = {
        c: next(
            r
            for r in returned
            if r["case"] == c
            and r["solver"] == "auglag"
            and _label(r["start"]) == "package default"
        )["check"]["verdict"]
        for c in cases
    }
    aug_ok = all(v == "accepted" for v in aug.values())
    print(f"- Every design has an accepted solution: {every}")
    print(f"- auglag (package default) accepted on each design: {aug_ok}")
    print(
        f"- Close with the table: {every and aug_ok}"
        " → otherwise a diagnosis issue is required."
    )


if __name__ == "__main__":
    main()
