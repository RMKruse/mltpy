"""Tabulate ``results/*.json`` into ``tables.md``."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent


def _load(workload: str, mode: str, label: str) -> dict:
    return json.loads(
        (HERE / "results" / f"{workload}.{mode}.{label}.json").read_text()
    )


def main() -> None:
    workloads = sorted(
        {p.name.split(".")[0] for p in (HERE / "results").glob("*.time.*.json")}
    )
    lines = ["# #220 benchmark tables", ""]
    meta = _load(workloads[0], "time", "after")
    lines += [
        f"Python {meta['python']}, NumPy {meta['numpy']}, SciPy {meta['scipy']}, "
        f"{meta['platform']}. Threads: "
        + ", ".join(f"{k}={v}" for k, v in meta["threads"].items())
        + ".",
        "",
        "## A. Fit time (median of 7 after one warm-up)",
        "",
        "| workload | before (ms) | after (ms) | change |",
        "|---|---:|---:|---:|",
    ]
    for w in workloads:
        b = _load(w, "time", "before")["median_s"] * 1e3
        a = _load(w, "time", "after")["median_s"] * 1e3
        lines.append(f"| {w} | {b:.0f} | {a:.0f} | {100 * (a - b) / b:+.1f}% |")
    lines += [
        "",
        "## B. Profiled fit: calls and cumulative time (ms)",
        "",
        "| workload | function | before calls | before ms | after calls | after ms |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for w in workloads:
        b = _load(w, "profile", "before")
        a = _load(w, "profile", "after")
        for name in b["functions"]:
            fb, fa = b["functions"][name], a["functions"][name]
            if fb["calls"] == 0 and fa["calls"] == 0:
                continue
            label = (
                "`_CensoredDesign.build` + `_TruncRows.build`"
                if name == "build"
                else f"`{name}`"
            )
            lines.append(
                f"| {w} | {label} | {fb['calls']} | {1e3 * fb['cumtime_s']:.1f} "
                f"| {fa['calls']} | {1e3 * fa['cumtime_s']:.1f} |"
            )
        lines.append(
            f"| {w} | total (profiled) | | {1e3 * b['total_tt_s']:.0f} | "
            f"| {1e3 * a['total_tt_s']:.0f} |"
        )
    lines += [
        "",
        "## C. Peak traced memory of one fit (tracemalloc, MiB)",
        "",
        "| workload | before | after | change |",
        "|---|---:|---:|---:|",
    ]
    for w in workloads:
        b = _load(w, "memory", "before")["peak_traced_bytes"] / 2**20
        a = _load(w, "memory", "after")["peak_traced_bytes"] / 2**20
        lines.append(f"| {w} | {b:.2f} | {a:.2f} | {a - b:+.2f} |")
    (HERE / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
