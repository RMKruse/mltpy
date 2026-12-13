"""Markdown tables of the #300 measurements in ``results/``.

Fit times: per workload, the median of each round's median (7 fits), before
and after, and the change. Microbenchmark: per configuration, the median time
per NLL and NLL+gradient call, before and after, the change, and the
"before" tree's per-call validation and identity-check overhead.
"""

from __future__ import annotations

import json
import pathlib
import statistics

HERE = pathlib.Path(__file__).parent / "results"
WORKLOADS = ("boxcox_interval_5000", "coxph_right_5000", "coxph_truncated_2000")


def _load(name: str) -> dict:  # type: ignore[type-arg]
    with open(HERE / name) as fh:
        return json.load(fh)  # type: ignore[no-any-return]


def fits() -> list[str]:
    out = [
        "| workload | rounds | before median (s) | after median (s) | change |",
        "|---|---|---|---|---|",
    ]
    for w in WORKLOADS:
        medians = {}
        for label in ("before", "after"):
            files = sorted(HERE.glob(f"{w}.time.{label}.r*.json"))
            medians[label] = [_load(f.name)["median_s"] for f in files]
        b = statistics.median(medians["before"])
        a = statistics.median(medians["after"])
        out.append(
            f"| `{w}` | {len(medians['after'])} | {b:.4f} | {a:.4f} "
            f"| {100 * (a / b - 1):+.1f}% |"
        )
    return out


def micro() -> list[str]:
    before = _load("micro.before.json")["rows"]
    after = _load("micro.after.json")["rows"]
    out = [
        "| censoring | n | zero weights | NLL before (µs) | NLL after (µs) | change "
        "| NLL+grad before (µs) | NLL+grad after (µs) | change "
        "| overhead before (µs) | validations after |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for b, a in zip(before, after, strict=True):
        key = (b["censoring"], b["n"], b["zero_weights"])
        if key != (a["censoring"], a["n"], a["zero_weights"]):
            raise SystemExit(f"misaligned rows: {key}")
        out.append(
            f"| {key[0]} | {key[1]} | {'10%' if key[2] else 'none'} "
            f"| {1e6 * b['nll_s']:.1f} | {1e6 * a['nll_s']:.1f} "
            f"| {100 * (a['nll_s'] / b['nll_s'] - 1):+.0f}% "
            f"| {1e6 * b['nll_grad_s']:.1f} | {1e6 * a['nll_grad_s']:.1f} "
            f"| {100 * (a['nll_grad_s'] / b['nll_grad_s'] - 1):+.0f}% "
            f"| {1e6 * b['overhead_s']:.1f} | {a['validations_during_evaluation']} |"
        )
    return out


if __name__ == "__main__":
    print("## Fit time\n")
    print("\n".join(fits()))
    print("\n## Per evaluation\n")
    print("\n".join(micro()))
