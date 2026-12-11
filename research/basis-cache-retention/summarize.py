"""Turn results/*.json into tables.md (ticket #288)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
R = HERE / "results"


def load(name: str) -> dict[str, Any]:
    return json.loads((R / f"{name}.json").read_text())


def env_line(d: dict[str, Any]) -> str:
    e = d["env"]
    return (
        f"`{e['git_rev']}` (src dirty: {e['src_dirty']}), Python {e['python']}, "
        f"NumPy {e['numpy']}, SciPy {e['scipy']}, {e['platform']}, "
        f"{e['cpu_count']} CPUs, {e['mem_total_gib']:.0f} GiB; load avg "
        f"{e['load_avg'][0]:.2f} → {e['load_avg_end'][0]:.2f}; caps raw "
        f"{e['raw_maxsize']} / assembled {e['asm_maxsize']}; wall "
        f"{d['wall_seconds']:.1f} s"
    )


def kib(b: float) -> str:
    return f"{b / 1024:.1f}"


def inserts_tables(d: dict[str, Any]) -> list[str]:
    res = d["result"]
    out = [
        f"## A. Which public calls insert (m = {res['m']}, order 6)",
        "",
        f"Environment: {env_line(d)}.",
        "",
        "Caches cleared before each call. `raw+` / `asm+`: entries inserted by "
        "one call. Payload in KiB: keys + arrays, arrays deduplicated "
        "(shared = raw-cache `B` that is the same object as an assembled `B`). "
        "Repeat: hits / misses of an identical second call.",
        "",
    ]
    for name, rec in res["models"].items():
        fp = rec["fit"]["payload"]
        out += [
            f"### {name}: {rec['path']}",
            "",
            f"After `fit` (n = 1000): {fp['raw_entries']} raw + "
            f"{fp['asm_entries']} assembled entries, {kib(fp['total_bytes'])} KiB; "
            f"assembled hits during the fit: {rec['fit']['counts']['asm_hits']}.",
            "",
            "| call | raw+ | asm+ | entry shapes | keys KiB | arrays KiB | "
            "shared KiB | payload KiB | repeat asm h/m | repeat raw h/m |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c, v in rec["calls"].items():
            if "error" in v:
                out.append(f"| {c} | — | — | raises `{v['error']}` | | | | | | |")
                continue
            p, cn, rc = v["payload"], v["counts"], v["repeat_counts"]
            shapes = sorted({
                f"{e['cache']} d{e['degree']} {e['shape'][0]}×{e['shape'][1]}"
                for e in v["entries"]})
            keys = p["raw_key_bytes"] + p["asm_key_bytes"]
            arrs = p["raw_array_bytes"] + p["asm_array_bytes_unshared"]
            out.append(
                f"| {c} | {cn['raw_inserts']} | {cn['asm_inserts']} | "
                f"{'; '.join(shapes) or '—'} | {kib(keys)} | {kib(arrs)} | "
                f"{kib(p['shared_bytes'])} | {kib(p['total_bytes'])} | "
                f"{rc['asm_hits']}/{rc['asm_misses']} | "
                f"{rc['raw_hits']}/{rc['raw_misses']} |")
        out.append("")
    return out


def retention_tables(d: dict[str, Any]) -> list[str]:
    cells = d["result"]["cells"]
    out = [
        "## B. Retention under changing batches (k = 1…64 calls)",
        "",
        f"Environment: {env_line(d)}.",
        "",
        "Each cell starts from the post-fit cache state (the fit's own entries, "
        "n = 1000, in LRU order) and makes k calls, each with fresh `y` (and "
        "`X`). Payload in MiB, keys + deduplicated arrays. `plateau k`: first k "
        "after which the payload no longer changes. `fit evicted at k`: the "
        "call after which none of the fit's entries remain. RSS is process "
        "RSS (MiB) before → after the 64 calls; not the payload, and confounded "
        "by earlier cells in the same process.",
        "",
        "| model | order | op | m | k=1 | k=8 | k=16 | k=32 | k=64 | plateau k | "
        "entries raw/asm | shared | keys | fit evicted at k | RSS |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        t = c["trajectory"]
        tot = [x["total_mib"] for x in t]
        plateau = next(
            i + 1 for i in range(len(tot))
            if all(abs(y - tot[-1]) < 1e-9 for y in tot[i:]))
        gone = next((x["k"] for x in t if x["fit_entries_alive"] == 0), None)
        last = t[-1]
        out.append(
            f"| {c['model']} | {c['order']} | {c['op']} | {c['m']:,} | "
            f"{tot[0]:.3f} | {tot[7]:.2f} | {tot[15]:.2f} | {tot[31]:.2f} | "
            f"{tot[63]:.2f} | {plateau} | {last['raw_entries']}/{last['asm_entries']}"
            f" | {last['shared_mib']:.1f} | {last['key_mib']:.1f} | {gone} | "
            f"{c['rss_before_mib']:.0f} → {c['rss_after_mib']:.0f} |")
    out += ["", "Entries held at k = 64, m = 100,000:", "",
            "| model | order | op | cache | degree | shape | count | key B | array B |",
            "|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        if c["m"] != 100_000:
            continue
        for e in c["entries_at_end"]:
            out.append(
                f"| {c['model']} | {c['order']} | {c['op']} | {e['cache']} | "
                f"{e['degree']} | {e['shape'][0]}×{e['shape'][1]} | {e['count']} | "
                f"{e['key_bytes']:,} | {e['array_bytes']:,} |")
    out.append("")
    return out


def hits_tables(d: dict[str, Any]) -> list[str]:
    res = d["result"]
    out = [
        "## C. Value of hits: repeated grid, hit vs forced miss",
        "",
        f"Environment: {env_line(d)}.",
        "",
        f"Warm median of {res['reps']} reps (min–max in brackets), same seeds. "
        "*Hit*: the caches are warmed by one call on the same `y`, then each "
        "rep calls again. *Forced miss*: both caches cleared before every rep "
        "(outside the timer), so each rep computes and inserts. "
        "`same_y_same_x`: identical inputs; `same_y_vary_x`: fixed `y` grid, "
        "fresh `X` each rep. Saved = miss − hit. Bitwise: a miss and a hit on "
        "the same inputs return identical arrays.",
        "",
        "| model | op | m | regime | hit ms | miss ms | saved ms | miss/hit | "
        "asm h/m over reps | bitwise |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in res["cells"]:
        h, m = c["hit"], c["miss"]
        hc = c["hit_counts"]
        out.append(
            f"| {c['model']} | {c['op']} | {c['m']:,} | {c['regime']} | "
            f"{h['median_ms']:.2f} [{h['min_ms']:.2f}–{h['max_ms']:.2f}] | "
            f"{m['median_ms']:.2f} [{m['min_ms']:.2f}–{m['max_ms']:.2f}] | "
            f"{m['median_ms'] - h['median_ms']:.2f} | "
            f"{m['median_ms'] / h['median_ms']:.1f}× | "
            f"{hc['asm_hits']}/{hc['asm_misses']} | "
            f"{'yes' if c['hit_equals_miss_bitwise'] else 'NO'} |")
    out.append("")
    return out


def main() -> None:
    lines = ["# Tables: Bernstein cache retention and reuse (#288)", "",
             "Generated by `summarize.py` from `results/*.json`. Findings are "
             "in `README.md`.", ""]
    lines += inserts_tables(load("inserts"))
    lines += retention_tables(load("retention"))
    lines += hits_tables(load("hits"))
    (HERE / "tables.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
