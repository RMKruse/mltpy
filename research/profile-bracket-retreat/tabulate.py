"""Totals of results/*.jsonl.gz. Output in results/table.txt."""
import gzip, json, collections as C
import numpy as np

SOLVERS = ("auglag", "slsqp", "trust-constr")
short = C.Counter(); ends = {}; total = C.Counter()
for g in ("ev", "other"):
    for s in SOLVERS:
        rows = [json.loads(l) for l in gzip.open(f"results/{g}.{s}.jsonl.gz", "rt")]
        bad = [r for r in rows if "fiterr" in r]; rows = [r for r in rows if "fiterr" not in r]
        fin = [r for r in rows if r["today"] == "finite"]; hit = [r for r in rows if r["bracket_failure"]]
        out = C.Counter(r["retreat"] for r in hit)
        nfail = C.Counter(sum(isinstance(y, str) for _, y in r["log"]) for r in hit if r["retreat"] == "finite")
        steps = max(next(i for i, (_, y) in enumerate(r["log"]) if not isinstance(y, str) and y > 0) for r in hit if r["retreat"] == "finite") + 0
        kinds = C.Counter(y for r in hit for _, y in r["log"] if isinstance(y, str))
        print(f"{g} {s}: sides {len(rows)}, fit errors {len(bad)}, finite today {len(fin)}, changed {sum(r['end_today'] != r['end_retreat'] for r in fin)}")
        print(f"  bracket failures {len(hit)} -> {dict(out)}; failed points per recovered side {sorted(nfail.items())}; most refits before f > 0: {steps}")
        print(f"  failure kinds {dict(kinds)}; seconds {sum(r['sec_today'] for r in rows):.0f} -> {sum(r['sec_retreat'] for r in rows):.0f}; flat sides {sum(r['sec_today'] for r in hit if r['retreat'] == 'inf'):.0f} -> {sum(r['sec_retreat'] for r in hit if r['retreat'] == 'inf'):.0f}")
        total.update(hit=len(hit), fin=len(fin), **{"to " + k: v for k, v in out.items()})
        for r in rows:
            if r["retreat"] != "finite": continue
            key = (g, tuple(r["case"]), r["j"], r["side"]); ends.setdefault(key, []).append((r["end_retreat"], abs(r["end_retreat"] - r["theta"]), r["bracket_failure"]))
            if "f_ref" in r: short[s, "recovered" if r["bracket_failure"] else "today", "short" if r["f_ref"] < -0.1 else "agrees" if r["f_ref"] <= 0.1 else "other"] += 1
print("all:", dict(total))
for name, want in (("untruncated", False), ("truncated", True)):
    v = [e for k, e in ends.items() if (k[1][0] == "trunc") == want and any(x[2] for x in e)]
    sp = [(max(x[0] for x in e) - min(x[0] for x in e)) / min(x[1] for x in e) for e in v if len(e) > 1]
    print(f"{name}: distinct recovered sides {len(v)} ({sum(x[2] for e in v for x in e)} over solvers), on one solver only {sum(len(e) == 1 for e in v)}; spread between solvers over distance to theta-hat: median {np.median(sp):.2g}, largest {sorted(sp)[-2:]}")
print("truncated endpoints against the search:"); [print("  ", k, v) for k, v in sorted(short.items())]
