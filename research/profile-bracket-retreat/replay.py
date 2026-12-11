"""#286: the implementation against the recorded prototype, side by side.

    python replay.py RAWDIR > results/replay.txt

RAWDIR holds GROUP.final.SOLVER.jsonl from measure.py on the implementation.
A side that becomes nan is judged by its refits, since measure.py cuts messages
at 250 characters, which SciPy's overflow warnings can fill.
"""
import collections as C, gzip, json, math, sys

total = C.Counter(); other = []


def exhausted(x, crit=3.841458820694124):
    """Failed refits, a solved one at theta-hat, 24 bracket points, no f > 0."""
    bad = [v for v, y, _ in x["log"] if isinstance(y, str)]
    return math.isnan(x["end"]) and "raised" not in x and bool(bad) and len(x["log"]) == 25 and not any(2 * (x["ll"] - y) > crit for _, y, _ in x["log"] if not isinstance(y, str))


for g in ("ev", "other"):
    for s in ("auglag", "slsqp", "trust-constr"):
        new = {}
        for line in open(f"{sys.argv[1]}/{g}.final.{s}.jsonl"):
            r = json.loads(line)
            case = tuple(r[k] for k in ("kind", "base", "n", "order", "s"))
            for x in r["sides"]: x["ll"] = r["ll"]; new[case, x.get("j"), x.get("side")] = x
        n = C.Counter()
        for line in gzip.open(f"results/{g}.{s}.jsonl.gz", "rt"):
            r = json.loads(line); x = new.pop((tuple(r["case"]), r["j"], r["side"]))
            end = x["end"]; msg = x["msg"]; n["sides"] += 1
            if r["today"] == "finite":
                kind = "finite before"; ok = end == r["end_today"]
            elif r["bracket_failure"] and r["retreat"] == "finite":
                kind = "recovered"; ok = end == r["end_retreat"]
            elif r["bracket_failure"] and r["retreat"] == "inf":
                kind = "flat, now nan"; ok = exhausted(x)
            elif r["today"] == "inf" and x["log"] and x["bound"] is not None and any(v == x["bound"] and isinstance(y, str) for v, y, _ in x["log"]):
                kind = "inf after a failed range end, now nan"; ok = exhausted(x)
            elif r["today"] == "inf":
                kind = "inf, no failed refit"; ok = end == r["end_today"] and not any(isinstance(l[1], str) for l in x["log"])
            else:
                kind = "nan before, not recovered"; ok = math.isnan(end)
            n[kind, "as expected" if ok else "DIFFERS"] += 1
            if not ok: other.append((g, s, r["case"], r["j"], r["side"], kind, r["today"], r["retreat"], r["end_today"], r["end_retreat"], end, x.get("raised"), msg[:200]))
        n["not recorded"] = len(new); total.update(n)
        print(g, s, dict((" ".join(k) if isinstance(k, tuple) else k, v) for k, v in sorted(n.items(), key=str)))
print("all:")
for k, v in sorted(total.items(), key=str): print("  ", " ".join(k) if isinstance(k, tuple) else k, v)
for o in other: print("DIFFERS", o)
