"""Times of the sequential run (seed 0, median of 3 per fit).

    python 09-timing.py <evaluate.json> <out.csv>
"""

import collections
import csv
import json
import sys

import numpy as np

recs = json.load(open(sys.argv[1]))["records"]
by = collections.defaultdict(dict)
for r in recs:
    by[r["file"][:-8]][r["who"]] = r
whos = sorted({r["who"] for r in recs})
with open(sys.argv[2], "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["design", "n", "p", *whos])
    for d, rs in by.items():
        a = rs["mltpy_auglag"]
        w.writerow([d, a["n"], a["p"], *(round(rs[k]["seconds"], 4) for k in whos)])
main = [d for d in by if not d.startswith("x_")]
print(f"{'fit':34s} median s  sum s   ratio to mltpy default (median, min, max) | reports / verified / dnll>1e-3 of {len(main)}")
for k in whos:
    t = np.array([by[d][k]["seconds"] for d in main])
    q = t / np.array([by[d]["mltpy_auglag"]["seconds"] for d in main])
    best = {d: min(r["nll"] for r in by[d].values() if r.get("verdict") == "verified") for d in main}
    gap = sum(by[d][k]["reported"] and by[d][k]["nll"] - best[d] > 1e-3 for d in main)
    print(f"{k:34s} {np.median(t):.3f}   {t.sum():7.2f}   {np.median(q):.2f} {q.min():.2f} {q.max():.2f} | {sum(by[d][k]['reported'] for d in main)} / {sum(by[d][k]['verdict'] == 'verified' for d in main)} / {gap}")
for d in by:
    if d.startswith("x_"):
        print(d, {k: round(by[d][k]["seconds"], 3) for k in whos})
