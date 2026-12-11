"""Totals per solver over results/*.jsonl.gz: python tabulate.py

"lazy" redoes a side with continuation only where today's ends at a jump, so it
follows from the two measured variants without further fits.
"""
import glob, gzip, json, pathlib
RES = pathlib.Path(__file__).parent / "results"
D=[json.loads(l) for f in sorted(glob.glob(str(RES / "*.jsonl.gz"))) for l in gzip.open(f, "rt")]
fin=lambda q:q["kind"]=="finite"
for lab,gs in (("Laplace trunc",("L100","L40")),("other trunc",("other",)),("scaled",("scaled",))):
  for s in ("auglag","slsqp","trust-constr"):
    v=[d for d in D if d["group"] in gs and d["solver"]==s]
    J=[d for d in v if d["now"]["kind"]=="jump"]
    jf=[d for d in J if fin(d["cont"])]; ok=[d for d in jf if abs(d["cont"]["f_ref"])<=.1]
    S=[d for d in v if fin(d["now"]) and d["now"]["f_ref"]<-.1]
    sf=[d for d in S if fin(d["cont"]) and abs(d["cont"]["f_ref"])<=.1]
    L=[d for d in v if fin(d["now"]) and not fin(d["cont"])]
    n=sum(d["now"]["n"] for d in v); c=sum(d["cont"]["n"] for d in v); lz=n+sum(d["cont"]["n"] for d in J)
    tn=sum(d["now"]["t"] for d in v); tc=sum(d["cont"]["t"] for d in v); tl=tn+sum(d["cont"]["t"] for d in J)
    print(f"{lab:14s}{s:13s} sides {len(v)} finite {sum(fin(d['now']) for d in v)}->{sum(fin(d['cont']) for d in v)} | jumps {len(J)} -> finite {len(jf)}, agree {len(ok)} | silent short {len(S)} -> fixed {len(sf)} | finite lost {len(L)} | refits x{c/n:.2f} lazy x{lz/n:.2f} | time {tn:.0f} {tc:.0f} {tl:.0f}")
    for d in sf:
        hw=abs(d["now"]["end"]-d["th"]); print("     fixed",d["case"][:40],d["j"],d["side"],round(d["now"]["end"],4),"->",round(d["cont"]["end"],4),f"{abs(d['cont']['end']-d['now']['end'])/hw:.3f} hw, f_ref {d['now']['f_ref']:.2f}")
    for d in jf:
        if d not in ok: print("     jump->short",d["case"],d["j"],d["side"],d["cont"]["end"],d["cont"]["f_ref"])
