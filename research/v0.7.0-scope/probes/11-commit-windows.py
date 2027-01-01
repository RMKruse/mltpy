import subprocess,datetime as d,sys
o=subprocess.run(["git","-C",sys.argv[1],"log","origin/main","--no-merges","--numstat","--format=@%at"],capture_output=True,text=True).stdout
ev=[];t=None
ex=len(sys.argv)>2
for l in o.splitlines():
    if l.startswith("@"): t=int(l[1:])
    elif l.strip():
        a,b,f=l.split("\t",2)
        if a!="-" and not(ex and not f.startswith(("src/","tests/"))): ev.append((t,int(a)))
ev.sort(); tot=sum(x for _,x in ev); print("insertions",tot)
E=ev[:];used=[]
for k in range(3):
    best=(0,0)
    ts=sorted({t for t,_ in E})
    for s in ts:
        v=sum(x for t,x in E if s<=t<s+172800)
        if v>best[0]: best=(v,s)
    v,s=best; print(d.datetime.fromtimestamp(s).date(),v,round(100*v/tot,1)); E=[(t,x) for t,x in E if not s<=t<s+172800]
c=d.datetime(2026,10,31).timestamp(); print("share from 2026-10-31:",round(100*sum(x for t,x in ev if t>=c)/tot,1))
