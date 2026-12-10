"""Second-order check + oracle step check at prototype-verified returned points (truncated)."""
import sys, importlib.util, json, warnings
import numpy as np
import prototype as proto
from prototype import opt, cv, STATE, kink_gate
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sp=importlib.util.spec_from_file_location("hold",root/"research/kink-polish/holdout.py"); h=importlib.util.module_from_spec(sp); sp.loader.exec_module(h)
K=h.K; O=h.O
for n,v in h.SEEDS["dev"].items(): setattr(K,n,v)
i,m=map(int,sys.argv[1].split('/'))
for j,spec in enumerate([s for s in K.grid() if K.stratum(s)!="interaction"]):
    if j%m!=i: continue
    case=K.make_design(spec)
    for solver in K.SOLVERS:
        K.POINTS.clear(); K.CALLS.clear(); STATE["prob"]=None
        rec=K.fit(case,solver,False)
        seen=set()
        for nll,cls,key in K.CALLS:
            pt=K.POINTS.get(key)
            if pt is None or cls!=0 or pt[0].get("reason")!="KINK certificate": continue
            F=round(nll/pt[5],7)
            if F in seen: continue
            seen.add(F)
            th=pt[1]; cm=pt[3]; p=STATE["prob"]
            hh,Jh=p.kink(th); k=p.kink.weights[:,None]*Jh
            on=np.abs(hh)<=1e-6
            _,g,J,_,eq,C=cv._canonical_rows(th,cm,pt[4]); act=g<=1e-6
            G=p.fun(th)[1]+np.sign(hh[~on])@k[~on]
            M=np.hstack([C.T,J[act].T,-k[on].T]); na=int(act.sum()); ne=C.shape[0]; nk=int(on.sum())
            s=cv.lsq_linear(M,G,bounds=(np.r_[np.full(ne,-np.inf),np.zeros(na),-np.ones(nk)],np.r_[np.full(ne+na,np.inf),np.ones(nk)]),method="bvls",tol=1e-14).x
            H=p.hess(th)+p.kink.hessian(th,-(0*hh+np.where(on,0,0)))
            lam=np.where(on,0,np.sign(hh)*1.0); lam[on]=s[ne+na:]
            H=p.hess(th)+p.kink.hessian(th,lam*p.kink.weights)
            # critical subspace: rows with strictly interior multipliers
            strict=np.vstack([C,J[act][s[ne:ne+na]>1e-9],Jh[on][np.abs(s[ne+na:])<1-1e-6]])
            sv=np.linalg.svd(strict)[2] if strict.size else np.eye(th.size)
            r=np.linalg.matrix_rank(strict) if strict.size else 0
            Z=sv[r:].T
            ev=np.linalg.eigvalsh(Z.T@H@Z) if Z.shape[1] else np.array([np.inf])
            d=K.oracle_design(case)
            rows=K.S._weights(d)>0
            rows=rows&np.isfinite(d.exact)
            errs=[]
            lib=p.fun(th)[1]
            f=lambda t:O.mean_nll_smooth(d,t,rows)
            for step in (1e-3,1e-4,1e-5):
                gr=np.array([(8*(f(th+step*e)-f(th-step*e))-(f(th+2*step*e)-f(th-2*step*e)))/(12*step) for e in np.eye(th.size)])
                errs.append(float(np.max(np.abs(np.real(gr)-lib))))
            print(json.dumps(dict(case=spec.name,stratum=K.stratum(spec),solver=solver,F=F,returned=bool(np.array_equal(0,1)) or abs(rec["F"]-nll/pt[5])<1e-12,nk=nk,free=int(Z.shape[1]),mineig=float(ev[0]),errs=errs)),flush=True)
