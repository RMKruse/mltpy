"""Profile CI and vcov on kink fits, gate off vs on. Throwaway."""
import sys, importlib.util, json, warnings, time
import numpy as np
import prototype as proto
from prototype import STATE
from pathlib import Path
from mltpy.model import ConditionalTransformationModel as CTM
from mltpy.optimizer import OptimizerConfig
root=Path(__file__).resolve().parents[2]
sp=importlib.util.spec_from_file_location("hold",root/"research/kink-polish/holdout.py"); h=importlib.util.module_from_spec(sp); sp.loader.exec_module(h)
K=h.K
for n,v in h.SEEDS["dev"].items(): setattr(K,n,v)
picked={}
for s in K.grid():
    key=(K.stratum(s),s.censoring,s.n)
    picked.setdefault(key,[])
    if len(picked[key])<2: picked[key].append(s)
specs=[s for v in picked.values() for s in v]
i,m=map(int,sys.argv[1].split('/'))
def msgs(w): return sorted({str(x.category.__name__)+': '+str(x.message)[:90] for x in w})
for j,spec in enumerate(specs):
    if j%m!=i: continue
    case=K.make_design(spec)
    for solver in ("auglag","trust-constr"):
        for on in (False,True):
            STATE["on"]=on; STATE["prob"]=None
            mod=CTM(case["basis"],censoring=case["censoring"],base_distribution="laplace",scaling=case.get("scaling"),optimizer_config=OptimizerConfig(solver=solver,random_state=0))
            rec=dict(case=spec.name,stratum=K.stratum(spec),solver=solver,on=on)
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always"); mod.fit(case["y"],X=case.get("X"),weights=case.get("weights"),offset=case.get("offset"))
                rec.update(conv=mod.result_.converged,fitw=msgs(w),theta=mod.theta_.tolist(),n=spec.n)
                H=mod.hessian_; ev=np.linalg.eigvalsh(H); rec["H_ev"]=[ev[0],ev[-1]]
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    try: rec["se"]=np.sqrt(np.diag(mod.vcov())).tolist()
                    except Exception as e: rec["se"]=str(e)[:160]
                rec["vw"]=msgs(w)
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    try: rec["sand"]=mod.sandwich_se().tolist()
                    except Exception as e: rec["sand"]=str(e)[:160]
                S=mod.estfun(); 
                try: rec["opg"]=np.sqrt(np.diag(np.linalg.inv(S.T@S))).tolist()
                except Exception as e: rec["opg"]=str(e)
                if K.stratum(spec)!="interaction" and spec.n==100:
                    t=time.time()
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        try: rec["prof"]=mod.confint(type="profile").tolist()
                        except Exception as e: rec["prof"]=repr(e)[:300]
                    rec["pw"]=msgs(w); rec["pt"]=time.time()-t
            except Exception as e: rec["err"]=repr(e)[:300]
            print(json.dumps(rec),flush=True)
