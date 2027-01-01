import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
import numpy as np, mltpy as m, inspect
rng=np.random.default_rng(0); n=200; g=rng.integers(0,2,n); y=rng.normal(size=n)*(1+g)+g
s=(float(y.min())-.1,float(y.max())+.1)
b=m.InteractionBasis(m.BernsteinBasis(order=3,support=s),m.OneHotBasis(K=2))
if b is not None:
    f=m.ConditionalTransformationModel(b); f.fit(y,X=g)
    print('converged',f.result_.converged,'se',f.standard_errors()[:3])
    for t in ('wald','profile'):
        try: print(t,np.asarray(f.confint(type=t))[:2])
        except Exception as e: print(t,type(e).__name__,e)
    for k in ('estfun','sandwich_se'):
        try: print(k,np.asarray(getattr(f,k)()).shape)
        except Exception as e: print(k,type(e).__name__,e)
for k,a in (('wald_test',(np.eye(8)[:1],)),('residuals',()),('confband',(np.linspace(*s,5),))):
    try: print(k,type(getattr(f,k)(*a)).__name__)
    except Exception as e: print(k,type(e).__name__,str(e)[:140])
