"""Compare prototype runs (gate on) with the unpatched library (gate off)."""
import glob,gzip,json
from collections import Counter,defaultdict
from statistics import median
def L(p):
    o={}
    for f in sorted(glob.glob(p)):
        for l in gzip.open(f,'rt'):
            r=json.loads(l)
            if 'case' in r: o[r['case'],r['solver']]=r
    return o
on,off=L('results/on.jsonl.gz'),L('results/off.jsonl.gz')
best={}
for t in (on,off):
    for (c,s),r in t.items():
        if r.get('F') is not None: best[c]=min(best.get(c,9e9),r['F'])
for s in ('auglag','slsqp','trust-constr'):
    ks=[k for k in on if k[1]==s]
    print('\n==',s,len(ks))
    print(' verdict off->on',Counter((off[k]['verdict'],on[k]['verdict']) for k in ks))
    print(' better',sum(on[k]['F']<off[k]['F']-1e-9 for k in ks),'worse>1e-9',sum(on[k]['F']>off[k]['F']+1e-9 for k in ks))
    for k in ks:
        d=on[k]['F']-off[k]['F']
        if d>1e-9: print('   worse',k[0],f'{d:.2e}',off[k]['verdict'],off[k]['n_restarts'],'->',on[k]['verdict'],on[k]['n_restarts'],f"gap best {on[k]['F']-best[k[0]]:.1e} (was {off[k]['F']-best[k[0]]:.1e})")
    print(' gap>1e-4 off/on',sum(off[k]['F']-best[k[0]]>1e-4 for k in ks),sum(on[k]['F']-best[k[0]]>1e-4 for k in ks))
    print(' retries off/on',sum(off[k]['n_restarts'] for k in ks),sum(on[k]['n_restarts'] for k in ks),' time ratio med',round(median(on[k]['time_s']/off[k]['time_s'] for k in ks),2), 'total',round(sum(on[k]['time_s'] for k in ks)/sum(off[k]['time_s'] for k in ks),2))
    print(' flaw off/on', *(sum(t[k]['verdict']=='verified' and t[k]['F']-t[k]['low_F']>1e-6 for k in ks) for t in (off,on)))
    print(' distinct>=2 off/on', *(sum((t[k]['distinct'] or 0)>=2 for k in ks) for t in (off,on)), 'strata on', Counter(on[k]['stratum'] for k in ks if (on[k]['distinct'] or 0)>=2))
    print(' lib verified vs checker accepted (on)',Counter((on[k]['verdict'],on[k]['returned']['accepted'],on[k]['returned']['kink']) for k in ks))
    for k in ks:
        r=on[k]
        if (r['verdict']=='verified')!=r['returned']['accepted']: print('   mismatch',k[0],r['verdict'],r['returned']['kink'],r['returned']['kink_reasons'],r['returned']['grad_err_max'],r['gate'][-1:] , r['returned']['strict'])
    print(' smooth-verified in band, kink gate:',Counter(g[1]=='pass' for k in ks for g in on[k]['gate'] if g[0]=='verified'))
