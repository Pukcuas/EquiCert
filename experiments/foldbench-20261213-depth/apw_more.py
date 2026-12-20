"""Complete APW-hard on the larger NLI tasks."""
from study import *
import compare as comp
def run(b):

    v,k,s=data(b);arr=panel(b,v,k,s)
    comp.STATIC=comp.DYNAMIC=()
    rows=[];cross=[]
    for seed in SEEDS:
        for pct in BUDGETS:
            n=len(v[1]);budget=(n*pct+99)//100
            ids,w,pad=anchors(v[0].arc.bits.astype(float),budget,seed,audit.priority(b,seed,n),'apw')
            r=dict(method='apw',**assess(*v,ids,w@(v[2][ids]*v[3][ids,None])))
            if len(ids)==budget:
                for z,d in arr.items():
                    count=summary(d,ids)
                    common=dict(board=b,source=src(b),method=r['method'],budget=pct,seed=seed,n=len(v[1]),paid=len(ids),**count)
                    cross.append(dict(**common,verifier=z))
                assert all(count[j]==r[j] for j in count)
                rows.append(dict(**common,archive='full',mae=r['mae'],tau=r['tau'],native_mae=r['native_mae'],
                    native_tau=r['native_tau'],ids=ids.tolist()))
            print(seed,pct,len(rows),flush=True)
    return rows,cross
if __name__=='__main__':
    rr=[];cc=[]
    for b in ('chaos-snli','chaos-mnli_m','chaos-alphanli','wanli'):
        a,c=run(b);rr+=a;cc+=c
    with gzip.open(R/'routes_apw.jsonl.gz','wt') as f:
        for r in rr:f.write(json.dumps(r,allow_nan=False)+'\n')
    assert len(rr)==48
    store_csv('routes_apw.csv',[{k:v for k,v in r.items() if k!='ids'} for r in rr])
    store_csv('cross_apw.csv',cc)
