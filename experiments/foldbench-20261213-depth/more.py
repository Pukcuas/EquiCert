"""Run the four legacy benchmark-prediction programs at full WANLI scale."""
from study import *
import compare as comp
def run():
    b='wanli'
    v,k,s=data(b);arr=panel(b,v,k,s)
    comp.STATIC=comp.DYNAMIC=()
    rows=[];cross=[]
    for seed in SEEDS:
        for pct in BUDGETS:
            for r in comp.strategies(b,v,seed,pct,{}):
                if r['method']=='tiny':continue
                assert r['method'] in HEAVY
                ids=np.array(r['ids'])
                for z,d in arr.items():
                    count=summary(d,ids)
                    common=dict(board=b,source=b,method=r['method'],budget=pct,seed=seed,n=len(v[1]),paid=len(ids),**count)
                    cross.append(dict(**common,verifier=z))
                assert all(count[j]==r[j] for j in count)
                rows.append(dict(**common,archive='full',mae=r['mae'],tau=r['tau'],native_mae=r['native_mae'],
                    native_tau=r['native_tau'],ids=ids.tolist()))
            print(seed,pct,len(rows),flush=True)
    with gzip.open(R/'routes_heavy.jsonl.gz','wt') as f:
        for r in rows:f.write(json.dumps(r,allow_nan=False)+'\n')
    store_csv('routes_heavy.csv',[{k:v for k,v in r.items() if k!='ids'} for r in rows])
    store_csv('cross_heavy.csv',cross)
if __name__=='__main__':run()
