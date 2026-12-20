"""Static selectors use only old grades / equality. Feedback consumed only after paying."""
from study import *
import numpy.matlib
import scipy.stats as stats
import compare as comp
cond=source_fn("aistats_picker.py","compute_entropies","ModelPicker",{"stats":stats})
def picker(x,c,tie,new,keep):
    n,m=x.shape;batch=(n*5+99)//100;gamma=(1-.46)/.46
    remaining=np.ones(n,bool);cnt=np.zeros(m);chosen=[]
    while remaining.any():
        r=np.flatnonzero(remaining)
        p=scipy.special.softmax(cnt*np.log(gamma))
        score=np.asarray(cond(None,x[r],p,m,c,gamma)).ravel()
        sel=r[np.lexsort((tie[r],score.round(12)))[:batch]]
        remaining[sel]=False;chosen.extend(sel)
        cnt+=(new[sel]*keep[sel,None]).sum(0)
    return np.array(chosen)
def literature(a,k,seed,tie,new,keep):
    n,m=a.bits.shape
    x=np.stack([np.unique(row,return_inverse=True)[1] for row in a.groups])
    c=k or max(x.max()+1,2)
    assert x.max()<c
    p=np.array([np.bincount(row,minlength=c) for row in x])/m
    sizes=np.take_along_axis(p,x,axis=1)
    top=np.sort(p,axis=1);margin=1-(top[:,-1]-top[:,-2]);margin[np.ptp(p,axis=1)==0]=0
    a1,b1=np.triu_indices(m,1);D=(1-sizes).mean(0);delta=(D[a1]-D[b1])[None,:]
    # sum_c p_c*(h_b-h_a-offset)^2
    E=sizes[:,b1]-sizes[:,a1];E2=(sizes[:,b1]+sizes[:,a1])*(x[:,a1]!=x[:,b1])
    def center(scale):
        z=delta/scale
        return np.sqrt(np.maximum(0,E2-2*z*E+z*z)).sum(1)
    clocks=np.random.default_rng([20261213,seed]).exponential(size=n)
    q=(p*(p*m)*(m-p*m)).sum(1)
    scores=dict(vma=clocks/(q+.01),qbc_entropy=-stats.entropy(p,axis=1,base=2),qbc_margin=-margin,
                sawade=clocks/(center(1)+.01),amc=clocks/np.maximum(center(c),1e-12),sqrt_vma=clocks/(np.sqrt(q)+.01))
    for method,z in scores.items():yield method,np.lexsort((tie,z.round(12)))
    if k:yield 'selector_fixed',picker(x,k,tie,new,keep)
def core(v,b,seed,cache,pct):
    # Keep the original method list and wall-clock-independent tie rule.
    for row in strategies(b,v,seed,pct,cache):yield row
def run():
    book=[];cross=[];traces=[]
    tiny={}
    if (R/'tiny_runs.jsonl.gz').exists():
        for rec in map(json.loads,gzip.open(R/'tiny_runs.jsonl.gz','rt')):
            tiny.setdefault(rec['board'],[]).append(rec)
    for b in boards():
        v,k,s=data(b);arr=panel(b,v,k,s);pub,y,new,keep=v
        a=pub.arc; n,m=new.shape
        runs=[];saved=[]
        if b not in EXT:saved=list(results(b))
        elif b=='wanli':
            # Retain all inexpensive static and dynamic comparators. Slower benchmark-prediction methods are separate.
            prev=comp.HEAVY
            comp.HEAVY=()
            memo={'metrics':old_metrics(a.bits.astype(float)),'fisher':fit_items(a.bits.astype(float))}
            for seed in SEEDS:
                for pct in BUDGETS:saved.extend(core(v,b,seed,memo,pct))
            comp.HEAVY=prev
        saved.extend(tiny.get(b,[]))
        if (R/f'extras-{b}.jsonl.gz').exists():saved.extend(map(json.loads,gzip.open(R/f'extras-{b}.jsonl.gz','rt')))
        prior={(r['seed'],r['budget'],r['method']):r for r in saved}
        for seed in SEEDS:
            t=audit.priority(b,seed,n)
            for name,seq in literature(a,k,seed,t,new,keep):
                for pct in BUDGETS:
                    ids=seq[:(n*pct+99)//100]
                    saved.append(dict(board=b,method=name,budget=pct,seed=seed,ids=ids.tolist(),**assess(*v,ids,None)))
            for method in ('uniform','bits','unanimous','full','answers'):
                vv=arr.get(method,v)
                pol='uniform' if method=='uniform' else 'answers' if method=='answers' else 'pack_width'
                seq=order(b,vv,seed,n,pol)
                last=None
                for z,d in arr.items():
                    arc=d[0].arc
                    lo=arc.lo.sum(0)+np.vstack([np.zeros(y.shape[1],int),np.cumsum((y-arc.lo)[seq],axis=0)])
                    hi=arc.hi.sum(0)+np.vstack([np.zeros(y.shape[1],int),np.cumsum((y-arc.hi)[seq],axis=0)])
                    yes=lo>0;no=hi<=0
                    true=y.sum(0)>0
                    assert not (yes&~true).any() and not (no&true).any()
                    assert (yes[-1]|no[-1]).all()
                    hit=(yes|no).argmax(0)
                    if last is not None:assert np.all(hit<=last)
                    last=hit
                    pts=np.sort(hit)
                    traces.append(dict(board=b,source=src(b),seed=seed,planner=method,verifier=z,n=n,pairs=len(true),flips=int(true.sum()),
                        to90=int(pts[(9*len(pts)+9)//10-1]) if len(pts) else 0,to100=int(hit.max(initial=0)),
                        mean=float(hit.mean()) if len(hit) else 0,plus_sum=int(hit[true].sum()),
                        first_paid=hit.tolist(),truth=true.astype(int).tolist(),order=seq.tolist()))
                if method not in arr and b not in EXT:continue
                for pct in BUDGETS:
                    limit=(n*pct+99)//100
                    ids=order(b,vv,seed,limit,pol)
                    name=pol if method in ('uniform','answers','full') else 'pack_'+method
                    if (seed,pct,name) in prior:
                        assert prior[seed,pct,name]['ids']==ids.tolist();continue
                    saved.append(dict(board=b,method=name,budget=pct,seed=seed,ids=ids.tolist(),**assess(*vv,ids,None)))
        for r in saved:
            ids=np.array(r['ids'],int);method=r['method']
            primary={'pack_bits':'bits','pack_unanimous':'unanimous'}.get(method,'full')
            prev=None
            for z,d in arr.items():
                count=summary(d,ids)
                if prev is not None:assert prev['yes']<=count['yes'] and prev['decided']<=count['decided']
                prev=count
                common=dict(board=b,source=src(b),method=method,budget=r['budget'],seed=r['seed'],n=n,paid=len(ids),**count)
                cross.append(dict(**common,verifier=z))
                if primary==z:
                    assert all(count[j]==int(r[j]) for j in count)
                    book.append(dict(**common,archive=primary,mae=r['mae'],tau=r['tau'],native_mae=r.get('native_mae'),
                         native_tau=r.get('native_tau'),ids=ids.tolist()))
        if b in EXT or len(book)%10==0:print(b,len(book),flush=True)
    assert len(book)==len({(r['board'],r['budget'],r['seed'],r['method']) for r in book})
    for ns,rr,skip in [('routes',book,('ids',)),('times',traces,('first_paid','truth','order'))]:
        with gzip.open(R/(ns+label()+'.jsonl.gz'),'wt',compresslevel=3) as f:
            for row in rr:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        store_csv(ns+label()+'.csv',[{k:v for k,v in r.items() if k not in skip} for r in rr])
    store_csv('cross'+label()+'.csv',cross)
    print(len(book),len(cross),len(traces))
if __name__=='__main__':run()
