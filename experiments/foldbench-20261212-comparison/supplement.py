"""Post-unblinding diagnostics, separated from the registered comparisons."""
from analyze import *

def bounds_for(v,margin,erase=False):
    pub,y,new,keep=v
    a=pub.arc
    i,j=audit.pairs(a.bits,margin)
    same=a.groups[:,i]==a.groups[:,j]
    if erase:same.fill(False)
    lo=np.where(same,-margin,1000*(pub.lower[:,i].astype(int)-pub.upper[:,j])-margin)
    hi=np.where(same,0 if pub.has_withdrawals else -margin,1000*(pub.upper[:,i].astype(int)-pub.lower[:,j])-margin)
    actual=(1000*(new[:,i].astype(int)-new[:,j])-margin)*keep[:,None]
    return i,j,lo,hi,actual

def score_ids(bounds,ids):
    i,j,lo,hi,y=bounds
    pos=(lo.sum(0)+(y[ids]-lo[ids]).sum(0))>0
    neg=(hi.sum(0)+(y[ids]-hi[ids]).sum(0))<=0
    f=y.sum(0)>0
    assert not (pos&~f).any() and not (neg&f).any()
    return dict(eligible=len(i),flips=int(f.sum()),yes=int(pos.sum()),decided=int((pos|neg).sum()))

def sieve(pub,y,k,tie,prior):
    # At each 5% batch, eliminate pairs for which even the largest remaining
    # changes cannot possibly beat the threshold. Then retain the original priority.
    lo,hi=pub.arc.lo,pub.arc.hi
    L,U=lo.sum(0),hi.sum(0)
    n=len(y)
    unused=np.ones(n,bool)
    order=[]
    while len(order)<k:
        need=k-len(order)
        pool=np.flatnonzero(unused)
        j=(L<=0)&(U>0)
        width=(hi-lo)[np.ix_(pool,j)]
        reachable=L[j]+np.partition(width,len(pool)-need,axis=0)[-need:].sum(0)>0
        useful=(width[:,reachable]>0).any(1)
        ids=pool[np.lexsort((tie[pool],-prior[pool],~useful))[:min(need,(n*5+99)//100)]]
        unused[ids]=False
        order.extend(ids.tolist())
        L+=(y[ids]-lo[ids]).sum(0)
        U+=(y[ids]-hi[ids]).sum(0)
    return np.array(order,int)

def clean_wmt(b,v):
    # Retain rater identity. Disregard source-issue spans, not all their ratings.
    lang=b.split("-")[-1]
    path=SRC/("mqm-"+lang+".tar.gz")
    systems=json.loads((OUT/f'{b}-coverage.json').read_text())['systems']
    keys=json.load(gzip.open(OUT/f'{b}-keys.json.gz'))
    groups=defaultdict(list)
    with tarfile.open(path) as t:
        f=t.extractfile(next(m for m in t if m.name.endswith('.tsv') and not Path(m.name).name.startswith('._')))
        next(f)
        for raw in f:
            r=raw.decode().split('\t')
            if not r[0] in systems:continue
            category,severity=(x.strip().lower() for x in r[7:9])
            if severity=='hotw-test':continue
            assert severity in ('major','minor','no-error')
            err=2 if severity=='major' or 'non-translation' in category else int(severity=='minor')
            groups[tuple(r[1:4]),r[0],r[4]].append((err,0 if category=='source issue' else err))
    index=defaultdict(list)
    for (key,sys,r),vals in groups.items():index[key,sys].append(np.max(vals,axis=0))
    votes=np.array([[index[tuple(k),s] for s in systems] for k in keys])
    assert votes.shape==(len(keys),len(systems),3,2)
    majority=np.sort(votes,axis=2)[:,:,1]
    old=(majority==0).astype(int);new=(majority<2).astype(int)
    assert np.array_equal(old[:,:,0],v[0].arc.bits) and np.array_equal(new[:,:,0],v[2])
    old_changes=int((old[:,:,0]!=old[:,:,1]).sum())
    new_changes=int((new[:,:,0]!=new[:,:,1]).sum())
    x,y=old[:,:,1],new[:,:,1]
    g=np.broadcast_to(np.arange(x.shape[1]),x.shape)
    return make_fixed(x,y,g,g,x,np.ones_like(x),10),old_changes,new_changes

def run():
    controls=[];sensitivity=[];source=[];pool=[]
    for board in BOARDS:
        v=load(board)
        pub,y,new,keep=v
        a=pub.arc
        n=len(y);k=(n+1)//2
        rr=[r for r in results(board) if r['budget']==50]
        raw={int(r["seed"]):r for r in rr if r["method"]==PRIME}
        known=bounds_for(v,10)
        weaker=bounds_for(v,10,True)
        for seed in SEEDS:
            tie=audit.priority(board,seed,n)
            order=np.array(raw[seed]['ids'])
            for variant in ('same_queue_no_equality','original','score_only','horizon_screen'):
                ids=order
                if variant in ('score_only','horizon_screen') and len(a.left):
                    ids=obtain(pub,y,new,keep,tie,k,variant,5,board=board,seed=seed)
                res=score_ids(weaker if variant=='same_queue_no_equality' else known,ids)
                if variant=='original':assert res['yes']==raw[seed]['yes']
                controls.append(dict(board=board,source=source_tag(board),method=variant,seed=seed,
                    paid=k,**res,ids=ids.tolist()))
            for name,prior in [('avg',-a.bits.mean(1)),('var',a.bits.var(1)),('answers',a.different.sum(1)),('uniform',np.zeros(n))]:
                ids=sieve(pub,y,k,tie,prior)
                controls.append(dict(board=board,source=source_tag(board),method='sieve_'+name,seed=seed,
                    paid=k,**score_ids(known,ids),ids=ids.tolist()))
        # Refit all margin-dependent strategies from old information and actual paid answers.
        for margin in (5,10,20):
            v2=load(board,margin) if margin!=10 else v
            ar=v2[0].arc
            bound=bounds_for(v2,margin)
            for seed in SEEDS:
                tie=audit.priority(board,seed,n)
                for method in (PRIME,'pack','focus_forecast','no_direction','avg','answers','uniform'):
                    if method in ('avg','uniform') or margin==10:
                        ids=np.array(next(r['ids'] for r in rr if r['method']==method and r['seed']==seed))
                    elif method=='answers':ids=np.lexsort((tie,-ar.different.sum(1)))[:k]
                    elif not len(ar.left):ids=np.argsort(tie)[:k]
                    else:ids=obtain(*v2,tie,k,method,5,board=board,seed=seed)
                    sensitivity.append(dict(board=board,source=source_tag(board),margin=margin,
                        method=method,seed=seed,paid=k,**score_ids(bound,ids),ids=ids.tolist()))
        if board in FRESH:
            clean,oc,nc=clean_wmt(board,v)
            src=clean[0].arc.bits.astype(float)
            cache={"metrics":old_metrics(src),"fisher":fit_items(src)}
            for seed in SEEDS:
                for pct in BUDGETS:
                    for r in strategies(board,clean,seed,pct,cache):
                        source.append(dict(board=board,old_changes=oc,new_changes=nc,method=r['method'],
                            budget=pct,seed=seed,paid=r['paid'],**score_ids(bounds_for(clean,10),r['ids']),ids=r['ids']))
            upper=clairvoyant(board,clean,50,{},[])
            pool.append(upper)
        if board in FRESH+SPECIAL:print(board,len(controls),len(sensitivity),len(source),flush=True)
    table('controls.csv',controls)
    table('sensitivity.csv',sensitivity)
    table('mqm_no_source.csv',source)
    table('mqm_no_source_oracle.csv',pool)
if __name__=='__main__':
    with threadpool_limits(1):run()
