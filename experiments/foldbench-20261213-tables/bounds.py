"""Integer-only verification of the full archive optimum, without the search solver."""
import csv,itertools,hashlib,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
Q=R.parent/'revision-evidence-20261205'/'prepared'
P=R.parent/'foldbench-20261212-comparison'/'results'
def write(f,items):
    with (R/f).open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=items[0]);w.writeheader();w.writerows(items)
def exclude(b,G0,req,possible,k,keep,lb,levels):
    # Remove the shared withdrawal term by giving every pair its largest possible credit.
    assert np.array_equal(G0%100,np.broadcast_to(1-keep[:,None],G0.shape))
    G=G0[:,possible].T//100
    D=(req[possible]-min(k,int((1-keep).sum()))+99)//100
    slack=G.sum(1)-D
    assert np.all(slack>=0)
    C=G
    demand=D
    p=len(C)
    live={(j,) for j in range(p)}
    for size in range(2,lb+2):
        candidates=[x+(j,) for x in sorted(live) for j in range(x[-1]+1,p)
                    if all(x[:a]+x[a+1:]+(j,) in live for a in range(len(x)))]
        live=set()
        for start in range(0,len(candidates),512):
            X=np.asarray(candidates[start:start+512],int)
            for weights in (1+(slack==0),):
                per_item=(C*weights[:,None])[X].sum(1)
                minimal=(demand*weights)[X].sum(1)
                top=np.partition(per_item,-k,axis=1)[:,-k:].sum(1)
                X=X[top>=minimal]
                if not len(X):break
            live.update(map(tuple,X.tolist()))
        levels.append(dict(board=b,pairs=size,considered=len(candidates),survived=len(live),
           live_sha256=hashlib.sha256(json.dumps(sorted(live)).encode()).hexdigest()))
        if size<=lb:assert live
    assert not live,(b,lb)
def run():
    levels=[];out=[]
    for r in csv.DictReader((P/'oracle.csv').open()):
        if r['source'] not in ('mmlu','platinum','chaos') or r['budget']!='50':continue
        b=r['board']
        with np.load(Q/(b+'.npz')) as f:
            old,new,keep,answers=[f[x].astype(np.int64) for x in ('old','revised','repair_keep','choices')]
        n=len(old);k=(n+1)//2
        previous=old.sum(0)
        gold=keep@new
        i,j=np.where(((previous[None,:]-previous[:,None])*100>n)&
                     ((gold[:,None]-gold[None,:])*100>keep.sum()))
        assert len(i)==int(r['flips'])
        low=-1-100*(answers[:,i]!=answers[:,j]).astype(int)
        value=keep[:,None]*(100*(new[:,i]-new[:,j])-1)
        gains=value-low
        need=1-low.sum(0)
        ids=np.asarray(list(map(int,r['ids'].split())))
        assert len(ids)==len(set(ids))==k and min(ids)>=0 and max(ids)<n
        found=int((gains[ids].sum(0)>=need).sum())
        possible=(np.sort(gains,axis=0)[-k:].sum(0)>=need)
        assert int(possible.sum())==int(r['individual'])
        assert found==int(r['feasible'])==int(r['upper'])
        joint=int(possible.sum())>found
        if joint:exclude(b,gains,need,possible,k,keep,found,levels)
        out.append(dict(board=b,source=r['source'],real=len(i),single=int(possible.sum()),certified=found,
                     proof='subset elimination' if joint else 'single-pair bound attained',paid=k))
    assert len(out)==74 and len(set(x['board'] for x in levels))==3
    write('full_proof.csv',out);write('subset_levels.csv',levels)
    print([(x['board'],x['pairs'],x['survived']) for x in levels if x['survived']<5])
    for g in ('mmlu','platinum','chaos'):print(g,sum(x['certified'] for x in out if x['source']==g))
if __name__=='__main__':
    run()
    from masks import test
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):test()
