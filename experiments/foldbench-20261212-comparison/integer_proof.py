"""Integer-only upper certificates for the old-score archive. No LP or MILP import."""
from pathlib import Path
import csv,json,gzip,itertools
import numpy as np

here=Path(__file__).resolve().parent
out=here/'results'
def certify(r):
    b=r['board']
    with np.load(here.parent/'revision-evidence-20261205'/'prepared'/(b+'.npz')) as src:
        old=src['old'].astype(np.int64);new=src['revised'].astype(np.int64)
        keep=src['repair_keep'].astype(np.int64)
        k=int(src['k'])
        unique=src['single_old'].astype(bool) if k==0 else np.ones(len(old),bool)
    n,m=old.shape
    budget=(n+1)//2
    total=old.sum(0)
    scores=keep@new
    i,j=np.where(((total[None,:]-total[:,None])*100>n)&
                 ((scores[:,None]-scores[None,:])*100>keep.sum()))
    assert len(i)==int(r['flips'])
    # Use scale 100 instead of the main software's 1000, since both margins are 1%.
    eq=(old[:,i]==old[:,j]) if k==2 else ((old[:,i]*old[:,j]==1)&unique[:,None])
    floor=-1-100*(~eq).astype(int)
    actual=(100*(new[:,i]-new[:,j])-1)*keep[:,None]
    gains=actual-floor
    demands=1-floor.sum(0)
    assert (gains>=0).all()
    z=list(map(int,r['ids'].split()))
    assert len(set(z))==len(z)==budget and max(z)<n and min(z)>=0
    lower=int((gains[z].sum(0)>=demands).sum())
    assert lower==int(r['feasible'])
    possible=(np.sort(gains,axis=0)[-budget:].sum(0)>=demands)
    d=int(possible.sum())
    assert d==int(r['individual'])
    examined=0
    equal=0
    upper=d
    if d>lower:
        # For every subset of individually possible reversals, sum its integer demands.
        # If even the best k rows cannot pay this total, no superset can be certified.
        assert d<=20
        masks=np.arange(1<<d)
        excluded=np.zeros(len(masks),bool)
        for ind in np.array_split(masks,max(1,len(masks)//1024)):
            weights=(ind[:,None]>>np.arange(d))&1
            by_item=weights@gains[:,possible].T
            top=np.partition(by_item,-budget,axis=1)[:,-budget:].sum(1)
            excluded[ind]=top<weights@demands[possible]
        direct=excluded.copy()
        for bit in range(d):
            tmp=excluded.reshape(-1,2,1<<bit)
            tmp[:,1,:]|=tmp[:,0,:]
        upper=int(np.bitwise_count(masks[~excluded]).max())
        examined=len(masks)
        equal=int(((np.bitwise_count(masks)==upper+1)&excluded).sum())
        np.savez_compressed(out/f"proof-{b}.npz",i=i[possible],j=j[possible],
            impossible_by_sum=np.packbits(direct),impossible_by_subset=np.packbits(excluded))
    assert upper==lower==int(r['upper'])
    main=[json.loads(t) for t in gzip.open(out/(b+'.jsonl.gz'))]
    matched=[]
    with np.load(here.parent/'revision-evidence-20261205'/'prepared'/(b+'.npz')) as src:
        x=src['choices']
    full=-1-100*(x[:,i]!=x[:,j]).astype(int)
    for a in main:
        if a['method']=='pack_width' and a['budget']==50:
            obs=np.zeros(n,bool);obs[a['ids']]=True
            yes=int(((actual[obs].sum(0)+full[~obs].sum(0))>0).sum())
            assert yes==a['yes']
            matched.append(yes)
    assert len(matched)==3
    return dict(board=b,source=b.split('-')[0],n=n,budget=budget,flips=len(i),
                individual=d,feasible=lower,upper=upper,masks=examined,
                alternatives_excluded=equal,full0=matched[0],full1=matched[1],full2=matched[2])
def main():
    with (out/'oracle_bits.csv').open() as f:records=[certify(r) for r in csv.DictReader(f)]
    assert len(records)==74
    with (out/'integer_proof.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    for source in ['mmlu','platinum','chaos']:
        print(source,{x:sum(r[x] for r in records if r['source']==source)
                      for x in ['flips','individual','feasible','upper','masks','alternatives_excluded','full0','full1','full2']})
if __name__=='__main__':main()
