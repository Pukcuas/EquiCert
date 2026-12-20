"""Old-score-only logical closure versus actual equality, with crossed schedules."""
from analyze import *
from supplement import bounds_for,score_ids
from dataclasses import replace
def bits_view(board,v):
    pub,y,new,keep=v
    a=pub.arc
    with np.load(QA/(board+".npz")) as src:
        k=int(src["k"])
        single=np.ones(len(y),bool) if k else src["single_old"].astype(bool)
        ref=audit.bounds(a.bits,a.groups,k,a.left,a.right,'repair_bits',10,src.get('single_old'))
    ids=np.broadcast_to(np.arange(new.shape[1]),new.shape)
    groups=a.bits.astype(int) if k==2 else np.where(single[:,None]&(a.bits==1),-1,ids)
    diff=groups[:,a.left]!=groups[:,a.right]
    assert not np.any(a.different & ~diff)
    ar=replace(a,groups=groups,different=diff,lo=ref[0],hi=ref[1])
    alt=(replace(pub,arc=ar),y,new,keep)
    for r,s in zip(bounds_for(alt,10)[2:],(*ref,y)):assert np.array_equal(r,s)
    return alt

def main():
    ab=[];cap=[]
    for board in QA_BOARDS:
        more=load(board)
        views={'bits':bits_view(board,more),'full':more}
        n=len(more[1]);k=(n+1)//2
        identity=source_tag(board)
        for name,values in views.items():
            a=values[0].arc
            truth=values[1]
            j=truth.sum(0)>0
            gains=(truth-a.lo)[:,j]
            need=1-a.lo[:,j].sum(0)
            reachable=np.sort(gains,axis=0)[-k:].sum(0)>=need
            cap.append(dict(board=board,source=identity,n=n,view=name,flips=int(j.sum()),
                       separately_reachable=int(reachable.sum()),extra_equal=int((~a.different).sum())))
        saved={(r['method'],r['seed']):r for r in results(board) if r['budget']==50}
        for seed in SEEDS:
            tie=audit.priority(board,seed,n)
            for planner in ('bits','full','uniform','old_bits','avg','answers'):
                if planner=='bits':
                    ids=obtain(*views['bits'],tie,k,PRIME,5,board=board,seed=seed) if len(more[0].arc.left) else np.argsort(tie)[:k]
                else:
                    ids=np.array(saved[PRIME if planner=='full' else planner,seed]['ids'])
                previous=None
                for name,values in views.items():
                    res=score_ids(bounds_for(values,10),ids)
                    if previous:
                        assert previous['yes']<=res['yes'] and previous['decided']<=res['decided']
                    previous=res
                    ab.append(dict(board=board,source=identity,seed=seed,planner=planner,verifier=name,paid=k,
                                   **res,ids=ids.tolist()))
    table('archive_factorial.csv',ab)
    table('archive_caps.csv',cap)
    print(len(ab),len(cap))
if __name__=="__main__":main()
