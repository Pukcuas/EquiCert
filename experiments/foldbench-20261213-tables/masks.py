"""Follow up the post-hoc single-group observation with different model orders."""
from extend import *
def test():
    rows=[]
    for b in QA_BOARDS:
        if source_tag(b)=='chaos':continue
        v=load(b);a=v[0].arc
        with np.load(QA/(b+'.npz')) as f:
            k=int(f['k']);n,m=a.bits.shape
            single=f['single_old'].astype(bool) if k==0 else np.ones(n,bool)
        # Compute the exact-mode fallback only once. Reorder the mask anchor in other blocks.
        info=list(layout(a.bits,k,single,'first'))
        template=unpack(a.bits,k,single,pack_archive(a.bits,k,single,a.groups,'first'),'first')
        subset=[(i,ids,a.groups[i,ids]) for i,ids,limit,mode,w in info if mode=='first']
        scores=a.bits.sum(0)
        for seed in range(20):
            perm=np.random.default_rng(2026121300+seed).permutation(m)
            ranks=perm.argsort()
            for mode in ('first','largest','best_old','worst_old'):
                labels=template.copy()
                for i,ids,seq in subset:
                    if mode=='largest':
                        sizes=(seq[:,None]==seq[None,:]).sum(1)
                        pick=np.lexsort((ranks[ids],-sizes))[0]
                    elif mode=='first':pick=ranks[ids].argmin()
                    else:pick=np.lexsort((ranks[ids],scores[ids]*(-1 if mode=='best_old' else 1)))[0]
                    labels[i,ids]=np.where(seq==seq[pick],0,np.arange(len(seq))+1)+int(a.bits[i,ids[0]])*(m+1)
                assert not ((labels[:,:,None]==labels[:,None,:])&(a.groups[:,:,None]!=a.groups[:,None,:])).any()
                sub=from_groups(v,labels,perm)
                ids=planned(b,sub,0)
                result=summary(sub,ids)
                assert result['yes']<=summary(v,ids)['yes']
                rows.append(dict(board=b,source=source_tag(b),mode=mode,order=seed,**result,
                                 full_after=summary(v,ids)['yes'],ids=ids.tolist()))
        if b.endswith('virology') or b.endswith('drop'):print(b,len(rows),flush=True)
    assert len(rows)==5680
    save("mask_orders.csv",rows)
if __name__=='__main__':
    with threadpool_limits(1):test()
