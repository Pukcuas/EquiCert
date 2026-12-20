"""Additional frozen-archive controls at the primary budget, plus intervention on unpaid labels."""
from pathlib import Path
import csv,json,math,sys
import numpy as np
from finite import BASE,public_bounds,rules,Ledger,audit,residual_policy
from latent_policy import fit,select_latent
from run_frontier import obtain,static_scores

def run(task,train):
    with np.load(BASE/'data'/(task+'.npz')) as f:p,g,labels,cl=(f[k] for k in ('pred','truth','labels','classes'))
    n=len(p);k=math.ceil(n*.5);tie=audit.priority(task,0,n)
    out=[]
    for direct in ('fine-coarse','coarse-fine'):
        of,nf=rules(labels,cl,direct);old=of[p,g[:,None]];new=nf[p,g[:,None]].astype('i1')
        pub,ok=public_bounds(p,old,of,nf,'joint',10);arc=pub.arc;a,b=arc.left,arc.right
        y=1000*(new[:,a].astype('i4')-new[:,b])-10
        known=(y.sum(0)>0);lo=arc.lo.sum(0);hi=arc.hi.sum(0);keep=np.ones(n,bool)
        methods=['focus_forecast','candidate','no_direction','active_width','posterior','pack','pack_width','margin_only','second_moment','sawade_pps','irt_disc','uniform']
        if np.all(pub.lower>=arc.bits):methods.append('focus_gain')
        if direct=='coarse-fine':
            methods+=['horizon_trained','gain_trained','horizon_uniform'];theta=fit(train,direct)
        methods+=['residual_policy'];static=static_scores(arc,irt=True) if len(a) else {}
        def buy(kind,y,new):
            ledger=Ledger(y,new,keep)
            if not len(a):return np.arange(k)
            if kind=='residual_policy':return residual_policy(pub,ledger,tie,k)
            if kind in ('horizon_trained','gain_trained','horizon_uniform'):
                return select_latent(pub,ledger,tie,k,p,nf,ok,np.zeros(2) if kind=='horizon_uniform' else theta,kind)
            return obtain(pub,y,new,keep,tie,k,kind,5,static,task,0)
        for method in methods:
            ids=buy(method,y,new)
            pos=lo+(y[ids]-arc.lo[ids]).sum(0)>0;neg=hi-(arc.hi[ids]-y[ids]).sum(0)<=0
            assert len(ids)==len(set(ids))==k and not (pos&~known).any() and not (neg&known).any()
            altered=None
            if method in ('residual_policy','horizon_trained','gain_trained'):
                possible=ok.copy();possible[np.arange(n),g]=False
                changed=possible.any(1);changed[ids]=False
                alt=g.copy();alt[changed]=possible[changed].argmax(1)
                assert np.array_equal(of[p,alt[:,None]],old)
                revised=nf[p,alt[:,None]].astype('i1')
                alternate=1000*(revised[:,a].astype('i4')-revised[:,b])-10
                assert np.array_equal(ids,buy(method,alternate,revised))
                altered=int(np.count_nonzero((revised!=new).any(1)))
            out.append([task,direct,method,n,k,len(a),int(known.sum()),int(pos.sum()),int((pos|neg).sum()),altered,' '.join(map(str,ids))])
    with (BASE/'results'/(task+'-extra.csv.gz')).open('wb') as raw:
        import gzip,io
        with gzip.GzipFile(fileobj=raw,mode='wb') as z, io.TextIOWrapper(z,newline='') as f:
            w=csv.writer(f);w.writerow('board direction method n paid eligible flips confirmed decided changed_unpaid_rows_same_prefix order'.split());w.writerows(out)
if __name__=='__main__':run(*sys.argv[1:])
