"""Blind selectors, explicit budget receipts, and attainable ceilings."""
import argparse
import csv
import gzip
import json
import math
import numpy as np
from finite import BASE,public_bounds,residual_policy,rules,Ledger,audit,ordered
from run_frontier import obtain


def work(task,margin):
    with np.load(BASE/'data'/(task+'.npz')) as f:
        p,g,labels,cl,names,fam=(f[x] for x in ('pred','truth','labels','classes','names','families'))
    n,m=p.shape;tie=audit.priority(task,0,n)
    outfile=BASE/'results'/(task+'-m'+str(margin)+'.csv.gz')
    with gzip.open(outfile,'wt',newline='') as fp:
        w=csv.writer(fp);w.writerow('task direction certificate method budget rows systems eligible flips confirmed cross_eligible cross_flips cross_confirmed decided residual identified single_upper all_truth order'.split())
        for direction in ('fine-coarse','coarse-fine'):
            oldfun,newfun=rules(labels,cl,direction)
            old=oldfun[p,g[:,None]]
            for kind in ('witness','cell','joint'):
                pub,vs=public_bounds(p,old,oldfun,newfun,kind,margin);arc=pub.arc
                # First materialization of hidden revised outcomes, after public intervals.
                new=newfun[p,g[:,None]].astype('i1');a=arc.left;b=arc.right
                y=1000*(new[:,a].astype('i4')-new[:,b])-margin
                assert vs[np.arange(n),g].all() and np.all(arc.lo<=y) and np.all(y<=arc.hi)
                goldflip=y.sum(0)>0;cross=fam[a]!=fam[b]
                unresolved=(arc.lo!=arc.hi).any(axis=1);residual=int(unresolved.sum())
                id_count=int((vs.sum(1)==1).sum())
                baseline=arc.lo.sum(0);top=arc.hi.sum(0)
                methods=['uniform','active_width','focus_forecast','residual_policy'] if margin==10 else ['residual_policy']
                budgets=[0,20,50,75,90,100] if margin==10 else [50]
                for budget in budgets:
                    k=math.ceil(n*budget/100)
                    ix=np.flatnonzero(goldflip)
                    if k and len(ix):
                        inc=(y[:,ix]-arc.lo[:,ix])
                        best_gain=inc.sum(0) if k==n else np.partition(inc,n-k,axis=0)[-k:].sum(0)
                        single=int((baseline[ix]+best_gain>0).sum())
                    else:single=int((baseline>0).sum())
                    for method in methods:
                        ledger=Ledger(y,new,np.ones(n,bool))
                        if budget==0:ids=np.array([],int)
                        elif budget==100:ids=np.arange(n)
                        elif method=='uniform':ids=ordered(np.zeros(n),tie)[:k]
                        elif not len(a):ids=np.arange(k)
                        elif method=='residual_policy':ids=residual_policy(pub,ledger,tie,k)
                        else:ids=obtain(pub,y,new,np.ones(n,bool),tie,k,method,5)
                        assert len(ids)==len(set(ids))==k
                        lo=baseline+(y[ids]-arc.lo[ids]).sum(0);hi=top-(arc.hi[ids]-y[ids]).sum(0)
                        pos=lo>0;neg=hi<=0
                        assert not (pos&~goldflip).any() and not (neg&goldflip).any()
                        w.writerow([task,direction,kind,method,budget,n,m,len(a),int(goldflip.sum()),int(pos.sum()),int(cross.sum()),int((cross&goldflip).sum()),int((cross&pos).sum()),int((pos|neg).sum()),residual,id_count,single,int(pos.sum()==goldflip.sum()),' '.join(map(str,ids))]);fp.flush()
                print(task,margin,direction,kind,'done',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('task');ap.add_argument('--margin',type=int,default=10);args=ap.parse_args();work(args.task,args.margin)
