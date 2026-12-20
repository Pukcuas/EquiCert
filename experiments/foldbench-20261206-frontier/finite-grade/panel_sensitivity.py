"""Recompute surviving keys using nested numbers of historical judges and held-out families."""
import csv
import hashlib
import numpy as np
from finite import BASE,rules,audit

def summarize(p,gold,labels,cl,evidence,targets,margin=10):
    of,nf=rules(labels,cl,'fine-coarse')
    old=of[p,gold[:,None]]
    states=np.array([np.all(of[p[:,evidence],s]==old[:,evidence],axis=1) for s in range(len(labels))]).T
    assert states[np.arange(len(p)),gold].all()
    a,b=audit.pairs(old[:,targets].astype('i4'),margin);a=targets[a];b=targets[b]
    zero=np.ones((len(p),len(a)),'i1');high=-np.ones_like(zero)
    for s in range(len(labels)):
        grades=nf[p,s].astype('i1');delta=grades[:,a]-grades[:,b]
        zero=np.minimum(zero,np.where(states[:,s,None],delta,1))
        high=np.maximum(high,np.where(states[:,s,None],delta,-1))
    new=nf[p,gold[:,None]].astype('i1')
    actual=(new[:,a]-new[:,b]).sum(0)*1000>len(p)*margin
    certified=zero.sum(0)*1000>len(p)*margin
    assert not (certified&~actual).any()
    return [len(a),int(actual.sum()),int(certified.sum()),int((states.sum(1)==1).sum()),int(np.any(zero!=high,axis=1).sum())]

def main():
    with (BASE/'results/panel-sensitivity.csv').open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow('task condition seed old_evidence_systems target_systems eligible flips zero_confirmed identified_keys residual_rows'.split())
        for task in ('dl20','dl21'):
            with np.load(BASE/'data'/(task+'.npz')) as f:p,gold,labels,cl,names,fams=(f[k] for k in ('pred','truth','labels','classes','names','families'))
            prompt=np.array([int(s.rsplit('-',1)[1]) for s in names]);ids=np.arange(len(names));n=len(p)
            for seed in range(5):
                order=sorted(set(prompt.tolist()),key=lambda v:hashlib.sha256(f'20261206:{seed}:{v}'.encode()).digest())
                for k in (1,2,4,8,16,27):
                    sub=np.flatnonzero(np.isin(prompt,order[:k]))
                    stats=summarize(p,gold,labels,cl,sub,sub)
                    w.writerow([task,'nested',seed,len(sub),len(sub),*stats])
            for family in sorted(set(fams)):
                evidence=ids[fams!=family];targets=ids[fams==family]
                w.writerow([task,'holdout-'+family,0,len(evidence),len(targets),*summarize(p,gold,labels,cl,evidence,targets)])
if __name__=='__main__':main()
