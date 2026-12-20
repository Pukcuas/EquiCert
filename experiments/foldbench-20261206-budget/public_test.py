"""Offline certificates using native published scores on the independent panels."""
import argparse
import csv
import gzip
from decimal import Decimal
from pathlib import Path
import numpy as np
from experiment import HERE, OLD, audit, compare, oldrun
from policies import Archive, Review, ordered, static_scores, cluster_at_budget
from controls import ablation_queue
from fisher import fit_items, fisher_queue
import hashlib

BUDGETS=(10,20,50,75,100)
METHODS=['focus_forecast','no_direction','focus','extrapolate','margin_only','active_width','candidate','sawade_pps','second_moment','entropy','answers','old_bits','uniform','irt_disc']


def binary_arrays(path, margin):
    with np.load(path) as f:
        o=f['old'].astype('i4');y=f['revised'].astype('i4');g=f['groups']
        monotone=bool(f['monotone']);deterministic=bool(f['same_consistent'])
    a,b=audit.pairs(o,margin);diff=o[:,a]-o[:,b];different=g[:,a]!=g[:,b]
    if monotone:
        lo=1000*(o[:,a]-1)-margin
        hi=1000*(1-o[:,b])-margin
    else:
        lo=np.full(diff.shape,-1000-margin,dtype='i4');hi=np.full(diff.shape,1000-margin,dtype='i4')
    if deterministic:
        lo=np.where(different,lo,-margin);hi=np.where(different,hi,-margin)
    truth=1000*(y[:,a]-y[:,b])-margin
    assert np.all(lo<=truth) and np.all(truth<=hi)
    return Archive(o,different,diff,1000*diff-margin,lo,hi,g,a,b),truth


def extras(boards, seeds=16, loader=binary_arrays, prefix='external-extra'):
    with gzip.open(HERE/'results'/(prefix+'.csv.gz'),'wt',newline='') as fp,gzip.open(HERE/'results'/(prefix+'.queues.csv.gz'),'wt',newline='') as fq:
        w=csv.writer(fp);q=csv.writer(fq)
        w.writerow(['board','rows','models','pairs','flips','seed','method','budget','paid','confirmed','decided'])
        q.writerow(['board','seed','method','budget','order'])
        for board,path in boards:
            arc,truth=loader(path,10)
            with np.load(path) as f:y=f['revised']
            n,m=arc.bits.shape;flips=int((truth.sum(0)>0).sum());slopes,bias=fit_items(arc.bits)
            for seed in range(seeds):
                tie=audit.priority(board,seed,n)
                for method in ('fisher','cluster_score','adaptive_deficit','old_gap_width','frozen_width'):
                    if method=='fisher':
                        order=fisher_queue(slopes,bias,arc.bits,tie,lambda ids:(np.ones(len(ids),bool),y[ids].copy()))
                    elif method!='cluster_score':order=ablation_queue(arc,truth,method,tie)
                    for pct in BUDGETS:
                        k=oldrun.budget(n,pct)
                        if method=='cluster_score':
                            tag=int.from_bytes(hashlib.sha256(board.encode()).digest()[:4],'little')
                            order=cluster_at_budget(arc.bits,k,tie,np.random.default_rng([20261206,tag,seed,pct]))
                        ids=order[:k];c,d=oldrun.evaluate_subset(arc,truth,ids)
                        w.writerow([board,n,m,len(arc.left),flips,seed,method,pct,k,c,d]);q.writerow([board,seed,method,pct,' '.join(map(str,ids))])


def alpaca(path):
    board='alpaca';margin=Decimal('.01')
    with np.load(path) as f:
        o=np.vectorize(Decimal,otypes=[object])(f['old']);new=np.vectorize(Decimal,otypes=[object])(f['revised']);g=f['groups']
    n,m=o.shape
    os=o.sum(0);ii,jj=np.triu_indices(m,1)
    active=np.abs(os[ii]-os[jj])>margin*n
    a=np.where(os[ii]<os[jj],ii,jj)[active];b=np.where(os[ii]<os[jj],jj,ii)[active]
    exact=new[:,a]-new[:,b]-margin
    # Convert released decimal scores to common exact fixed-point integers.
    digits=max(-v.as_tuple().exponent for v in exact.ravel())
    scale=10**digits
    truth=np.array([[int(v*scale) for v in row] for row in exact],dtype=object)
    low=int((-1-margin)*scale);high=int((1-margin)*scale)
    flips=truth.sum(0)>0
    # Every unreviewed judgment can be anywhere in [0,1]. All rows have
    # the same width for every pair, so the frozen width policies select
    # the shared tie order at every batch, independently of weights.
    x=o.astype(float);diff=x[:,a]-x[:,b];shape=diff.shape
    arc=Archive(x,g[:,a]!=g[:,b],diff,1000*diff-10,np.full(shape,-1010),np.full(shape,990),g,a,b)
    static=static_scores(arc,irt=False)
    with gzip.open(HERE/'results/alpaca.csv.gz','wt',newline='') as fp,gzip.open(HERE/'results/alpaca.queues.csv.gz','wt',newline='') as fq:
        w=csv.writer(fp);q=csv.writer(fq)
        w.writerow(['board','rows','models','pairs','flips','seed','method','budget','paid','confirmed','decided'])
        q.writerow(['board','seed','method','budget','order'])
        for seed in range(16):
            tie=audit.priority(board,seed,n)
            methods=['focus_forecast','no_direction','active_width','uniform','old_bits','answers','entropy','second_moment']
            for method in methods:
                sequence=ordered(static.get(method,np.zeros(n)),tie)
                partial=np.cumsum(truth[sequence],axis=0)
                for pct in BUDGETS:
                    k=oldrun.budget(n,pct);lo=partial[k-1]+(n-k)*low;hi=partial[k-1]+(n-k)*high
                    assert not np.any((lo>0)&~flips) and not np.any((hi<=0)&flips)
                    w.writerow([board,n,m,len(a),int(flips.sum()),seed,method,pct,k,int((lo>0).sum()),int(((lo>0)|(hi<=0)).sum())])
                    q.writerow([board,seed,method,pct,' '.join(map(str,sequence[:k]))])
    tops=np.sort(truth[:,flips],axis=0)[::-1].cumsum(0)
    return {str(pct):int((tops[oldrun.budget(n,pct)-1]+(n-oldrun.budget(n,pct))*low>0).sum()) for pct in BUDGETS}


if __name__=='__main__':
    import json
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['binary','extras','alpaca'],required=True);ap.add_argument('--seeds',type=int,default=16)
    a=ap.parse_args();items=[(s,HERE/'external'/(s+'.npz')) for s in ('ifbench','mife-en')]
    if a.mode=='binary':compare(items,METHODS,BUDGETS,a.seeds,'external.csv.gz',loader=binary_arrays)
    elif a.mode=='extras':extras(items,a.seeds)
    else:(HERE/'results/alpaca-oracle.json').write_text(json.dumps(alpaca(HERE/'external/alpaca.npz'),indent=2)+'\n')
