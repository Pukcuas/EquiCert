"""Evaluate point estimates of the full revised leaderboard on exactly the purchased rows."""
import argparse
import csv
import gzip
import json
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from summarize import save
from policies import ordered, cluster_at_budget
from fisher import fisher_queue, fit_items

METHODS={'uniform','answers','cluster_score','fisher','no_direction','candidate'}
BUDGETS=(20,50,75)


def predict(old, actual_new, keep, ids):
    n=len(old)
    left=np.ones(n,bool);left[ids]=False
    x=old.astype(float)
    # Only the already purchased labels reach this function.
    assert len(actual_new)==len(keep)==len(ids)
    observed=np.column_stack([actual_new*keep[:,None],keep])
    prior=np.column_stack([x,np.ones(n)])
    residual=observed-prior[ids]
    def make(total):
        return total[:-1]/max(total[-1],1e-12)
    yield 'old_fill', make(observed.sum(0)+prior[left].sum(0))
    yield 'sample_mean', make(observed.mean(0)) if np.any(keep) else x.mean(0)
    scale=np.maximum(x.std(0),1.e-6)
    design=(x-x.mean(0))/scale
    train=design[ids]; mu=train.mean(0); centered=train-mu
    target=residual-residual.mean(0)
    beta=np.linalg.solve(centered.T@centered+np.eye(x.shape[1]),centered.T@target)
    unseen=prior[left]+residual.mean(0)+(design[left]-mu)@beta
    unseen[:,-1]=np.clip(unseen[:,-1],0,1)
    unseen[:,:-1]=np.clip(unseen[:,:-1],0,unseen[:,-1:])
    yield 'ridge_delta',make(observed.sum(0)+unseen.sum(0))
    if left.any():
        # Average equally distant representatives, avoiding arbitrary label-dependent ties.
        dist=x[left].sum(1)[:,None]+x[ids].sum(1)-2*x[left]@x[ids].T
        nearest=dist==dist.min(1)[:,None]
        unseen=(nearest@observed)/nearest.sum(1)[:,None]
        yield 'nearest',make(observed.sum(0)+unseen.sum(0))
    else:
        yield 'nearest',make(observed.sum(0))


def scores(pred,gold,left,right):
    d=pred[left]-pred[right]
    ps=np.where(np.abs(d)<1e-10,0,np.sign(d))
    gs=np.sign(gold[left]-gold[right])
    denom=np.sqrt(np.count_nonzero(ps)*np.count_nonzero(gs))
    tau=float((ps*gs).sum()/denom) if denom else None
    return tau,float((ps==gs).mean()),float(np.abs(pred-gold).mean()*100)


def all_queues(root,project,phase,data):
    for file in (root/(phase+'-queues.jsonl.gz'),root/(phase+'-fisher-queues.jsonl.gz')):
        with gzip.open(file,'rt') as queues:
            for line in queues:
                yield json.loads(line)
    sys.path.insert(0,str(project/'experiments/revision-evidence-20261205'))
    import audit_new as audit
    inventory=json.loads((root/(phase+'-run.json')).read_text())['inputs']
    for info in inventory:
        if info['pairs']:continue
        board=info['board'];d=data[board];old=d['old'];n=len(old)
        slopes,bias=fit_items(old)
        tag=int.from_bytes(hashlib.sha256(board.encode()).digest()[:4],'little')
        for seed in range(16):
            tie=audit.priority(board,seed,n)
            default=ordered(np.zeros(n),tie)
            for method in ('answers','uniform','candidate','no_direction'):
                yield board,seed,method,0,default
            def reveal(ids):return d['repair_keep'][ids],d['revised'][ids]
            yield board,seed,'fisher',0,fisher_queue(slopes,bias,old,tie,reveal)
            for pct in BUDGETS:
                k=(n*pct+99)//100
                rng=np.random.default_rng([20261206,tag,seed,pct])
                yield board,seed,'cluster_score',pct,cluster_at_budget(old,k,tie,rng)


def select(root, project, phase):
    folder=project/'experiments/revision-evidence-20261205/prepared' if phase=='main' else root.parent/'external'
    data={}
    for f in folder.glob('*.npz'):
        with np.load(f) as ds:data[f.stem]=dict(ds)
    with gzip.open(root/(phase+'-rank-estimates.csv.gz'),'wt',newline='') as handle:
        writer=None
        for board,seed,method,at,order in all_queues(root,project,phase,data):
            if method not in METHODS or (at and at not in BUDGETS):continue
            d=data[board];old=d['old'];keep=d['repair_keep']
            n,m=old.shape
            gold=d['revised'][keep].mean(0)
            a,b=np.triu_indices(m,1)
            for pct in ((at,) if at else BUDGETS):
                ids=np.asarray(order[:(n*pct+99)//100])
                for fill,pred in predict(old,d['revised'][ids],keep[ids],ids):
                    tau,paired,mae=scores(pred,gold,a,b)
                    row=dict(phase=phase,source=board.split('-')[0],board=board,seed=seed,budget=pct,method=method,estimator=fill,tau_b=tau,pair_accuracy=paired,mae_pp=mae)
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=list(row),lineterminator='\n');writer.writeheader()
                    writer.writerow(row)


def summary(root):
    agg=defaultdict(lambda:defaultdict(list))
    for f in sorted(root.glob('*-rank-estimates.csv.gz')):
        with gzip.open(f,'rt') as h:
            for row in csv.DictReader(h):
                key=tuple(row[x] for x in ['phase','source','budget','method','estimator'])
                agg[key][row['board']].append(row)
    rows=[]
    for key,boards in sorted(agg.items()):
        taus=[];maes=[];acc=[];num_taus=0;total=0
        for values in boards.values():
            valid=[float(x['tau_b']) for x in values if x['tau_b']!='']
            if valid:taus.append(np.mean(valid))
            num_taus+=len(valid);total+=len(values)
            maes.append(np.mean([float(x['mae_pp']) for x in values]))
            acc.append(np.mean([float(x['pair_accuracy']) for x in values]))
        rows.append(dict(zip(['phase','source','budget','method','estimator'],key),boards=len(boards),boards_defined_tau=len(taus),defined_runs=num_taus,runs=total,tau_b=np.mean(taus) if taus else '',pair_accuracy_pct=np.mean(acc)*100,mae_pp=np.mean(maes)))
    save(root/'point-ranking.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--phase',choices=('main','external','summary'),required=True)
    a=p.parse_args()
    if a.phase=='summary':summary(a.out)
    else:select(a.out,a.project,a.phase)

