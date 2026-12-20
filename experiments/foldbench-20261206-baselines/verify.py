"""Recompute queue scores from row-level panels using separate integer arithmetic."""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from summarize import save

PCTS=(10,20,50,75,100)


def reconstruct(data, margin=10):
    old=data['old'].astype('i4'); new=data['revised'].astype('i4');keep=data['repair_keep'].astype(bool)
    n,m=old.shape
    oldtot=old.sum(0)
    pairs=[(i,j) for i in range(m) for j in range(m) if (oldtot[j]-oldtot[i])*1000>n*margin]
    # Production orders pairs by original unordered model indices. Rebuild that order separately.
    pairs.sort(key=lambda v:tuple(sorted(v)))
    a=np.array([p[0] for p in pairs],dtype=int);b=np.array([p[1] for p in pairs],dtype=int)
    same=data['choices'][:,a]==data['choices'][:,b]
    if data.get('independent_ratings',False):same=np.zeros_like(same)
    low=np.where(same,-margin,-1000-margin)
    high=np.where(same,(-margin if data.get('fixed_retention',False) else 0),1000-margin)
    if data.get('additive_grades',False):
        low=np.where(old[:,a]>0,-margin,-1000-margin)
        high=np.where(old[:,b]>0,0,1000-margin)
    actual=(1000*(new[:,a]-new[:,b])-margin)*keep[:,None]
    assert (actual>=low).all() and (actual<=high).all()
    flipped=(new[keep][:,a].sum(0)-new[keep][:,b].sum(0))*1000 > int(keep.sum())*margin
    assert np.array_equal(actual.sum(0)>0,flipped)
    return actual,low,high,flipped


def gold_oracle(name, actual, low, flipped):
    n=len(low)
    gain=(actual-low)[:,flipped]
    cumulative=low[:,flipped].sum(0)+np.cumsum(-np.sort(-gain,axis=0),axis=0)
    stops=np.argmax(cumulative>0,axis=0)+1 if gain.shape[1] else np.array([])
    assert not len(stops) or (cumulative[-1]>0).all()
    return dict(board=name,source=name.split('-')[0],n=n,eligible=len(flipped),flips=int(flipped.sum()),
                lower_bound_cost_sum_fraction=float(stops.sum()/n),
                **{'reachable_'+str(p):int((stops<=(n*p+99)//100).sum()) for p in PCTS})


def files_for(phase,root):
    return [(root/(phase+results),root/(phase+orders)) for results,orders in
            [('-seeds.csv.gz','-queues.jsonl.gz'),('-fisher.csv.gz','-fisher-queues.jsonl.gz'),('-controls.csv.gz','-control-queues.jsonl.gz')]]


def verify(project, root):
    prior=project/'experiments/revision-evidence-20261205'
    sys.path.insert(0,str(prior))
    import audit_new
    import external as ex
    from policies import Review,adaptive
    history_count=0;cells=0;future_tests=0
    archive_stats=[];oracles=[];past_replayed=0
    primary_reference={}
    for phase,fld in [('main',prior/'prepared'),('external',root.parent/'external')]:
        truth={}
        for p in sorted(fld.glob('*.npz')):
            with np.load(p,allow_pickle=False) as f: data=dict(f)
            actual,lo,hi,flipped=reconstruct(data)
            truth[p.stem]=(actual,lo,hi,flipped)
            oracles.append(gold_oracle(p.stem,actual,lo,flipped))
            archive_stats.append(dict(board=p.stem,rows=len(lo),retained=int(data['repair_keep'].sum()),models=len(data['names']),old_eligible=len(flipped),flips=int(flipped.sum()),old_score_counts='|'.join(str(int(x)) for x in data['old'].sum(0))))
            if len(flipped):
                arc, pay=ex.external_arrays(data,10,audit_new)
                tie=audit_new.priority(p.stem,0,len(lo))
                batch=(len(lo)*5+99)//100
                for method in ('candidate','no_direction','active_width'):
                    first=adaptive(arc,Review(pay),tie,method)
                    alt=lo.copy()
                    fixed=first[:2*batch]
                    alt[fixed]=actual[fixed]
                    second=adaptive(arc,Review(alt),tie,method)
                    assert np.array_equal(first[:3*batch],second[:3*batch])
                    future_tests+=1
        for res,orders in files_for(phase,root):
            with gzip.open(res,'rt') as h:
                rows={(r['board'],int(r['seed']),r['method'],int(r['budget'])):r for r in csv.DictReader(h)}
            pending=set(rows)
            if phase=='main' and res.name.endswith('-seeds.csv.gz'):
                primary_reference.update(rows)
            with gzip.open(orders,'rt') as handle:
                for line in handle:
                    board,seed,method,budget,indices=json.loads(line)
                    actual,lo,hi,flipped=truth[board]
                    n=len(lo);ids=np.asarray(indices,dtype=int)
                    assert len(set(indices))==len(ids) and ids.min()>=0 and ids.max()<n
                    if not budget:assert len(ids)==n
                    for pct in ([budget] if budget else PCTS):
                        k=(n*pct+99)//100
                        selected=ids[:k]
                        assert len(selected)==k
                        inspected=np.zeros(n,bool);inspected[selected]=True
                        free=~inspected
                        paid=actual[inspected].sum(0)
                        lower=paid+lo[free].sum(0)
                        upper=paid+hi[free].sum(0)
                        positive=lower>0;negative=upper<=0
                        assert not (positive&~flipped).any() and not (negative&flipped).any()
                        key=(board,seed,method,pct);row=rows[key];pending.remove(key)
                        assert (int(row['confirmed']),int(row['decided']),int(row['flips']),int(row['pairs']),int(row['paid']))==(int(positive.sum()),int((positive|negative).sum()),int(flipped.sum()),len(flipped),k)
                        cells+=len(flipped)
                    if not budget and flipped.any():
                        # For each true reversal determine the minimum paid prefix by a binary search.
                        idx=ids
                        start=np.zeros(flipped.sum(),int);end=np.full(flipped.sum(),n,int)
                        prefix=np.vstack([np.zeros((1,flipped.sum()),int),np.cumsum(actual[idx][:,flipped]-lo[idx][:,flipped],axis=0)])
                        j=np.arange(flipped.sum());cutoff=-lo[:,flipped].sum(0)
                        while (start<end).any():
                            mid=(start+end)//2
                            good=prefix[mid,j]>cutoff
                            start=np.where(~good & (start<end),mid+1,start)
                            end=np.where(good,mid,end)
                        assert int(start.sum())==int(rows[board,seed,method,50]['flip_cost_sum'])
                    history_count+=1
            assert not pending
    baseline_names={'uniform','old_bits','answers','entropy','second_moment'}
    for f in ['old-budgets.csv.gz','chaos-budgets.csv.gz']:
        with gzip.open(prior/'results'/f,'rt') as h:
            for r in csv.DictReader(h):
                if r['arm']!='repair_full' or r['method'] not in baseline_names or int(r['seed'])>=16:continue
                for pct in (10,20,50):
                    now=primary_reference[r['board'],int(r['seed']),r['method'],pct]
                    assert int(now['confirmed'])==int(r['confirmed_'+str(pct)])
                    assert int(now['decided'])==int(r['decided_'+str(pct)])
                    past_replayed+=1
    totals=defaultdict(Counter)
    for r in oracles:
        group=totals[r['source']]
        for k,v in r.items():
            if k not in ('board','source'):group[k]+=v
    combined=[]
    for s,g in totals.items():
        combined.append(dict(source=s,**g,oracle_mean_cost_pct=100*g['lower_bound_cost_sum_fraction']/g['flips'] if g['flips'] else ''))
    save(root/'oracle-per-board.csv',oracles)
    save(root/'oracle.csv',combined)
    save(root/'archive-coverage.csv',archive_stats)
    report=dict(boards=len(archive_stats),recorded_orders_and_subsets=history_count,individual_pair_budget_decisions_checked=cells,errors=0,blind_future_prefix_checks=future_tests,matched_archived_seed_budget_rows=past_replayed)
    (root/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();verify(a.project,a.out)

