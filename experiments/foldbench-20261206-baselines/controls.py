"""Matched ablations of the promoted width-based selector, preserving its evidence and budget."""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
import numpy as np
from policies import Review, ordered
from run import BUDGETS, budget, board_arrays, decisions
from external import external_arrays


def ablation_queue(arc, true, method, tie):
    width=(arc.hi-arc.lo).astype(float)/1000
    low=arc.lo.sum(0)
    high=arc.hi.sum(0)
    projection=arc.old.sum(0)
    pending=arc.different.sum(0)
    review=Review(true)
    uses_feedback=method=='adaptive_deficit'
    if method=='old_gap_width':
        weight=1/(1+np.maximum(-projection/1000,0))
        return ordered(width@weight,tie)
    queue=[]
    while len(queue)<len(tie):
        active=(low<=0)&(high>0)
        deficit=np.maximum(-low/1000,0)
        weight=active/(1+deficit)
        if method=='frozen_width':
            weight/= (1+np.maximum(-projection/1000,0)/np.sqrt(1+pending))**2
        order=ordered(width@weight,tie,~review.open)
        if not uses_feedback or not active.any():
            return np.asarray(queue+order.tolist())
        ids=order[:budget(len(tie),5)]
        actual=review.query(ids)
        low+=(actual-arc.lo[ids]).sum(0)
        high-=(arc.hi[ids]-actual).sum(0)
        queue.extend(ids.tolist())
    return np.asarray(queue)


def compare(project,folder,out,phase):
    sys.path.insert(0,str(project/'experiments/revision-evidence-20261205'))
    import audit_new as audit
    builder=external_arrays if phase=='external' else board_arrays
    with gzip.open(out/(phase+'-controls.csv.gz'),'wt',newline='') as h, gzip.open(out/(phase+'-control-queues.jsonl.gz'),'wt') as qs:
        w=None
        for p in sorted(folder.glob('*.npz')):
            with np.load(p) as f: data=dict(f)
            arc,true=builder(data,10,audit)
            if not len(arc.left):continue
            for seed in range(16):
                tie=audit.priority(p.stem,seed,len(arc.bits))
                for method in ('frozen_width','old_gap_width','adaptive_deficit'):
                    order=ablation_queue(arc,true,method,tie)
                    label,stop=decisions(arc,true,order)
                    qs.write(json.dumps([p.stem,seed,method,0,order.tolist()],separators=(',',':'))+'\n')
                    for pct in BUDGETS:
                        cost=budget(len(order),pct)
                        row=dict(source=p.stem.split('-')[0],board=p.stem,margin=10,batch=5,n=len(order),pairs=len(label),flips=int(label.sum()),seed=seed,method=method,budget=pct,paid=cost,confirmed=int(((stop<=cost)&label).sum()),decided=int((stop<=cost).sum()),flip_cost_sum=int(stop[label].sum()))
                        if w is None:
                            w=csv.DictWriter(h,fieldnames=list(row),lineterminator='\n');w.writeheader()
                        w.writerow(row)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('project','input','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--phase',choices=('main','external'),required=True)
    args=p.parse_args();compare(args.project,args.input,args.out,args.phase)

