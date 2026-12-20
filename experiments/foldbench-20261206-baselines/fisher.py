"""Rodriguez et al. ACL 2021 equations 2/3, adapted to the common review interface."""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
import numpy as np
from policies import irt_discrimination, ordered
from run import BUDGETS, budget, board_arrays, decisions


def logistic(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def fit_items(old):
    slopes = irt_discrimination(old)
    abil = np.zeros(old.shape[1])
    bias = np.zeros(len(old))
    for _ in range(35):
        p = logistic(slopes[:, None]*abil + bias[:, None])
        bias -= np.clip(((p-old).sum(1)+bias)/((p*(1-p)).sum(1)+1),-1,1)
        p = logistic(slopes[:, None]*abil + bias[:, None])
        abil -= np.clip((slopes@(p-old)+abil)/(slopes**2 @ (p*(1-p))+1),-1,1)
    return slopes,bias


def fisher_queue(slopes,bias,old,tie,query):
    n,m=old.shape
    indices=ordered(slopes,tie)[:min(25,n)].tolist()
    seen=np.zeros(n,bool)
    kept=np.zeros(n,bool)
    grades=np.zeros_like(old)
    def reveal(selection):
        assert not seen[selection].any()
        accepted, fresh = query(selection)
        seen[selection]=True
        kept[selection]=accepted
        grades[selection]=fresh
    reveal(indices)
    ability=np.zeros(m)
    while not seen.all():
        a,b,y=slopes[kept],bias[kept],grades[kept]
        for _ in range(12):
            p=logistic(a[:,None]*ability+b[:,None])
            step=(a@(p-y)+ability)/(a**2@(p*(1-p))+1)
            ability-=np.clip(step,-1,1)
            if np.max(np.abs(step))<1e-6: break
        prob=logistic(slopes[:,None]*ability+bias[:,None])
        info=slopes**2 * (prob*(1-prob)).sum(1)
        selection=ordered(info,tie,~seen)[:budget(n,5)]
        reveal(selection)
        indices.extend(selection.tolist())
    return np.array(indices,dtype='i4')


def main(project,folder,out,phase):
    sys.path.insert(0,str(project/'experiments/revision-evidence-20261205'))
    import audit_new as audit
    with gzip.open(out/(phase+'-fisher.csv.gz'),'wt',newline='') as handle, gzip.open(out/(phase+'-fisher-queues.jsonl.gz'),'wt') as queues:
        writer=None
        for path in sorted(folder.glob('*.npz')):
            with np.load(path,allow_pickle=False) as f: data=dict(f)
            arc,truth=board_arrays(data,10,audit)
            n=len(arc.bits)
            if not len(arc.left): continue
            slopes,bias=fit_items(arc.bits)
            def query(ids):
                return data['repair_keep'][ids].copy(),data['revised'][ids].copy()
            for seed in range(16):
                tie=audit.priority(path.stem,seed,n)
                order=fisher_queue(slopes,bias,arc.bits,tie,query)
                label,stop=decisions(arc,truth,order)
                queues.write(json.dumps([path.stem,seed,'fisher',0,order.tolist()],separators=(',',':'))+'\n')
                for percent in BUDGETS:
                    paid=budget(n,percent)
                    record=dict(source=path.stem.split('-')[0],board=path.stem,margin=10,batch=5,n=n,pairs=len(label),flips=int(label.sum()),seed=seed,method='fisher',budget=percent,paid=paid,confirmed=int(((stop<=paid)&label).sum()),decided=int((stop<=paid).sum()),flip_cost_sum=int(stop[label].sum()))
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=list(record),lineterminator='\n');writer.writeheader()
                    writer.writerow(record)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ('project','input','out'): a.add_argument('--'+k,type=Path,required=True)
    a.add_argument('--phase',required=True)
    args=a.parse_args();main(args.project,args.input,args.out,args.phase)

