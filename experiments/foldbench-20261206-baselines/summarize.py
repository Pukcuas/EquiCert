"""Summarize paired runs with boards (not seeds or pairs) as independent resampling units."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

BASELINES = ('uniform','old_bits','answers','entropy','second_moment','irt_disc','cluster_score','active_width','fisher')
PROPOSALS = ('candidate','no_direction')


def save(path, rows):
    with path.open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def load_results(root, phase):
    groups = defaultdict(dict)
    for file in [root/(phase+'-seeds.csv.gz'),root/(phase+'-fisher.csv.gz'),root/(phase+'-controls.csv.gz')]:
        if not file.is_file():continue
        with gzip.open(file,'rt',newline='') as handle:
            for r in csv.DictReader(handle):
                key=(r['source'],int(r['margin']),int(r['batch']),int(r['budget']))
                board=groups[key].setdefault(r['board'],dict(pairs=int(r['pairs']),flips=int(r['flips']),methods={}))
                method=board['methods'].setdefault(r['method'],[])
                method.append((int(r['seed']),int(r['confirmed']),int(r['decided']),float(r['flip_cost_sum'])/int(r['n']) if r['flip_cost_sum']!='' else float('nan')))
    inventory_file=root/(('main' if phase=='sensitivity' else phase)+'-run.json')
    if groups and inventory_file.exists():
        inventory=json.loads(inventory_file.read_text())['inputs']
        for margin,batch,pct in sorted({k[1:] for k in groups}):
            sample=next(values for key,values in groups.items() if key[1:]==(margin,batch,pct) and values)
            template=next(iter(sample.values()))['methods']
            for board in inventory:
                table=groups[(board['source'],margin,batch,pct)]
                if board['board'] in table:continue
                empty={m:[(seed,0,0,float('nan') if m=='cluster_score' else 0.) for seed,_,_,_ in data] for m,data in template.items()}
                table[board['board']]={'pairs':0,'flips':0,'methods':empty}
    return groups


def summarize(root):
    rows=[]; contrasts=[]; boards=[]
    rng=np.random.default_rng(20261206)
    for phase in ('main','external','sensitivity'):
        for key, entry in sorted(load_results(root,phase).items()):
            source,margin,batch,budget=key
            names=sorted(entry)
            board_list=[entry[k] for k in names]
            flips=np.array([v['flips'] for v in board_list])
            pairs=np.array([v['pairs'] for v in board_list])
            methods=list(board_list[0]['methods'])
            assert all(sorted(v['methods'])==sorted(methods) for v in board_list)
            arr={}
            for method in methods:
                val=np.array([sorted(v['methods'][method]) for v in board_list])
                assert np.all(val[:,:,0]==np.arange(val.shape[1])[None,:])
                arr[method]=val[:,:,1].mean(1)
                seed=val[:,:,1].sum(0)
                nr=int(flips.sum())
                obs=dict(phase=phase,source=source,margin_pp=margin/10,batch_pct=batch,budget_pct=budget,method=method,boards=len(names),eligible_boards=int((pairs>0).sum()),boards_with_flips=int((flips>0).sum()),pairs=int(pairs.sum()),true_flips=nr,seeds=len(seed))
                recall=100*seed.mean()/nr if nr else ''
                cost=100*val[:,:,3].sum(0).mean()/nr if nr and np.isfinite(val[:,:,3]).all() else ''
                rows.append(dict(**obs,confirmed=seed.mean(),confirmed_seed_sd=seed.std(ddof=1),recall_pct=recall,decided=val[:,:,2].sum(0).mean(),flip_mean_first_pct=cost))
                if phase!='sensitivity' and budget==50:
                    for j,n in enumerate(names):
                        boards.append(dict(phase=phase,source=source,board=n,method=method,eligible=pairs[j],reversals=flips[j],confirmed=arr[method][j]))
            if budget!=50:continue
            bl=[m for m in methods if m in BASELINES]
            scope_list=[('benchmark_baselines',bl)]
            controls=[m for m in ('old_gap_width','frozen_width','adaptive_deficit') if m in methods]
            if controls:scope_list.append(('including_controls',bl+controls))
            for scope,bl in scope_list:
                contrast(scope,bl,phase,source,margin,batch,budget,methods,arr,flips,names,contrasts,rng)
    save(root/'performance.csv',rows)
    save(root/'paired-comparisons.csv',contrasts)
    save(root/'half-budget-by-board.csv',boards)


def contrast(scope,bl,phase,source,margin,batch,budget,methods,arr,flips,names,contrasts,rng):
    strongest=max(bl,key=lambda m:arr[m].sum())
    tied=[m for m in bl if np.isclose(arr[m].sum(),arr[strongest].sum())]
    den=flips.sum()
    for candidate in PROPOSALS:
        if candidate not in arr:continue
        diff=arr[candidate]-arr[strongest]
        lo=hi=''
        if phase!='sensitivity' and len(names)>1 and (flips>0).sum()>=2:
            idx=rng.integers(len(names),size=(10000,len(names)))
            bden=flips[idx].sum(1)
            # Each bootstrap draw compares against its own strongest baseline.
            best=np.max(np.stack([arr[m][idx].sum(1) for m in bl]),axis=0)
            valid=bden>0
            delta=100*(arr[candidate][idx].sum(1)[valid]-best[valid])/bden[valid]
            lo,hi=np.quantile(delta,[.025,.975])
        contrasts.append(dict(phase=phase,source=source,reference_scope=scope,margin_pp=margin/10,batch_pct=batch,budget_pct=budget,candidate=candidate,strongest='|'.join(tied),baseline_confirmed=arr[strongest].sum(),candidate_confirmed=arr[candidate].sum(),true_flips=den,delta_pp=100*diff.sum()/den if den else '',board_ci_low=lo,board_ci_high=hi,positive_boards=int((diff>1e-9).sum()),negative_boards=int((diff< -1e-9).sum()),tied_boards=int((np.abs(diff)<=1e-9).sum())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path)
    summarize(p.parse_args().results)

