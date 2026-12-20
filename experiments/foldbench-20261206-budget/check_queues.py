"""Replay all saved sets by summing per-pair endpoints; also report full-queue cost."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from experiment import HERE,OLD,audit,oldrun,development
from public_test import binary_arrays
from reuse import arrays_for

RESULTS=HERE/'results'


def maps(name):
    if name in ('main','development') or name.startswith('sensitivity'):
        return {b:(p,'old') for b,p in development()}
    if name=='nq':return {'nq301-all':(OLD/'external/nq301-all.npz','old')}
    if name.startswith(('reuse','gain-')):
        nm,tag=name.split('-')[-2:]
        return {'IFBench-panel-'+nm:(HERE/'external'/('reuse-'+nm+'.npz'),tag)}
    if name.startswith('external'):
        return {b:(HERE/'external'/(b+'.npz'),'binary') for b in ('mife-en','ifbench')}
    return {}


def get_arrays(path,scope,margin):
    if scope=='binary':return binary_arrays(path,margin)
    if scope=='old':
        with np.load(path) as f:return oldrun.board_arrays(f,margin,audit)
    return arrays_for(path,scope,margin)


def check_receipts(names=None, quick=False):
    totals=defaultdict(int);costs=[];reach=[];files=[]
    base=sorted(RESULTS.glob('*.queues.csv.gz'))
    for qpath in base:
        name=qpath.name.replace('.queues.csv.gz','')
        if names and name not in names:continue
        tab=maps(name)
        if not tab:continue # Decimal Alpaca is checked independently in its native unit.
        file=RESULTS/(name+'.csv.gz')
        keys=lambda row:(row['board'],row['seed'],row['method'],row['budget'])
        expected={keys(row):row for row in csv.DictReader(gzip.open(file,'rt'))}
        assert len(expected)>0
        files.append(name);previous=None
        margin={'sensitivity-m05':5,'sensitivity-m20':20}.get(name,10)
        checked=set()
        with gzip.open(qpath,'rt') as fp:
            for row in csv.DictReader(fp):
                board,seed,method,budget=keys(row)
                if quick and (seed!='0' or budget!='50' or method not in ('focus_forecast','no_direction')):continue
                if board!=previous:
                    arc,y=get_arrays(*tab[board],margin)
                    low0=arc.lo.sum(0,dtype='i8');high0=arc.hi.sum(0,dtype='i8')
                    gain=y-arc.lo;cut=arc.hi-y;is_flip=y.sum(0,dtype='i8')>0
                    previous=board
                    if name in ('main','nq','external','reuse-A-anonymous','reuse-A-single','reuse-A-cross','reuse-B-anonymous','reuse-B-single','reuse-B-cross','reuse-C-anonymous','reuse-C-single','reuse-C-cross') and len(arc.left):
                        reachable=(np.sort(gain[:,is_flip],axis=0)[::-1].cumsum(0,dtype='i8')+low0[is_flip])>0
                        stops=np.where(low0[is_flip]>0,0,1+np.argmax(reachable,axis=0))
                        reach.append([name,board,len(y),len(arc.left),int(is_flip.sum()),int(stops.sum()),*[int((stops<=oldrun.budget(len(y),b)).sum()) for b in (10,20,50,75,100)]])
                ids=np.fromstring(row['order'],dtype='i4',sep=' ')
                ref=expected[keys(row)];k=int(ref['paid'])
                assert len(ids)==k==len(set(ids)) and min(ids)>=0 and max(ids)<len(y)
                # Reconstruct by directly mixing reviewed real outcomes with
                # unrevealed envelopes. This path does not use the selector,
                # its update state, or the producer's stopping routine.
                mask=np.zeros(len(y),bool);mask[ids]=True
                low=y[mask].sum(0,dtype='i8')+arc.lo[~mask].sum(0,dtype='i8')
                high=y[mask].sum(0,dtype='i8')+arc.hi[~mask].sum(0,dtype='i8')
                pos=low>0;neg=high<=0
                assert int(pos.sum())==int(ref['confirmed']) and int((pos|neg).sum())==int(ref['decided'])
                assert not np.any(pos & ~is_flip) and not np.any(neg & is_flip)
                assert int(ref['flips'])==int(is_flip.sum())
                checked.add(keys(row));totals['sets']+=1;totals['pair_decisions']+=len(is_flip)
                if budget=='100' and method!='cluster_score':
                    curve=low0[is_flip]+np.cumsum(gain[ids][:,is_flip],axis=0,dtype='i8')
                    stop=np.where(low0[is_flip]>0,0,1+np.argmax(curve>0,axis=0))
                    assert np.all(curve[-1]>0)
                    costs.append([name,board,int(seed),method,len(y),len(stop),int(stop.sum()),float(stop.sum()/len(y))])
        want={k for k,v in expected.items() if int(v['pairs']) and (not quick or (k[1]=='0' and k[3]=='50' and k[2] in ('focus_forecast','no_direction')))}
        assert checked==want,(name,len(checked),len(want))
    if not quick:
        with gzip.open(RESULTS/'first-confirmation-costs.csv.gz','wt',newline='') as f:
            w=csv.writer(f);w.writerow(['run','board','seed','method','n','flips','sum_rows','sum_fractions']);w.writerows(costs)
        with (RESULTS/'reach.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['run','board','n','eligible','flips','sum_oracle_individual_cost','B10','B20','B50','B75','B100']);w.writerows(reach)
    return {'files':files,**totals,'false_certificates':0,'scope':'integer-score panels; decimal AlpacaEval independently checked by native-bound replay in public_test.py'}


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--quick',action='store_true');ap.add_argument('--only',nargs='*');ap.add_argument('--out',type=Path)
    a=ap.parse_args();r=check_receipts(a.only,a.quick);print(json.dumps(r))
    if a.out:a.out.write_text(json.dumps(r,indent=2)+'\n')
