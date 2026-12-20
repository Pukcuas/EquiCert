"""Verify exact clairvoyant witnesses and the fractional AlpacaEval judgments."""
import csv
import gzip
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import numpy as np
from experiment import HERE,OLD,oldrun,audit,development
from public_test import binary_arrays

R=HERE/'results'


def verify_decimals():
    with np.load(HERE/'external/alpaca.npz') as f:
        old=np.array([[Fraction(v) for v in row] for row in f['old']],dtype=object)
        new=np.array([[Fraction(v) for v in row] for row in f['revised']],dtype=object)
    n,m=old.shape;tol=Fraction(n,100)
    totals=old.sum(0);new_totals=new.sum(0)
    pairs=[(i,j) for i in range(m) for j in range(m) if totals[j]-totals[i]>tol]
    outcomes={(i,j):new_totals[i]-new_totals[j]>tol for i,j in pairs}
    with gzip.open(R/'alpaca.csv.gz','rt') as f:
        expected={(r['seed'],r['method'],r['budget']):r for r in csv.DictReader(f)}
    cache={};nsets=0
    with gzip.open(R/'alpaca.queues.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            ids=tuple(sorted(map(int,row['order'].split())));assert len(set(ids))==len(ids)
            if ids not in cache:
                sums=new[list(ids)].sum(0);full=n-len(ids);positives=decided=0
                for i,j in pairs:
                    mid=sums[i]-sums[j]
                    if mid-full>tol:assert outcomes[i,j];positives+=1;decided+=1
                    elif mid+full<=tol:assert not outcomes[i,j];decided+=1
                cache[ids]=(positives,decided)
            exp=expected[(row['seed'],row['method'],row['budget'])]
            assert cache[ids]==(int(exp['confirmed']),int(exp['decided']))
            nsets+=1
    return {'sets':nsets,'eligible':len(pairs),'true_flips':sum(outcomes.values()),'pair_decisions':nsets*len(pairs),'native_exact_fraction':True,'false_certificates':0}


def verify_oracles():
    files=dict(development());files['nq301-all']=OLD/'external/nq301-all.npz'
    ref=json.loads((R/'platinum-drop-refinement.json').read_text())
    res={}
    with (R/'shared-oracle-final.csv').open('w',newline='') as dst:
        writer=None
        for suffix in ('development','public'):
            for row in csv.DictReader((R/('shared-oracle-'+suffix+'.csv')).open()):
                board=row['board']
                if board==ref['board']:
                    row.update(shared_feasible=ref['shared_feasible'],shared_upper=ref['shared_upper'],status=ref['status'],chosen_rows=' '.join(map(str,ref['ids'])),elapsed=round(ref['seconds'],3))
                if suffix=='development':
                    with np.load(files[board]) as dat:arc,y=oldrun.board_arrays(dat,10,audit)
                else:arc,y=binary_arrays(HERE/'external'/(board+'.npz'),10)
                ids=np.fromstring(row['chosen_rows'],sep=' ',dtype='i4');n=len(y)
                assert len(ids)==len(set(ids))==oldrun.budget(n,50) and min(ids)>=0 and max(ids)<n
                mask=np.zeros(n,bool);mask[ids]=1
                count=int((y[mask].sum(0)+arc.lo[~mask].sum(0)>0).sum())
                assert count==int(row['shared_feasible'])==int(row['shared_upper'])
                if writer is None:writer=csv.DictWriter(dst,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);group=board.split('-')[0]
                d=res.setdefault(group,[0,0,0]);d[0]+=int(row['flips']);d[1]+=int(row['individual_ceiling']);d[2]+=count
    return res


if __name__=='__main__':
    x={'alpaca':verify_decimals(),'exact_shared_half_budget':verify_oracles()}
    (R/'ceilings-and-decimals.json').write_text(json.dumps(x,indent=2)+'\n')
    print(json.dumps(x))
