"""Small portable sanity check and reproducible third-panel certification command."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from experiment import HERE, OLD, audit, oldrun, development
from policies import Review
from selection import select


def solver_check():
    import highspy
    from ceiling import ceiling
    refs={}
    for board,path in [('platinum-squad',dict(development())['platinum-squad']),('nq301-all',OLD/'external/nq301-all.npz')]:
        with np.load(path) as f:arc,truth=oldrun.board_arrays(f,10,audit)
        n=len(truth);k=oldrun.budget(n,50)
        order=select(arc,Review(truth),audit.priority(board,0,n),k,'focus_forecast')
        oracle,lb,ub,ids,stat=ceiling(arc,truth,order,30)
        assert len(set(ids))==k and oldrun.evaluate_subset(arc,truth,ids)[0]==lb
        assert lb==ub=={'platinum-squad':12,'nq301-all':2}[board]
        refs[board]={'individual':oracle,'attainable':lb,'upper':ub,'status':stat}
    return {'numpy':np.__version__,'highspy':highspy.Highs().version(),'benchmarks':refs}


def third_check():
    from gain import queue
    from reuse import arrays_for
    p=HERE/'external/reuse-C.npz';arc,y=arrays_for(p,'cross')
    rec=json.loads((HERE/'gain-freeze.json').read_text());m=rec['selected']
    assert hashlib.sha256((HERE/'gain.py').read_bytes()).hexdigest()==rec['sha256']['gain.py']
    with np.load(p) as f:
        l,h,labels=f['cross_l'],f['cross_u'],f['revised']
    tie=audit.priority('IFBench-panel-C',0,len(y))
    order=queue(arc,l,h,lambda ids:labels[ids].copy(),tie,m)
    with gzip.open(HERE/'results/gain-C-cross.queues.csv.gz','rt') as fp:
        saved=next(r for r in csv.DictReader(fp) if r['seed']=='0' and r['method']==m and r['budget']=='100')
    assert np.array_equal(order,np.fromstring(saved['order'],dtype=int,sep=' '))
    _,stop=oldrun.decisions(arc,y,order)
    return {'model_count':labels.shape[1],'n':len(y),'eligible':len(stop),'flips':int((y.sum(0)>0).sum()),'order_matches':True}


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--solver',action='store_true');a.add_argument('--third',action='store_true');k=a.parse_args()
    assert k.solver or k.third
    out={}
    if k.solver:out['solver']=solver_check()
    if k.third:out['heldout']=third_check()
    print(json.dumps(out,sort_keys=True))
