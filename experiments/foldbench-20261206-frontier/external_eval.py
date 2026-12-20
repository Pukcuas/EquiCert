"""Freeze public evidence first. Every acquisition function receives the same per-board bounds."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from common import HERE,make_fixed,oldrun
from run_frontier import run


def make_board(label,margin=10):
    task,contract=label.split('-')
    with np.load(HERE/'data'/(task+'.npz')) as f:
        v=dict(f)
    old=v['old'];groups=v['raw_group'];lower=np.zeros_like(old);upper=np.ones_like(old)
    if task.startswith('trec'):
        new=v[contract]
        if contract=='loosen':lower=old.copy()
    else:
        new=v['new'];lower=old.copy()
        if contract=='normalized':
            groups=v['norm_group']
            same=groups[:,:,None]==groups[:,None,:]
            inherited=(same & old[:,None,:].astype(bool)).any(axis=2)
            lower=inherited.astype('i1')
            upper[v['empty']]=0
            if task in ('babi3','babi15'):
                has_known_key=old.any(1)
                upper[has_known_key]=lower[has_known_key]
        else:
            assert contract=='opaque'
    return make_fixed(old,new,v['raw_group'],groups,lower,upper,margin)


NATURAL=['trec19-mean','trec19-min','trec19-max','trec19-loosen','trec20-loosen',
         'quac-opaque','quac-normalized','narrative-opaque','narrative-normalized']
ALL=NATURAL+[task+'-'+contract for task in ('babi3','babi15') for contract in ('opaque','normalized')]


def ceilings(boards,seconds):
    from ceiling import ceiling
    from common import audit,Ledger
    from frontier import select
    receipt=HERE/'results'/('oracle-'+'_'.join(boards)+'.csv')
    with receipt.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['board','n','eligible','flips','individual_upper','joint_feasible','joint_upper','status','order'])
        for name in boards:
            pub,y,grades,keep=make_board(name)
            k=oldrun.budget(len(y),50);tie=audit.priority(name,0,len(y))
            ids=select(pub,Ledger(y,grades,keep),tie,k,'pack_width') if y.shape[1] else np.arange(k)
            ind,lo,hi,witness,status=ceiling(pub.arc,y,ids,seconds)
            assert len(witness)==k==len(set(witness))
            assert lo==oldrun.evaluate_subset(pub.arc,y,witness)[0]
            writer.writerow([name,len(y),y.shape[1],int((y.sum(0)>0).sum()),ind,lo,hi,status,' '.join(map(str,witness))]);f.flush()


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('boards',nargs='+');arg.add_argument('--oracle',type=float,default=0)
    arg.add_argument('--margin',type=int,default=10);arg.add_argument('--seeds',type=int,default=3);arg.add_argument('--budgets',default='');arg.add_argument('--methods',default='');args=arg.parse_args()
    if args.boards==['all']:args.boards=ALL
    assert all(b in ALL for b in args.boards)
    if args.oracle:ceilings(args.boards,args.oracle)
    else:
        policy=json.loads((HERE/'method-freeze.json').read_text())
        methods=args.methods.split(',') if args.methods else policy['methods']
        budgets=[int(i) for i in args.budgets.split(',')] if args.budgets else policy['budgets']
        items=[(name,lambda margin,n=name:make_board(n,margin)) for name in args.boards]
        run(items,methods,budgets,args.seeds,'blind-'+'_'.join(args.boards)+'-m'+str(args.margin),margin=args.margin)
