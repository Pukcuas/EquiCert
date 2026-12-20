"""Clairvoyant shared-budget ceilings; oracle queries are never used to select real reviews."""
import argparse
import csv
import gzip
import json
import math
import time
from pathlib import Path
import numpy as np
import highspy
from experiment import HERE, OLD, audit, oldrun, development
from public_test import binary_arrays


def ceiling(arc,true,seed_order,seconds):
    n=len(true);k=oldrun.budget(n,50)
    flips=np.flatnonzero(true.sum(0)>0)
    base=arc.lo.sum(0)[flips]
    start=int((base>0).sum())
    demand=1-base
    gains=(true-arc.lo)[:,flips]
    possible=(demand>0)&(np.sort(gains,axis=0)[-k:].sum(0)>=demand)
    counts=int(possible.sum());upper=start+counts
    if not counts:return upper,upper,upper,np.arange(k),'trivial'
    d=demand[possible];g=np.minimum(gains[:,possible],d)
    patterns,inv,cap=np.unique(g,axis=0,return_inverse=True,return_counts=True)
    inv=inv.ravel();v=len(cap);nvar=v+counts;idx=np.arange(nvar,dtype='i4')
    # One integer x for how many questions with each identical gain vector to
    # buy, one binary z for each reachable flip. The objective is sum(z).
    solver=highspy.Highs();solver.silent()
    for key,value in [('threads',1),('time_limit',seconds),('mip_rel_gap',0.),('random_seed',0)]:
        solver.setOptionValue(key,value)
    solver.addVars(nvar,np.zeros(nvar),np.r_[cap,np.ones(counts)])
    solver.changeColsIntegrality(nvar,idx,np.ones(nvar,dtype='u1'))
    solver.changeColsCost(nvar,idx,np.r_[np.zeros(v),np.ones(counts)])
    solver.setMaximize()
    solver.addRow(k,k,v,idx[:v],np.ones(v))
    for j in range(counts):
        ii=np.flatnonzero(patterns[:,j])
        solver.addRow(0,highspy.kHighsInf,len(ii)+1,np.r_[ii,v+j].astype('i4'),np.r_[patterns[ii,j],-d[j]].astype(float))
    # A constructive starting solution from a truth-informed backwards removal
    # and the actual blind selector. All incumbents must be replayable.
    opts=[np.asarray(seed_order[:k],int)]
    rm=np.ones(n,bool);miss=np.zeros(counts,float)
    for _ in range(n-k):
        weight=np.exp(-np.minimum(50,miss/np.maximum(d*.07,1)))
        lost=(g/np.maximum(d,1))@weight
        drop=np.flatnonzero(rm)[np.argmin(lost[rm])]
        rm[drop]=False;miss+=g[drop]
    opts.append(np.flatnonzero(rm))
    winner=max(opts,key=lambda ids:int((g[ids].sum(0)>=d).sum()))
    best=int((g[winner].sum(0)>=d).sum())
    if best==counts:return upper,upper,upper,winner,'constructive'
    init=np.r_[np.bincount(inv[winner],minlength=v),(g[winner].sum(0)>=d).astype(int)]
    solver.setSolution(nvar,idx,init.astype(float));solver.run()
    sol=solver.getSolution();status=solver.modelStatusToString(solver.getModelStatus())
    if sol.value_valid:
        sol_counts=np.rint(sol.col_value[:v]).astype(int)
        ids=np.concatenate([np.flatnonzero(inv==i)[:c] for i,c in enumerate(sol_counts) if c])
        if len(ids)==k:
            score=int((g[ids].sum(0)>=d).sum())
            if score>best:best=score;winner=ids
    bound=solver.getInfo().mip_dual_bound
    ub=min(counts,math.floor(bound+1e-5)) if math.isfinite(bound) else counts
    assert 0<=best<=ub<=counts
    direct=oldrun.evaluate_subset(arc,true,winner)[0]
    assert direct==start+best
    return upper,direct,start+ub,winner,status


def main(external_only,seconds):
    items=[('ifbench',HERE/'external/ifbench.npz'),('mife-en',HERE/'external/mife-en.npz')] if external_only else development()+[('nq301-all',OLD/'external/nq301-all.npz')]
    name='public' if external_only else 'development'
    with (HERE/'results'/('shared-oracle-'+name+'.csv')).open('w',newline='') as fp:
        wr=csv.writer(fp);wr.writerow(['board','n','flips','individual_ceiling','shared_feasible','shared_upper','status','elapsed','chosen_rows'])
        for board,path in items:
            if external_only:arc,true=binary_arrays(path,10)
            else:
                with np.load(path) as f:arc,true=oldrun.board_arrays(f,10,audit)
            from selection import select
            from policies import Review
            order=select(arc,Review(true),audit.priority(board,0,len(true)),oldrun.budget(len(true),50),'focus_forecast')
            before=time.monotonic();max_pair,lb,ub,ids,status=ceiling(arc,true,order,seconds)
            wr.writerow([board,len(true),int((true.sum(0)>0).sum()),max_pair,lb,ub,status,round(time.monotonic()-before,3),' '.join(map(str,ids))]);fp.flush()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--public',action='store_true');ap.add_argument('--seconds',type=float,default=12);args=ap.parse_args();main(args.public,args.seconds)
