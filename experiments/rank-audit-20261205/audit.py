"""Deterministic revision certificates and blind selection on a finite leaderboard."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import numpy as np

SCALE=1000
MARGINS=(10,0,5,20)
BUDGETS=(0,10,20,40,60,80,100)
SEEDS=32

def write_csv(path,rows):
    if not rows: return
    with path.open("wb") as binary:
        output=gzip.GzipFile(filename="",fileobj=binary,mode="wb",mtime=0) if path.suffix==".gz" else binary
        with io.TextIOWrapper(output,encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader();w.writerows(rows)

def board_pairs(old,margin):
    n,m=old.shape
    totals=old.sum(0)
    left,right=np.triu_indices(m,1)
    delta=totals[left]-totals[right]
    use=np.abs(delta)*SCALE>n*margin
    return np.where(delta<0,left,right)[use],np.where(delta<0,right,left)[use]

def bounds(kind,old,groups,a,b,margin):
    d=(old[:,a]-old[:,b]).astype(np.int32)
    past=d*SCALE-margin
    if kind=="mmlu-filter":
        return past,np.minimum(0,past),np.maximum(0,past)
    same=groups[:,a]==groups[:,b]
    if kind.startswith("evouna"):
        same=np.zeros_like(same)
    lo=np.where(same,-margin,-SCALE-margin).astype(np.int32)
    hi=np.where(same,0 if kind=="mmlu-repair" else -margin,SCALE-margin).astype(np.int32)
    return past,lo,hi

def first_cost(L,gains):
    if L>0: return 0
    values=np.sort(gains)[::-1].cumsum(dtype=np.int64)
    at=int(np.searchsorted(values,-L,side="right"))
    return at+1 if at<len(values) else -1

def old_inputs(kind,data,pred,margin):
    a,b=board_pairs(data["old"],margin)
    past,lo,hi=bounds(kind,data["old"],data["groups"],a,b,margin)
    estimated=np.clip(SCALE*(pred[:,a]-pred[:,b])-margin,lo,hi)
    width=hi-lo
    weights=(hi.sum(0)>0)/np.maximum(1,-lo.sum(0))
    diversity=((data["groups"][:,a]!=data["groups"][:,b]).astype(float)+
               (data["old"][:,a]!=data["old"][:,b]))/2
    moves={"uniform":np.zeros_like(past,dtype=np.int8),"width":width,"old_disagreement":diversity,
           "old_gain":past-lo,"learned_gain":estimated-lo,"change_hunt":np.maximum(0,estimated-past)}
    return a,b,past,lo,hi,moves,weights

def rank(score,priority):
    return np.lexsort((priority,-score))

def adaptive(score,lo,hi,observed,priority):
    # observed(ids) is called only after ids have been selected.
    n=len(lo); step=max(1,math.ceil(n*.05))
    low=lo.sum(0,dtype=np.int64);high=hi.sum(0,dtype=np.int64)
    remaining=np.arange(n);parts=[]
    while remaining.size:
        active=(low<=0)&(high>0)
        if not active.any():
            parts.append(remaining[np.argsort(priority[remaining])]);break
        weights=active/np.maximum(1,-low)
        values=score[remaining]@weights
        order=rank(values,priority[remaining])
        ids=remaining[order[:step]]
        parts.append(ids)
        s=observed(ids)
        low+=(s-lo[ids]).sum(0);high+=(s-hi[ids]).sum(0)
        remaining=remaining[order[step:]]
    return np.concatenate(parts)

def seed_id(tag):
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4],"little")

def run_one(kind,board,data,pred,margin,res,queues):
    n=len(data["old"]); names=data["names"]; M=len(names)
    a,b,past,lo,hi,moves,weights=old_inputs(kind,data,pred,margin)
    if len(a)==0:
        res["panels"].append(dict(board=board,kind=kind,margin=margin/10,old_n=n,retained=int(data["keep"].sum()),
                 models=M,old_eligible=0,reversals=0,old_possible=0))
        return
    s=(SCALE*(data["new"][:,a]-data["new"][:,b]).astype(np.int32)-margin)*data["keep"][:,None]
    assert np.all((lo<=s)&(s<=hi))
    L=lo.sum(0); U=hi.sum(0)
    true=s.sum(0)>0; flips=np.flatnonzero(true)
    past_total=past.sum(0)
    static={k:v@weights for k,v in moves.items()}
    if not board.startswith("subject-"):
        for i in range(M):
            res["endpoints"].append(dict(board=board,margin=margin/10,system=names[i],
                old_correct=int(data["old"][:,i].sum()),old_total=n,
                new_correct=int(data["new"][data["keep"],i].sum()),new_total=int(data["keep"].sum())))
    res["panels"].append(dict(board=board,kind=kind,margin=margin/10,old_n=n,retained=int(data["keep"].sum()),
                             models=M,old_eligible=len(a),reversals=len(flips),old_possible=int((U>0).sum())))
    min_past=[];min_real=[]
    for j in range(len(a)):
        optimistic=first_cost(L[j],hi[:,j]-lo[:,j])
        oracle=first_cost(L[j],s[:,j]-lo[:,j])
        assert (oracle>=0)==true[j] and (optimistic>=0)==(U[j]>0)
        assert oracle<0 or optimistic<=oracle
        min_past.append(optimistic);min_real.append(oracle)
        res["bounds"].append(dict(board=board,margin=margin/10,challenger=names[a[j]],leader=names[b[j]],n=n,
            new_n=int(data["keep"].sum()),old_diff=int((data["old"][:,a[j]]-data["old"][:,b[j]]).sum()),
            new_diff=int((data["new"][:,a[j]]-data["new"][:,b[j]])[data["keep"]].sum()),
            free_lower=int(L[j]),free_upper=int(U[j]),old_min=optimistic,oracle_min=oracle,flip=int(true[j])))
    tag=seed_id(board)
    indices={p:min(n,math.ceil(p*n/100)) for p in BUDGETS}
    # The same old-only shortlist and priorities are used at all margins.
    for seed in range(SEEDS):
        priority=np.random.default_rng([20261205,tag,seed]).permutation(n)
        orders={k:rank(v,priority) for k,v in static.items()}
        if margin==10:
            for base in ("width","old_gain","learned_gain"):
                orders["adaptive_"+base]=adaptive(moves[base],lo,hi,lambda ids:s[ids],priority)
        for method,order in orders.items():
            if margin==10 and not board.startswith("subject-"):
                queues[f"{board}__{method}__{seed}"]=order.astype(np.int16)
            lower=np.cumsum(s[order]-lo[order],axis=0,dtype=np.int32)+L
            changed=np.cumsum((s-past)[order],axis=0,dtype=np.int32)
            assert np.all(lower[-1]==s.sum(0))
            assert np.array_equal(lower[-1]>0,true)
            assert (len(flips)==len(a) or not (lower[:,~true]>0).any())
            cost=np.cumsum(data["cost"][order],dtype=np.int64)
            for j in flips:
                k=int(np.searchsorted(lower[:,j],0,side="right"))+1
                assert min_real[j]<=k<=n
                res["events"].append(dict(board=board,margin=margin/10,method=method,seed=seed,mode="shared",
                    challenger=names[a[j]],leader=names[b[j]],first=k,n=n,cost=int(cost[k-1]),
                    total_cost=int(cost[-1]),oracle=min_real[j],old_min=min_past[j]))
            for pct,k in indices.items():
                ref=(L if not k else lower[k-1])>0
                provisional=past_total+(changed[k-1] if k else 0)>0
                row=(int(ref.sum()),int((provisional&true).sum()),int((provisional&~true).sum()),int(cost[k-1]) if k else 0)
                key=(board,margin/10,method,pct)
                if key not in res["curves"]:res["curves"][key]=np.zeros(4,dtype=np.int64)
                res["curves"][key]+=row
        if margin==10:
            for j in flips:
                for method in ("uniform","width","old_disagreement","old_gain","learned_gain","change_hunt"):
                    order=rank(moves[method][:,j],priority)
                    lower=L[j]+np.cumsum(s[order,j]-lo[order,j],dtype=np.int64)
                    k=int(np.searchsorted(lower,0,side="right"))+1
                    assert min_real[j]<=k<=n
                    res["events"].append(dict(board=board,margin=margin/10,method=method,seed=seed,mode="named",
                        challenger=names[a[j]],leader=names[b[j]],first=k,n=n,cost=int(data["cost"][order[:k]].sum()),
                        total_cost=int(data["cost"].sum()),oracle=min_real[j],old_min=min_past[j]))

def audit(prepared,training,out,only=None):
    out.mkdir(parents=True,exist_ok=True)
    res=dict(events=[],bounds=[],panels=[],endpoints=[],curves={});queues={}
    for p in sorted(prepared.glob("*.npz")):
        name=p.stem
        if only and name!=only:continue
        data=dict(np.load(p));pred=np.load(training/(name+"-p.npy"))
        for margin in MARGINS:
            run_one(name,name,data,pred,margin,res,queues)
        if name.startswith("mmlu-"):
            for subject in np.unique(data["subject"]):
                keep=data["subject"]==subject
                sub={k:(v if k=="names" else v[keep]) for k,v in data.items()}
                for margin in MARGINS:
                    run_one(name,"subject-"+name+"-"+subject,sub,pred[keep],margin,res,queues)
        print(name,len(data["old"]),"finished",flush=True)
    for key in ("bounds","events","endpoints","panels"):
        write_csv(out/(key+".csv.gz"),res[key])
    curves=[]
    for (board,m,method,pct),x in res["curves"].items():
        row=dict(board=board,margin=m,method=method,budget=pct)
        row.update(zip(("mean_certified","mean_provisional_true","mean_provisional_false","mean_cost"),x/SEEDS))
        curves.append(row)
    write_csv(out/"curves.csv.gz",curves)
    np.savez_compressed(out/"queues.npz",**queues)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared",type=Path);p.add_argument("training",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--only")
    a=p.parse_args();audit(a.prepared,a.training,a.out,a.only)
