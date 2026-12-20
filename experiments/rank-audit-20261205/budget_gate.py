"""One deployable budget screen for both the original candidate audits and human regrading."""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
from audit import SEEDS,old_inputs,rank,seed_id,write_csv

def possible_gain(capacity,groups,remaining,available,levels):
    limit=np.zeros(capacity.shape[1],dtype=np.int64)
    for group,k in zip(groups,remaining):
        if not k:continue
        idx=group[available[group]]
        left=np.full(capacity.shape[1],k,dtype=np.int32)
        for level in levels:
            taken=np.minimum(left,(capacity[idx]==level).sum(0))
            limit+=taken*level;left-=taken.astype(np.int32)
            if not left.any():break
    return limit

def one_queue(capacity,expected,need,cost,groups,quota,levels,priority,mode,reveal):
    n=len(capacity);available=np.ones(n,bool);left=quota.copy();rem=need.copy()
    total=capacity.sum(0);paid=0;stop=None;opened=[]
    for turn in range(1,11):
        alloc=np.ceil(quota*turn/10).astype(int)-(quota-left)
        if not np.any(alloc):continue
        active=(rem>0)&(total>=rem)
        if mode.startswith("gate_") and active.any():
            targets=np.flatnonzero(active)
            bound=possible_gain(capacity[:,targets],groups,left,available,levels)
            active[targets]&=bound>=rem[targets]
        if not active.any() and stop is None:stop=paid
        base=expected if mode.endswith("learned") else capacity
        if mode=="uniform" or not active.any():
            scores=np.zeros(n)
        else:
            scores=base[:,active]@(1.0/rem[active])
        picks=[]
        for group,k in zip(groups,alloc):
            if k:
                candidates=group[available[group]]
                picks.extend(candidates[rank(scores[candidates],priority[candidates])[:k]])
        idx=np.array(picks,dtype=int)
        assert len(idx)==alloc.sum() and available[idx].all()
        available[idx]=False;paid+=int(cost[idx].sum());left-=alloc;opened.extend(idx.tolist())
        rem-=reveal(idx).sum(0);total-=capacity[idx].sum(0)
    assert not left.any()
    return rem<=0,paid,stop if stop is not None else paid,np.array(opened,int)

def evaluate(out,log,name,capacity,expected,actual,need,cost,buckets,labels):
    true_all=actual.sum(0)>=need
    full=capacity.sum(0)>=need
    assert np.all(full[true_all]) and np.all((actual>=0)&(actual<=capacity))
    cap=capacity[:,full];exp=expected[:,full];truth=actual[:,full];required=need[full];is_true=true_all[full]
    levels=np.unique(cap);levels=levels[levels>0][::-1]
    for pct in (5,10,20):
        quota=np.array([math.ceil(len(g)*pct/100) for g in buckets]);budget=sum(int(cost[g[0]])*int(k) for g,k in zip(buckets,quota))
        before=possible_gain(cap,buckets,quota,np.ones(len(cost),bool),levels)>=required
        for seed in range(SEEDS):
            priority=np.random.default_rng([20261205,seed_id(name),seed]).permutation(len(cost))
            for mode in ("uniform","no_gate_width","gate_width","no_gate_learned","gate_learned"):
                if before.any():
                    found,paid,stop,order=one_queue(cap,exp,required,cost,buckets,quota,levels,priority,mode,lambda ix:truth[ix])
                    assert paid==budget and not(found&~is_true).any()
                    if pct==10 and seed==0 and mode=="gate_width":
                        log[name]=dict(opened=order.tolist(),confirmed=[labels[i] for i in np.flatnonzero(full)[found]])
                else:
                    found=np.zeros(int(full.sum()),bool);paid=budget;stop=0 if mode.startswith("gate_") else budget
                out.append(dict(board=name,budget_pct=pct,seed=seed,method=mode,spent=paid,
                    old_eligible=len(need),full_possible=int(full.sum()),old_budget_possible=int(before.sum()),
                    actual_reversals=int(is_true.sum()),potentially_confirmable_actual=int((is_true&before).sum()),
                    confirmed=int(found.sum()),could_stop_at=stop,old_proof_of_zero=int(not before.any())))

def restoration(prior):
    with np.load(prior/"prepared/train.npz") as z:
        state=z["state"];prom=z["promoted"]
        fit={}
        for ed,rule in enumerate(z["edits"].tolist(),1):
            m=state==ed;n=m.sum(1);total=m.sum();positive=(prom==ed)&m
            prior_p=(1+positive.sum())/(2+total)
            fit[ed]=dict(name=rule,overall=float(prior_p),groups={})
            for k in range(1,5):
                mask=m&(n[:,None]==k);count=int(mask.sum())
                fit[ed]["groups"][k]=(int(positive[mask].sum())+8*prior_p)/(count+8)
        return fit

def main(root,prior):
    out=[];orders={}
    sys.path.insert(0,str(prior.resolve()))
    from evaluate_panel import COHORTS,NamedPairs,decisions
    fitted=restoration(prior)
    for cohort in COHORTS:
        with np.load(prior/"prepared"/(cohort+".npz")) as z:
            p=NamedPairs(z);labels=z["edits"].tolist()
        for ed,rule in enumerate(labels,1):
            cost,d,pos,neg,_=p.revision(ed)
            sign=-decisions(p.old,p.old,p.n)
            js=np.flatnonzero(sign)
            opp=np.where(sign[js][None,:]==1,neg[:,js],pos[:,js])
            own=np.where(sign[js][None,:]==1,pos[:,js],neg[:,js])
            cap=own.astype(np.int8)+opp
            need=p.n[js]//100+1-(sign[js]*p.old[js]-opp.sum(0))
            actual=sign[js][None,:]*d[:,js]+opp
            num=(p.state==ed).sum(1)
            model=fitted[ed];prob=np.array([model["groups"].get(int(k),model["overall"]) for k in num])
            expected=own*prob[:,None]+opp*(1-prob[:,None])
            buckets=[np.flatnonzero(cost==c) for c in np.unique(cost[cost>0])]
            names=[list(p.names[j]) if sign[j]==1 else list(reversed(p.names[j])) for j in js]
            evaluate(out,orders,"previous-"+cohort+"-"+rule,cap,expected,actual,need,cost,buckets,names)
        print(cohort,"screened",flush=True)
    for name in ("evouna-nq","evouna-tq","nq301","mmlu-filter","mmlu-repair","published-table-evouna-nq"):
        settings=(root/"robustness/substring-known" if name.startswith("published") else
                  root/"robustness/redux-release" if name.startswith("mmlu") else root)
        kind="evouna-nq" if name.startswith("published") else name
        if not (settings/"prepared"/(kind+".npz")).exists():settings=root
        d=dict(np.load(settings/"prepared"/(kind+".npz")));pred=np.load(settings/"training"/(kind+"-p.npy"))
        groups=[(name,np.arange(len(pred)))]
        if kind.startswith("mmlu"):
            groups.extend(("subject-"+kind+"-"+s,np.flatnonzero(d["subject"]==s)) for s in np.unique(d["subject"]))
        for tag,ix in groups:
            data={k:(v if k=="names" else v[ix]) for k,v in d.items()}
            a,b,past,lo,hi,moves,_=old_inputs(kind,data,pred[ix],10)
            if not len(a):continue
            actual=(1000*(data["new"][:,a]-data["new"][:,b])-10)*data["keep"][:,None]-lo
            need=1-lo.sum(0);cost=np.ones(len(ix),int)
            evaluate(out,orders,tag,hi-lo,moves["learned_gain"],actual,need,cost,[np.arange(len(ix))],
                     [[str(data["names"][x]),str(data["names"][y])] for x,y in zip(a,b)])
        print(name,"screened",flush=True)
    write_csv(root/"results/budget-gate.csv.gz",out)
    (root/"results/budget-gate-sample-orders.json").write_text(json.dumps(orders,separators=(",",":"))+"\n")
    (root/"training/restoration-rates.json").write_text(json.dumps(fitted,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("previous_training",type=Path)
    a=p.parse_args();main(a.root,a.previous_training)
