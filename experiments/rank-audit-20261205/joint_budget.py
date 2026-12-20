"""Joint lower-bound certificates: minimum cost for all true reversals and maximum under budget."""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from audit import board_pairs,bounds,write_csv

def solve(gain,need,cost,budget=None,quotas=None):
    gain=np.asarray(gain,dtype=np.int64);need=np.array(need,dtype=np.int64)
    cost=np.array(cost,dtype=np.int64);n,p=gain.shape
    if p==0:return dict(status="exact",value=0,integer_bound=0,cost=0,selected=[],confirmed=[],slack=[])
    active=np.flatnonzero(gain.any(1))
    assert np.all(cost[active]>0)
    vectors,inv,counts=np.unique(np.column_stack([cost[active],gain[active]]),axis=0,return_inverse=True,return_counts=True)
    c=vectors[:,0];g=vectors[:,1:].T.copy()
    divisor=np.maximum(1,np.gcd.reduce(g,axis=1))
    g//=divisor[:,None];required=(need+divisor-1)//divisor
    q=len(c); k=0 if budget is None else p
    maxvals=np.r_[counts,np.ones(k,int)]
    rows=[];lower=[];upper=[]
    if budget is None:
        rows.extend(g);lower.extend(required);upper.extend([np.inf]*p);objective=c
    else:
        rows.extend(np.column_stack([g,-np.diag(required)]));lower.extend([0]*p);upper.extend([np.inf]*p)
        rows.append(np.r_[c,np.zeros(k)]);lower.append(-np.inf);upper.append(budget)
        if quotas:
            for cc,limit in quotas.items():
                rows.append(np.r_[np.asarray(c==cc,int),np.zeros(k)])
                lower.append(-np.inf);upper.append(limit)
        objective=np.r_[np.zeros(q),-np.ones(k)]
    result=milp(np.asarray(objective,float),integrality=np.ones(q+k),
        bounds=Bounds(np.zeros(q+k),maxvals),constraints=LinearConstraint(rows,lower,upper),
        options={"mip_rel_gap":0.,"time_limit":30.})
    if result.x is None:
        # Both tasks have an explicit feasible fallback if the solver times out.
        x=counts if budget is None else np.zeros(q,int)
    else:
        x=np.rint(result.x[:q]).astype(int)
        assert np.allclose(result.x[:q],x,atol=1e-5) and np.all((0<=x)&(x<=counts))
    selected=sorted(int(ix) for i,how_many in enumerate(x) if how_many for ix in active[inv==i][:how_many])
    paid=int(cost[selected].sum());slack=gain[selected].sum(0)-need
    confirmed=np.flatnonzero(slack>=0).tolist()
    if budget is None:
        assert len(confirmed)==p;value=paid
    else:
        assert paid<=budget
        if quotas:assert all(int(np.sum(cost[selected]==cc))<=quota for cc,quota in quotas.items())
        value=len(confirmed)
    dual=getattr(result,"mip_dual_bound",None)
    bound=None if dual is None or not np.isfinite(dual) else (math.ceil(dual-1e-6) if budget is None else math.floor(-dual+1e-6))
    exact=bound==value
    if result.success:assert exact,(result.message,value,dual)
    return dict(status="exact" if exact else "bounded",value=value,integer_bound=bound,cost=paid,
                selected=selected,confirmed=confirmed,slack=slack.astype(int).tolist(),solver_status=int(result.status))

def small():
    rng=np.random.default_rng(508);checks=0
    for _ in range(24):
        n,p=7,3;g=rng.integers(0,3,size=(n,p));c=rng.integers(1,4,size=n)
        need=np.maximum(1,g.sum(0)-rng.integers(0,4,size=p));lim=7;quotas={1:2,2:2,3:1}
        if np.any(need>g.sum(0)):continue
        masks=np.array(list(itertools.product([0,1],repeat=n)))
        ok=masks@(g);paid=masks@c;valid=(paid<=lim)
        vq=valid.copy()
        for k,v in quotas.items(): vq&=masks[:,c==k].sum(1)<=v
        expected=[int(paid[(ok>=need).all(1)].min()),int((ok[valid]>=need).sum(1).max()),int((ok[vq]>=need).sum(1).max())]
        for kwargs,v in zip(({},dict(budget=lim),dict(budget=lim,quotas=quotas)),expected):
            sol=solve(g,need,c,**kwargs);assert sol["status"]=="exact" and sol["value"]==v;checks+=1
    return checks

def main(root,prior):
    out=root/"results";rows=[];archive={};checks=small()
    def block(name,g,need,cost,budget,names,quotas=None,indices=None):
        key=name
        cases={"min_all":solve(g,need,cost),"max_at_10":solve(g,need,cost,budget)}
        if quotas:cases["max_at_10_fixed_quotas"]=solve(g,need,cost,budget,quotas)
        archive[key]=dict(targets=names,solutions=cases)
        for label,v in cases.items():
            if indices is not None:
                v["selected_source_rows"]=[int(indices[i]) for i in v["selected"]]
            rows.append(dict(board=key,operation=label,events=len(names),budget=budget,total_cost=int(sum(cost)),
                       value=v["value"],integer_bound=v["integer_bound"],status=v["status"],paid=v["cost"]))
    rootsets=[("nq301",root/"prepared/nq301.npz"),("evouna-nq",root/"prepared/evouna-nq.npz"),
              ("evouna-tq",root/"prepared/evouna-tq.npz"),
              ("published-table-evouna-nq",root/"robustness/substring-known/prepared/evouna-nq.npz")]
    for kind in ("mmlu-filter","mmlu-repair"):
        f=root/"robustness/redux-release/prepared"/(kind+".npz")
        rootsets.append((kind,f if f.exists() else root/"prepared"/(kind+".npz")))
    for name,path in rootsets:
        d=dict(np.load(path));kind=path.stem
        group=[(name,np.arange(len(d["keep"])))]
        if kind.startswith("mmlu-"):
            group.extend(("subject-"+kind+"-"+s,np.flatnonzero(d["subject"]==s)) for s in np.unique(d["subject"]))
        for panel,idx in group:
            old=d["old"][idx];new=d["new"][idx];keep=d["keep"][idx];n=len(idx)
            a,b=board_pairs(old,10);s=(1000*(new[:,a]-new[:,b])-10)*keep[:,None]
            flip=np.flatnonzero(s.sum(0)>0);a=a[flip];b=b[flip]
            _,lo,_=bounds(kind,old,d["groups"][idx],a,b,10)
            g=s[:,flip]-lo;need=1-lo.sum(0)
            names=[[str(d["names"][x]),str(d["names"][y])] for x,y in zip(a,b)]
            if names or not panel.startswith("subject-"):
                block(panel,g,need,np.ones(n,int),math.ceil(n*.1),names,indices=idx)
        print(name,"joint cases finished",flush=True)
    sys.path.insert(0,str(prior.resolve()))
    from evaluate_panel import COHORTS,NamedPairs,decisions,strata
    for cohort in COHORTS:
        with np.load(prior/"prepared"/(cohort+".npz")) as data:
            pairs=NamedPairs(data);labels=data["edits"].tolist()
        for ed,rule in enumerate(labels,1):
            cost,d,pos,neg,_=pairs.revision(ed)
            sign=-decisions(pairs.old,pairs.old,pairs.n)
            end=pairs.old+d.sum(0)
            js=np.flatnonzero((sign!=0)&(decisions(end,end,pairs.n)==sign))
            opp=np.where(sign[js][None,:]==1,neg[:,js],pos[:,js])
            lo=sign[js]*pairs.old[js]-opp.sum(0)
            g=d[:,js]*sign[js][None,:]+opp
            need=pairs.n[js]//100+1-lo
            strata_q={int(cost[ix[0]]):int(k) for ix,k in strata(cost,None,10)}
            budget=sum(cc*k for cc,k in strata_q.items())
            names=[list(pairs.names[j]) if sign[j]==1 else list(reversed(pairs.names[j])) for j in js]
            block("previous-"+cohort+"-"+rule,g,need,cost,budget,names,strata_q)
    write_csv(out/"joint-optima.csv",rows)
    (out/"joint-certificates.json").write_text(json.dumps(dict(exhaustive_cases=checks,boards=archive),separators=(",",":"))+"\n")
    print("integer solutions",len(rows),"validated as exact",sum(v["status"]=="exact" for v in rows),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("previous_training",type=Path)
    a=p.parse_args();main(a.root,a.previous_training)
