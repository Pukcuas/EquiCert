"""Reconstruct ratings without the selector code; bound simultaneous confirmations after unblinding."""
from collections import defaultdict
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE=Path(__file__).resolve().parent
source=HERE/"holdout-data"
raw=gzip.decompress((source/"draws.jsonl.gz").read_bytes())
sha=hashlib.sha256(raw).hexdigest()
assert sha==json.loads((source/"source.json").read_text())["raw_draws_sha256"]
ratings=defaultdict(list)
unique=set()
for line in raw.splitlines():
    row=json.loads(line)
    key=(row["model"],row["article"],row["system"],row["set"])
    assert key not in unique and len(row["scores"])==3
    unique.add(key)
    ratings[key[:3]].extend(row["scores"])
articles=sorted({k[1] for k in ratings});systems=sorted({k[2] for k in ratings})
n=len(articles);m=len(systems)
assert (n,m,len(unique),len(ratings))==(100,16,9600,4800)
assert all(len(xs)==6 and all(type(x)==int and 1<=x<=5 for x in xs) for xs in ratings.values())
with (HERE/"results/summ-eval-queries.csv").open() as f:
    trials=list(csv.DictReader(f))
report={"verified_runs":0,"verified_pair_decisions":0,"wrong_positive":0,"wrong_negative":0,"panels":{}}
threshold=n//100+1
for before,after in (("s46","s5"),("s5","s55")):
    name=f"summeval-{before}-{after}"
    score=lambda v,u,i: int(sum(ratings[v,i,u])>=24)
    old={u:sum(score(before,u,i) for i in articles) for u in systems}
    pairs=[(u,v) for u,v in itertools.permutations(systems,2) if old[v]-old[u]>=threshold]
    changes=np.array([[score(after,u,i)-score(after,v,i) for u,v in pairs] for i in articles],int)
    true=changes.sum(0)>=threshold
    for row in (r for r in trials if r["board"]==name):
        ix=np.array(row["order"].split(),int);k=len(ix)
        assert len(set(ix))==int(row["paid"])==math.ceil(n*int(row["budget"])/100)
        assert [articles[i] for i in ix]==json.loads(row["article_ids"]) and int(row["paid_ratings"])==k*m*6
        pos=changes[ix].sum(0)-(n-k)>=threshold
        neg=changes[ix].sum(0)+(n-k)<threshold
        assert int(pos.sum())==int(row["confirmed"]) and int((pos|neg).sum())==int(row["decided"])
        assert int(true.sum())==int(row["true_flips"]) and len(pairs)==int(row["eligible"])
        report["wrong_positive"]+=int((pos&~true).sum());report["wrong_negative"]+=int((neg&true).sum())
        report["verified_runs"]+=1;report["verified_pair_decisions"]+=len(pairs)
    residual=changes[:,true]+1
    targets=residual.shape[1]
    ceilings={}
    for k in (20,50,75,90):
        # The oracle is evaluated after all queued runs. It never proposes a blind policy.
        if 2*k-n<threshold:
            chosen=list(range(k))
            upper=0
            status="Analytic bound 2k-n below strict threshold"
        else:
            width=n+targets
            cost=np.r_[np.zeros(n),-np.ones(targets)]
            inequalities=np.c_[-residual.T,np.eye(targets)*(n+threshold)]
            incidence=np.r_[np.ones(n),np.zeros(targets)][None,:]
            solution=milp(cost,integrality=np.ones(width,int),bounds=Bounds(np.zeros(width),np.ones(width)),
                          constraints=[LinearConstraint(incidence,k,k),LinearConstraint(inequalities,-np.inf,0)],
                          options={"time_limit":30,"mip_rel_gap":0.0})
            assert solution.x is not None
            chosen=np.flatnonzero(solution.x[:n]>.5).tolist()
            upper=min(targets,math.floor(-solution.mip_dual_bound+1e-6))
            status=str(solution.message)
        assert len(chosen)==k
        feasible=int(((changes[chosen].sum(0)-(n-k))>=threshold).sum())
        assert feasible<=upper
        ceilings[str(k)]=dict(feasible=feasible,upper=upper,exact=feasible==upper,status=status,
                              witness_article_indices=chosen)
    report["panels"][name]={"eligible":len(pairs),"true_reversals":int(true.sum()),"oracle":ceilings}
assert report["verified_runs"]==216 and report["wrong_positive"]==report["wrong_negative"]==0
(HERE/"results/summ-eval-independent.json").write_text(json.dumps(report,indent=2)+"\n")
print(report["verified_runs"],[(k,[(b,v["feasible"],v["upper"]) for b,v in p["oracle"].items()]) for k,p in report["panels"].items()])

