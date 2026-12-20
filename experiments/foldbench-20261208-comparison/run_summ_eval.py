"""First frozen cross-domain replay on independently collected judge-version changes."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from run_emnlp import select as select_emnlp
from run_published import HERE, certificate_inputs, measure
from sources.mrmr_eval.mrmr import MRMRPred_MID_y, MRMRPred_MIQ_y

SOURCE=HERE/"holdout-data"
VERSIONS=("s46","s5","s55")


def load_panel():
    raw=gzip.decompress((SOURCE/"draws.jsonl.gz").read_bytes())
    digest=hashlib.sha256(raw).hexdigest()
    assert digest==json.loads((SOURCE/"source.json").read_text())["raw_draws_sha256"]
    archive={}
    systems,articles=set(),set()
    for line in raw.splitlines():
        row=json.loads(line)
        v,article,system,drawset=(row[k] for k in ("model","article","system","set"))
        assert v in VERSIONS and drawset in (1,2)
        uid=(v,article,system,drawset)
        assert uid not in archive
        archive[uid]=row["scores"]
        systems.add(system)
        articles.add(article)
    systems=sorted(systems)
    articles=sorted(articles)
    assert len(systems)==16
    matrices={v:[] for v in VERSIONS}
    kept,excluded=[],[]
    for article in articles:
        scores={v:[] for v in VERSIONS}
        valid=True
        for v in VERSIONS:
            for system in systems:
                sets=[archive.get((v,article,system,batch),[]) for batch in (1,2)]
                valid_set=all(len(part)==3 and all(type(x)==int and 1<=x<=5 for x in part) for part in sets)
                valid=valid and valid_set
                scores[v].append(int(sum(map(sum,sets))>=24) if valid_set else 0)
        if valid:
            kept.append(article)
            for v in VERSIONS:
                matrices[v].append(scores[v])
        else:
            excluded.append(article)
    assert kept
    return {v:np.array(matrix,int) for v,matrix in matrices.items()},np.array(kept),systems,excluded,digest


def run(archive):
    sys.path.insert(0,str(archive.resolve()))
    from common import make_fixed, audit
    from run_frontier import obtain
    protocol=json.loads((HERE/"summ-eval-holdout.json").read_text())
    for name,digest in protocol["frozen_code"].items():
        assert hashlib.sha256((archive/name).read_bytes()).hexdigest()==digest
    mats,articles,systems,excluded,digest=load_panel()
    n,m=len(articles),len(systems)
    groups=np.broadcast_to(np.arange(m),(n,m)).copy()
    report=dict(source_draws_hash=digest,versions=list(VERSIONS),article_count=n,systems=systems,
                excluded_articles=excluded,ratings_per_article=6*m,transitions={})
    results=[]
    for before,after in zip(VERSIONS,VERSIONS[1:]):
        tag=f"summeval-{before}-{after}"
        old,new=mats[before],mats[after]
        pub,y,grades,keep=make_fixed(old,new,groups,groups,np.zeros_like(old),np.ones_like(old),10)
        cert=certificate_inputs(old,groups,tag)
        a,b,lower,upper=cert
        delta=new[:,a]-new[:,b]
        assert (lower==-1).all() and (upper==1).all()
        flips=100*delta.sum(0)>n
        transition=dict(eligible=len(a),true_flips=int(flips.sum()),budgets={})
        for percent in protocol["budget_percent"]:
            k=math.ceil(n*percent/100)
            per_pair_best=np.sort(delta,axis=0)[-k:].sum(0)-(n-k)
            individual_ceiling=int((100*per_pair_best>n).sum())
            assert 0<=individual_ceiling<=int(flips.sum())
            if 100*(2*k-n)<=n:
                assert individual_ceiling==0
            budget_results=[]
            for seed in protocol["seeds"]:
                tie=audit.priority(tag,seed,n)
                for method in protocol["methods"]:
                    native=None
                    if method.startswith("mrmr_"):
                        cls=MRMRPred_MID_y if method=="mrmr_mid" else MRMRPred_MIQ_y
                        fit=cls().fit(old.T.astype(float),coreset_size=k,seed=seed)
                        ids=np.asarray(fit.get_coreset(),int)
                        native=fit.predict(new[ids].T.astype(float))
                    elif method.startswith("li_xiong_"):
                        ids=select_emnlp(old,k,seed,method.removeprefix("li_xiong_"))
                        native=new[ids].mean(0)
                    else:
                        ids=obtain(pub,y,grades,keep,tie,k,method,5,board=tag,seed=seed) if len(a) else np.argsort(tie)[:k]
                    assert len(ids)==len(set(ids))==k and min(ids)>=0 and max(ids)<n
                    score=measure(old,new,cert,ids,native)
                    # Recheck each stored result directly with an adversarial completion
                    # giving all uninspected comparisons -1 or +1, respectively.
                    observed=delta[ids].sum(0)
                    pos=100*(observed-(n-k))>n
                    neg=100*(observed+(n-k))<=n
                    assert int(pos.sum())==score["confirmed"]<=individual_ceiling
                    assert int((pos|neg).sum())==score["decided"]
                    budget_results.append(score["confirmed"])
                    results.append(dict(board=tag,method=method,budget=percent,seed=seed,n=n,systems=m,paid=k,
                                        paid_ratings=k*m*6,**score,
                                        native_l2=float(np.linalg.norm(native-new.mean(0))) if method.startswith("li_xiong_") else "",
                                        order=" ".join(map(str,ids)),article_ids=json.dumps(articles[ids].tolist())))
            transition["budgets"][str(percent)]=dict(paid_articles=k,paid_ratings=k*m*6,
                individual_upper=individual_ceiling,best_observed=max(budget_results),
                exact_joint=max(budget_results) if max(budget_results)==individual_ceiling else None)
        report["transitions"][tag]=transition
    with (HERE/"results/summ-eval-queries.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader();writer.writerows(results)
    report["rows"]=len(results)
    report["observed_false_certificates"]=sum(r["false_positive"]+r["false_negative"] for r in results)
    (HERE/"results/summ-eval-audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["transitions"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True)
    run(p.parse_args().archive)

