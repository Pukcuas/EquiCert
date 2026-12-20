"""Isolate ordinary old-correctness disagreement; calculate held-out sensitivity without reselecting pairs."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
import numpy as np
from audit import SEEDS,old_inputs,rank,seed_id,write_csv
from decision_checks import risk_stops

def run(root):
    boards=[]
    for tag in ("mmlu-filter","mmlu-repair","nq301"):
        loc=root if tag=="nq301" else root/"robustness/redux-release"
        data=dict(np.load(loc/"prepared"/(tag+".npz")));p=np.load(loc/"training"/(tag+"-p.npy"))
        if tag=="nq301":boards.append((tag,tag,data,p));continue
        for sub in np.unique(data["subject"]):
            ids=data["subject"]==sub
            d={k:(v if k=="names" else v[ids]) for k,v in data.items()}
            boards.append(("subject-"+tag+"-"+sub,tag,d,p[ids]))
    for f in sorted((root/"platinum/prepared").glob("*.npz")):
        boards.append((f.stem,"mmlu-filter",dict(np.load(f)),np.load(f.with_name(f.stem+"-p.npy"))))
    events=[];rstats=[];deletes=[]
    for tag,kind,d,pred in boards:
        a,b,past,lo,hi,moves,w=old_inputs(kind,d,pred,10)
        if not len(a):continue
        s=(1000*(d["new"][:,a]-d["new"][:,b])-10)*d["keep"][:,None]
        n=len(s);actual=s.sum(0)>0;indices=np.flatnonzero(actual)
        bits=d["old"][:,a]!=d["old"][:,b];text=d["groups"][:,a]!=d["groups"][:,b]
        rate=d["old"].mean(1)
        scores={"old_accuracy_variance":rate*(1-rate),"weighted_old_bits":bits@w,"weighted_text":text@w,
                "width":moves["width"]@w,"uniform":np.zeros(n)}
        for seed in range(SEEDS):
            priority=np.random.default_rng([20261205,seed_id(tag),seed]).permutation(n)
            if tag.startswith("platinum"):
                r=risk_stops(past,lo,hi,s,rank(scores["uniform"],priority))
                rstats.append(dict(board=tag,seed=seed,events=actual.sum(),false_ever=int(((r>0)&~actual).sum()),
                         sum_true_review_fractions=float(r[actual].sum()/n),n=n))
            for method,score in scores.items():
                if not len(indices):continue
                ix=rank(score,priority);tight=lo.sum(0)+np.cumsum((s-lo)[ix],axis=0)
                assert not (tight[:,~actual]>0).any()
                for j in indices:
                    first=int(np.searchsorted(tight[:,j],0,side="right"))+1
                    events.append(dict(board=tag,method=method,seed=seed,challenger=d["names"][a[j]],leader=d["names"][b[j]],
                                       first=first,n=n))
    write_csv(root/"results/pure-disagreement.csv.gz",events);write_csv(root/"platinum/results/risk.csv",rstats)
    arr=defaultdict(dict);values=defaultdict(list)
    for e in events:
        if e["board"].startswith("platinum"):
            key=(e["board"],e["challenger"],e["leader"])
            values[key,e["method"]].append(e["first"]/e["n"])
    for (key,method),v in values.items():arr[key][method]=np.mean(v)
    for kind in ("task","model"):
        opts={k[0] for k in arr} if kind=="task" else {m for k in arr for m in k[1:]}
        for x in sorted(opts):
            remain=[v for k,v in arr.items() if (k[0]!=x if kind=="task" else x not in k[1:])]
            if not remain:continue
            u,b,w=[np.mean([v[m] for v in remain]) for m in ("uniform","weighted_old_bits","width")]
            deletes.append(dict(drop_unit=kind,dropped=x,remaining_events=len(remain),width_vs_uniform_pct=100*(1-w/u),
                                width_vs_old_bits_pct=100*(1-w/b)))
    write_csv(root/"platinum/results/leave-out.csv",deletes)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);run(p.parse_args().root)
