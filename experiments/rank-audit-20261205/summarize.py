"""Aggregate matched draws by actual reversal, retain study- and subject-level distinctions."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from audit import SEEDS,board_pairs,seed_id,write_csv

def read(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",newline="") as f: yield from csv.DictReader(f)

def group(board):
    if board.startswith("subject-"):
        return "subjects-filter" if board.startswith("subject-mmlu-filter-") else "subjects-repair"
    return board

def source_rows(root,file,checks=False):
    for r in read(root/"results"/file):
        if "mmlu-" not in r["board"]:yield r
    track=root/"robustness/redux-release"/("checks" if checks else "results")/file
    for r in read(track if track.exists() else root/"results"/file):
        if "mmlu-" in r["board"]:yield r

def bootstrap(root):
    out=[]
    for name in ("evouna-nq","evouna-tq","nq301","mmlu-filter","mmlu-repair"):
        run=root/"robustness/redux-release" if name.startswith("mmlu-") else root
        if not (run/"prepared"/(name+".npz")).exists(): run=root
        d=dict(np.load(run/"prepared"/(name+".npz")));N=len(d["old"])
        settings=[(name,np.arange(N))]
        if name.startswith("mmlu-"):
            settings.extend(("subject-"+name+"-"+s,np.flatnonzero(d["subject"]==s)) for s in np.unique(d["subject"]))
        for tag,ix in settings:
            old=d["old"][ix];new=d["new"][ix];keep=d["keep"][ix];n=len(ix)
            a,b=board_pairs(old,10)
            p=(1000*(new[:,a]-new[:,b]).sum(0)>10*keep.sum())
            a=a[p];b=b[p]
            if not len(a):continue
            rng=np.random.default_rng([8173,seed_id(tag)])
            wt=rng.multinomial(n,np.full(n,1/n),size=1000)
            od=100*wt@(old[:,a]-old[:,b]).astype(float)/n
            den=wt@keep.astype(float)
            nd=100*(wt@(new[:,a]-new[:,b]).astype(float))/den[:,None]
            for j in range(len(a)):
                nums=np.quantile(nd[:,j],[.025,.975])
                out.append(dict(board=tag,challenger=d["names"][a[j]],leader=d["names"][b[j]],
                             bootstrap_old_lt_neg1_new_gt_1=float(((od[:,j]<-1)&(nd[:,j]>1)).mean()),
                             new_gap_lo=nums[0],new_gap_hi=nums[1],resamples=1000))
    write_csv(root/"results/prompt-bootstrap.csv",out)

def summarize(root):
    out=root/"results";panels=list(source_rows(root,"panels.csv.gz"))
    bounds=list(source_rows(root,"bounds.csv.gz"));stats=defaultdict(list);by_event=defaultdict(list)
    for r in source_rows(root,"events.csv.gz"):
        k=(group(r["board"]),float(r["margin"]),r["mode"],r["method"])
        fraction=int(r["first"])/int(r["n"]);paid=int(r["cost"])/int(r["total_cost"])
        stats[k].append((fraction,paid))
        if r["margin"]=="1.0" and r["mode"]=="shared" and r["method"] in ("width","uniform","learned_gain","adaptive_width","adaptive_learned_gain"):
            by_event[(group(r["board"]),r["board"],r["challenger"],r["leader"],r["method"])].append(fraction)
    summary=[]
    for (g,m,mode,method),v in stats.items():
        vv=np.array(v)
        pp=[r for r in panels if group(r["board"])==g and float(r["margin"])==m]
        rr=[r for r in bounds if group(r["board"])==g and float(r["margin"])==m and r["flip"]=="1"]
        assert len(v)==SEEDS*len(rr)
        summary.append(dict(group=g,margin=m,mode=mode,method=method,events=len(rr),
            boards_with_events=sum(int(r["reversals"])>0 for r in pp),old_eligible=sum(int(r["old_eligible"]) for r in pp),
            mean_review_pct=100*vv[:,0].mean(),mean_judgment_pct=100*vv[:,1].mean(),
            mean_individual_oracle_pct=100*np.mean([int(r["oracle_min"])/int(r["n"]) for r in rr]),
            mean_individual_old_min_pct=100*np.mean([int(r["old_min"])/int(r["n"]) for r in rr])))
    write_csv(out/"comparisons.csv",summary)
    deletions=[]
    for g in ["subjects-filter","subjects-repair","nq301"]:
        event={(board,a,b):{} for x,board,a,b,method in by_event if x==g}
        for (x,board,a,b,method),values in by_event.items():
            if x==g:event[(board,a,b)][method]=np.mean(values)
        for unit in ("board","model"):
            options={k[0] for k in event} if unit=="board" else {x for k in event for x in k[1:]}
            for excluded in sorted(options):
                rr=[v for k,v in event.items() if (k[0]!=excluded if unit=="board" else excluded not in k[1:])]
                if not rr:continue
                avg={m:np.mean([v[m] for v in rr]) for m in ("uniform","width","learned_gain")}
                deletions.append(dict(group=g,drop_unit=unit,dropped=excluded,remaining_events=len(rr),
                    width_vs_uniform_pct=100*(1-avg["width"]/avg["uniform"]),
                    learned_vs_width_pct=100*(1-avg["learned_gain"]/avg["width"])))
    write_csv(out/"leave-one-group-out.csv",deletions)
    conditions=[]
    for folder in [root,*sorted((root/"robustness").glob("*"))]:
        file=folder/"results/panels.csv.gz"
        if not file.exists():continue
        for r in read(file):
            if r["board"].startswith("evouna"):
                conditions.append(dict(condition=folder.name if folder!=root else "exact-unknown",**r))
    write_csv(out/"evouna-sensitivity.csv",conditions)
    bootstrap(root)
    print("summaries",len(summary),"deletions",len(deletions),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);summarize(p.parse_args().root)
