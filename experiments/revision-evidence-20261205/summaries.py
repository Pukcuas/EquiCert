"""Aggregate at the model comparison, with matched source/task and leave-one-task evidence."""
import argparse
import csv
import gzip
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from panels import csvout
from audit_new import METHODS,SEEDS


def read(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as f:
        return list(csv.DictReader(f))


def group(board,which):
    if board.startswith("mmlu-"):return "mmlu"
    if board.startswith("chaos-"):return board
    return "platinum-"+("normalized" if which=="harmonized" else "native")


def run(root):
    folder=root/"results"
    main=[];dec=[];deletions=[];unc=[];end={};mem={}
    for which in ("old","chaos","harmonized"):
        allrows=read(folder/(which+"-pairs.csv.gz"))
        budget=read(folder/(which+"-budgets.csv.gz"))
        table=read(folder/(which+"-endpoints.csv.gz"))
        for cohort in sorted({group(r["board"],which) for r in table}):
            pool=[r for r in allrows if group(r["board"],which)==cohort]
            t=[r for r in table if group(r["board"],which)==cohort]
            for m in ("0.0","0.5","1.0","2.0"):
                for rule in ("filter","repair"):
                    x=[r for r in t if r["margin"]==m and r["rule"]==rule]
                    end[f"{cohort}/{m}/{rule}"]=dict(boards=len(x),old_candidates=sum(int(a["old_eligible"]) for a in x),
                        reversals=sum(int(a["reversals"]) for a in x),tasks_with_flips=sum(int(a["reversals"])>0 for a in x))
            for arm in ("filter_exact","filter_wide","repair_bits","repair_full"):
                r=[v for v in pool if v["arm"]==arm]
                for scope in ("all","actual","matched"):
                    xx=[v for v in r if scope=="all" or v["flip" if scope=="actual" else "both_flip"]=="1"]
                    row=dict(source=cohort,arm=arm,scope=scope,comparisons=len(xx),boards=len({v["board"] for v in xx}))
                    for k in METHODS:
                        row[k]=float(np.mean([100*int(v[k])/(int(v["n"])*SEEDS) for v in xx])) if xx else ""
                    main.append(row)
                    if not xx or scope!="matched" or arm not in ("filter_exact","repair_full"):continue
                    bids=sorted({v["board"] for v in xx})
                    for b in bids:
                        left=[v for v in xx if v["board"]!=b]
                        if left:
                            delta=np.mean([(int(v["answers"])-int(v["old_bits"]))*100/(SEEDS*int(v["n"])) for v in left])
                            deletions.append(dict(source=cohort,rule=arm,omitted=b,remaining=len(left),answer_minus_bits=float(delta)))
                    if len(bids)>1:
                        by_board=np.array([(sum((int(v["answers"])-int(v["old_bits"]))*100/(SEEDS*int(v["n"]))
                                                for v in xx if v["board"]==b),sum(v["board"]==b for v in xx)) for b in bids])
                        rng=np.random.default_rng(20261205)
                        boot=by_board[rng.integers(len(bids),size=(5000,len(bids)))].sum(1)
                        ci=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
                        unc.append(dict(source=cohort,arm=arm,boards=len(bids),events=len(xx),lo=float(ci[0]),hi=float(ci[1])))
                for method in METHODS:
                    br=[v for v in budget if group(v["board"],which)==cohort and v["arm"]==arm and v["method"]==method]
                    if not br:continue
                    sums={k:sum(int(v[k]) for v in br)/SEEDS for k in ("pairs","flips","zero_cost","decided_10","confirmed_10","decided_20","confirmed_20","decided_50","confirmed_50")}
                    dec.append(dict(source=cohort,arm=arm,method=method,**sums))
            r0={(v["board"],v["challenger"],v["leader"]) for v in pool if v["arm"]=="repair_full" and v["flip"]=="1"}
            r1={(v["board"],v["challenger"],v["leader"]) for v in pool if v["arm"]=="filter_exact" and v["flip"]=="1"}
            mem[cohort]=[r0,r1]
    csvout(folder/"main-summary.csv",main);csvout(folder/"budget-summary.csv",dec)
    csvout(folder/"matched-leave-out.csv",deletions);csvout(folder/"matched-cluster-bootstrap.csv",unc)
    gold={}
    for label,method in (("repair",0),("filter",1),("matched",2)):
        a,b=mem["platinum-native"],mem["platinum-normalized"]
        x=a[method] if method<2 else a[0]&a[1];y=b[method] if method<2 else b[0]&b[1]
        gold[label]=dict(native=len(x),normalized=len(y),in_both=len(x&y))
    votes=read(folder/"vote-panels.csv.gz")
    rater=[]
    for key in sorted({(r["board"],r["rule"],int(r["votes_per_group"]),int(r["budget"])) for r in votes}):
        board,rule,size,budget=key
        rr=[r for r in votes if (r["board"],r["rule"],int(r["votes_per_group"]),int(r["budget"]))==key]
        assert len(rr)==SEEDS
        common=("eligible","confirmed","second_supports","second_within_margin","second_prefers_original",
                "exclusions","excluded_but_second_reverses","same_three_way_full","first_full_positive","second_full_positive",
                "same_item_decision","first_retained","second_retained")
        vals={k:sum(int(r[k]) for r in rr)/SEEDS for k in common}
        rater.append(dict(board=board,rule=rule,votes=size,budget=budget,**vals))
    csvout(folder/"voter-summary.csv",rater)
    (folder/"primary-counts.json").write_text(json.dumps(dict(endpoints=end,normalization_membership=gold),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);run(p.parse_args().root)
