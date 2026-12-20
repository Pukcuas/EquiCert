"""Hold the realized outcome, panel and queue fixed while changing accessible evidence."""
import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path

import numpy as np

MARGIN=10
SCALE=1000
SEEDS=32
METHODS=("uniform","old_bits","answers","range","entropy","second_moment")
ARMS=("filter_exact","filter_wide","repair_bits","repair_full")


def priority(board, seed, n):
    tag=int.from_bytes(hashlib.sha256(board.encode()).digest()[:4],"little")
    return np.random.default_rng([20261205,tag,seed]).permutation(n)


def pairs(old, margin=MARGIN):
    n,m=old.shape
    i,j=np.triu_indices(m,1)
    score=old.sum(0)
    delta=score[i]-score[j]
    keep=np.abs(delta)*SCALE>n*margin
    return np.where(delta<0,i,j)[keep],np.where(delta<0,j,i)[keep]


def bounds(old, choices, k, a, b, arm, m=MARGIN, single_old=None):
    old_diff=old[:,a].astype(np.int32)-old[:,b]
    if arm=="filter_exact":
        s=SCALE*old_diff-m
        return np.minimum(s,0),np.maximum(s,0)
    if arm=="repair_bits":
        if k==2:
            same=old_diff==0
        elif k>2:
            same=(old[:,a]==1)&(old[:,b]==1)
        else:
            singleton=np.asarray(single_old,bool)[:,None]
            same=(old[:,a]==1)&(old[:,b]==1)&singleton
    else:
        same=choices[:,a]==choices[:,b]
    return np.where(same,-m,-SCALE-m).astype("i4"),np.where(same,0,SCALE-m).astype("i4")


def old_scores(old, choices, a, b, lo, hi):
    n,h=choices.shape
    eq=(choices[:,:,None]==choices[:,None,:])
    # Unsmoothed vote ensemble estimates a key distribution using only old, fixed answers.
    prob=eq.mean(2)
    entropy=-np.log(np.maximum(prob,1/h)).mean(1)
    disagree=choices[:,a]!=choices[:,b]
    return dict(uniform=np.zeros(n),old_bits=(old[:,a]!=old[:,b]).sum(1),answers=disagree.sum(1),
        range=(hi-lo).sum(1),entropy=entropy,
        second_moment=np.sqrt((disagree*(prob[:,a]+prob[:,b])).mean(1)))


def first_decision(true,lo,hi,order):
    start_lo=lo.sum(0);start_hi=hi.sum(0)
    gains=true-lo;cuts=hi-true
    assert gains.min()>=0 and cuts.min()>=0
    low=start_lo+np.cumsum(gains[order],axis=0,dtype="i4")
    high=start_hi-np.cumsum(cuts[order],axis=0,dtype="i4")
    label=true.sum(0)>0
    assert (low[-1]==high[-1]).all()
    assert not (low[:,~label]>0).any() and not (high[:,label]<=0).any()
    stop=np.where((start_lo>0)|(start_hi<=0),0,((low>0)|(high<=0)).argmax(0)+1)
    return stop,label


class Writer:
    def __init__(self,path):
        self.raw=path.open("wb")
        self.gz=gzip.GzipFile(filename="",mode="wb",fileobj=self.raw,mtime=0)
        self.stream=io.TextIOWrapper(self.gz,encoding="utf8",newline="")
        self.w=None
    def add(self,row):
        if self.w is None:
            self.w=csv.DictWriter(self.stream,fieldnames=list(row),lineterminator="\n")
            self.w.writeheader()
        self.w.writerow(row)
    def close(self):
        self.stream.close()
        self.raw.close()


def run_board(tag,data,summary,events,endpoints,mechanism):
    old,choices=data["old"],data["choices"];k=int(data["k"]);n,h=old.shape
    f,r=data["filter_keep"],data["repair_keep"]
    revised=data["revised"]
    for m in (0,5,10,20):
        ai,bi=pairs(old,m)
        for rule,keep,grades in (("filter",f,old),("repair",r,revised)):
            diff=(grades[keep][:,ai]-grades[keep][:,bi]).sum(0)
            endpoints.add(dict(board=tag,margin=m/10,rule=rule,n=n,retained=int(keep.sum()),models=h,
                old_eligible=len(ai),reversals=int((diff*SCALE>m*keep.sum()).sum())))
    a,b=pairs(old)
    if not len(a):
        return
    different=choices[:,a]!=choices[:,b]
    olddiff=old[:,a]-old[:,b]
    repairdiff=revised[:,a]-revised[:,b]
    changed=(repairdiff!=olddiff)&r[:,None]
    newly_split=(old[:,a]==0)&(old[:,b]==0)&(repairdiff!=0)&r[:,None]
    common=((olddiff[f].sum(0)*SCALE>f.sum()*MARGIN)&(repairdiff[r].sum(0)*SCALE>r.sum()*MARGIN))
    mechanism.add(dict(board=tag,n=n,arity=k,old_eligible=len(a),both_flip=int(common.sum()),
        old_both_wrong_answer_diff=int(((old[:,a]==0)&(old[:,b]==0)&different).sum()),
        revised_cell_gaps_changed=int(changed.sum()),both_wrong_became_split=int(newly_split.sum()),
        prompts_with_new_split=int(newly_split.any(1).sum())))
    if k==2:
        assert np.array_equal(~different,olddiff==0)
    for arm in ARMS:
        keep,grades=(f,old) if arm.startswith("filter") else (r,revised)
        true=(SCALE*(grades[:,a].astype("i4")-grades[:,b])-MARGIN)*keep[:,None]
        lo,hi=bounds(old,choices,k,a,b,arm,single_old=data.get("single_old"))
        scores=old_scores(old,choices,a,b,lo,hi)
        lower,upper=lo.sum(0),hi.sum(0)
        label=true.sum(0)>0
        sums={name:np.zeros(len(a),"i8") for name in METHODS}
        for seed in range(SEEDS):
            tiebreak=priority(tag,seed,n)
            reused={}
            for method in METHODS:
                order=np.lexsort((tiebreak,-scores[method]))
                key=order.tobytes()
                if key not in reused:
                    stop,expected=first_decision(true,lo,hi,order)
                    assert np.array_equal(expected,label)
                    reused[key]=stop
                stop=reused[key];sums[method]+=stop
                row=dict(board=tag,arm=arm,method=method,seed=seed,n=n,pairs=len(a),flips=int(label.sum()),
                         both_flip=int(common.sum()),cost_sum=int(stop.sum()),flip_cost_sum=int(stop[label].sum()),
                         common_cost_sum=int(stop[common].sum()),zero_cost=int((stop==0).sum()))
                for pct in (10,20,50):
                    within=stop<=(n*pct+99)//100
                    row["decided_"+str(pct)]=int(within.sum())
                    row["confirmed_"+str(pct)]=int((within&label).sum())
                summary.add(row)
        for i,(left,right) in enumerate(zip(a,b)):
            record=dict(board=tag,arm=arm,challenger=data["names"][left],leader=data["names"][right],n=n,
                retained=int(keep.sum()),old_diff=int(olddiff[:,i].sum()),new_diff=int((grades[keep,left]-grades[keep,right]).sum()),
                flip=int(label[i]),both_flip=int(common[i]),old_lower=int(lower[i]),old_upper=int(upper[i]))
            for method in METHODS:record[method]=int(sums[method][i])
            events.add(record)


def main(root,subset):
    out=root/"results"
    files=[Writer(out/(f"{subset}-"+name+".csv.gz")) for name in ("budgets","pairs","endpoints","mechanism")]
    try:
        folder=root/("harmonized" if subset=="harmonized" else "prepared")
        for p in sorted(folder.glob("*.npz")):
            if subset!="harmonized" and (subset=="chaos")!=p.stem.startswith("chaos-"):
                continue
            run_board(p.stem,dict(np.load(p)),*files)
    finally:
        for f in files:f.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path);parser.add_argument("subset",choices=("old","chaos","harmonized"))
    a=parser.parse_args();main(a.root,a.subset)
