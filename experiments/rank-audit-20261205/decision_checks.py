"""When can a reversal be confirmed or excluded? Check specification and risk sensitivity."""
import argparse
import math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from audit import SCALE, SEEDS, old_inputs, rank, adaptive, seed_id, write_csv, bounds

def safe_first(mask):
    return np.where(mask.any(0),mask.argmax(0)+1,-1)

def risk_stops(past,lo,hi,s,order,alpha=.05):
    # Test sum(s)<=0 with a shared simple random permutation. All centering and
    # scale constants use old information; wealth only uses previously revealed rows.
    n,p=s.shape
    base=(lo-past).min(0).astype(np.int64)
    span=(hi-past).max(0).astype(np.int64)-base
    x=(s[order]-past[order])-base
    budget=-past.sum(0)-n*base
    previous=np.cumsum(x,axis=0,dtype=np.int64)-x
    remaining=budget-previous
    left=np.arange(n,0,-1,dtype=np.int64)[:,None]
    # x/E_null_upper[x]; when the feasible null budget is exhausted a positive
    # increment directly refutes it and is handled by the exact test below.
    cap=np.minimum(remaining,left*span)
    ratio=np.divide(x*left,cap,out=np.ones_like(x,dtype=float),where=cap>0)
    wealth=None
    bets=(.05,.15,.4,.75,.95)
    for fraction in bets:
        logs=np.log1p(fraction*(ratio-1)).cumsum(axis=0)
        wealth=logs if wealth is None else np.logaddexp(wealth,logs)
    rejected=(wealth-math.log(len(bets))>=math.log(p/alpha)) | (remaining-x<0)
    sure=lo.sum(0)+np.cumsum((s-lo)[order],axis=0)>0
    return safe_first(rejected|sure)

def checks(prep,training,out):
    out.mkdir(parents=True,exist_ok=True)
    decisions=[];risk=[];mismatch=[]; examples=[]
    for path in sorted(prep.glob("*.npz")):
        kind=path.stem;data=dict(np.load(path));pred=np.load(training/(kind+"-p.npy"))
        groups=[(kind,np.ones(len(pred),bool))]
        if kind.startswith("mmlu"):
            groups += [("subject-"+kind+"-"+x,data["subject"]==x) for x in np.unique(data["subject"])]
        if kind=="mmlu-filter": actual_repair=dict(np.load(prep/"mmlu-repair.npz"))
        for board,mask in groups:
            d={k:(v if k=="names" else v[mask]) for k,v in data.items()}
            a,b,past,lo,hi,moves,weights=old_inputs(kind,d,pred[mask],10)
            if len(a)==0:continue
            n=len(past);low=lo.sum(0);high=hi.sum(0)
            s=(SCALE*(d["new"][:,a]-d["new"][:,b])-10)*d["keep"][:,None]
            positives=s.sum(0)>0
            if kind=="mmlu-filter":
                ny=actual_repair["new"][mask];keep=actual_repair["keep"][mask]
                changed=(SCALE*(ny[:,a]-ny[:,b])-10)*keep[:,None]
                outside=(changed<lo)|(changed>hi)
                truth=changed.sum(0)>0
            scores={m:moves[m]@weights for m in ("uniform","width","old_disagreement","old_gain","learned_gain")}
            for seed in range(SEEDS):
                priority=np.random.default_rng([20261205,seed_id(board),seed]).permutation(n)
                orders={k:rank(v,priority) for k,v in scores.items()}
                # Same adaptive strategy and look schedule as the main experiment.
                orders["adaptive_learned_gain"]=adaptive(moves["learned_gain"],lo,hi,lambda ix:s[ix],priority)
                for method,order in orders.items():
                    lower=low+np.cumsum((s-lo)[order],axis=0,dtype=np.int32)
                    upper=high+np.cumsum((s-hi)[order],axis=0,dtype=np.int32)
                    yes=lower>0;no=upper<=0
                    assert not (yes[:,~positives]).any() and not(no[:,positives]).any()
                    first=safe_first(yes|no)
                    first=np.where((low>0)|(high<=0),0,first)
                    assert np.all(first>=0)
                    decisions.append(dict(board=board,method=method,seed=seed,pairs=len(a),true_reversals=int(positives.sum()),
                        mean_fraction=first.mean()/n,last_fraction=first.max()/n,
                        decided_at_10=int((first<=math.ceil(.1*n)).sum()),decided_at_40=int((first<=math.ceil(.4*n)).sum()),
                        mean_exclusion_fraction=first[~positives].mean()/n if (~positives).any() else ""))
                    if method=="uniform":
                        hits=risk_stops(past,lo,hi,s,order)
                        certain=safe_first(yes)
                        risk.append(dict(board=board,seed=seed,tests=len(a),events=int(positives.sum()),
                            false_ever=int(((hits>0)&~positives).sum()),
                            mean_risk_fraction=float(hits[positives].mean()/n) if positives.any() else "",
                            mean_zero_risk_fraction=float(certain[positives].mean()/n) if positives.any() else "",
                            risk_true_at_10=int(((hits>0)&(hits<=math.ceil(.1*n))&positives).sum())))
                    if kind=="mmlu-filter" and method in ("uniform","width"):
                        # Stop trusting each pair's assumed contract at its first
                        # observable violation. Count errors made before such a warning.
                        still_possible=np.cumsum(outside[order],axis=0)==0
                        wrong_yes=((low+np.cumsum((changed-lo)[order],axis=0)>0)&still_possible&~truth).any(0)
                        wrong_no=((high+np.cumsum((changed-hi)[order],axis=0)<=0)&still_possible&truth).any(0)
                        mismatch.append(dict(board=board,method=method,seed=seed,pairs=len(a),
                            rows_with_any_violation=int(outside.any(1).sum()),pairs_with_violation=int(outside.any(0).sum()),
                            unsupported_confirmations=int(wrong_yes.sum()),unsupported_exclusions=int(wrong_no.sum())))
                        if seed==0:
                            for j in np.flatnonzero(wrong_yes|wrong_no):
                                examples.append(dict(board=board,method=method,challenger=d["names"][a[j]],leader=d["names"][b[j]],
                                    error="confirmed" if wrong_yes[j] else "excluded"))
        print(kind,"checked",flush=True)
    for name,rows in (("both-directions",decisions),("risk-comparison",risk),("contract-mismatch",mismatch),("mismatch-examples",examples)):
        write_csv(out/(name+".csv.gz"),rows)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prepared","training","out"):p.add_argument(name,type=Path)
    a=p.parse_args();checks(a.prepared,a.training,a.out)
