"""Measure transfer of filter/rekey decisions across two disjoint sets of archived votes."""
import argparse
import numpy as np
from pathlib import Path
from audit_new import SCALE, MARGIN, SEEDS, Writer, bounds, first_decision, pairs, priority


def sample_votes(votes, size, rng):
    remaining=np.full(len(votes),size,dtype=np.int64)
    population=votes.sum(1).astype(np.int64)
    draw=np.zeros_like(votes)
    for j in range(votes.shape[1]-1):
        positive=votes[:,j]
        got=rng.hypergeometric(positive,population-positive,remaining)
        draw[:,j]=got
        remaining-=got
        population-=positive
    draw[:,-1]=remaining
    assert (draw<=votes).all() and (draw.sum(1)==size).all()
    return draw


def judgments(votes, oldkey, predictions, rule):
    winner=votes.argmax(1)
    keep=(votes==votes.max(1,keepdims=True)).sum(1)==1
    if rule=="filter":
        keep &= winner==oldkey
    scores=predictions==winner[:,None]
    return keep,scores.astype("i4")


def signed(diff, retained):
    return (SCALE*diff>MARGIN*retained).astype("i1")-(SCALE*diff< -MARGIN*retained).astype("i1")


def run(root):
    out=Writer(root/"results/vote-panels.csv.gz")
    try:
        for file in sorted((root/"prepared").glob("chaos-*.npz")):
            data=dict(np.load(file));choices=data["choices"];old=data["old"]
            v=data["votes"].astype(np.int64);n=len(v);a,b=pairs(old);k=int(data["k"])
            if not len(a):continue
            for size in (10,25,50):
                for seed in range(SEEDS):
                    rng=np.random.default_rng([281205,size,seed,k,n])
                    va=sample_votes(v,size,rng);vb=sample_votes(v-va,size,rng)
                    assert (va+vb<=v).all()
                    for rule in ("filter","repair"):
                        f,first=judgments(va,data["old_key"],choices,rule)
                        g,second=judgments(vb,data["old_key"],choices,rule)
                        lf=first[:,a]-first[:,b];ls=second[:,a]-second[:,b]
                        actual_a=signed(lf[f].sum(0),f.sum());actual_b=signed(ls[g].sum(0),g.sum())
                        lo,hi=bounds(old,choices,k,a,b,rule+"_exact" if rule=="filter" else "repair_full")
                        signal=((old[:,a]!=old[:,b]) if rule=="filter" else (choices[:,a]!=choices[:,b])).sum(1)
                        ix=np.lexsort((priority(file.stem,seed,n),-signal))
                        stop,yes=first_decision((SCALE*lf-MARGIN)*f[:,None],lo,hi,ix)
                        assert np.array_equal(yes,actual_a==1)
                        for pct in (10,20,50,100):
                            decided=stop<=(pct*n+99)//100
                            confirmations=decided&yes
                            exclusions=decided&~yes
                            out.add(dict(board=file.stem,votes_per_group=size,seed=seed,rule=rule,budget=pct,
                                eligible=len(a),n=n,first_retained=int(f.sum()),second_retained=int(g.sum()),
                                same_item_decision=int(((f==g)&(~f|(va.argmax(1)==vb.argmax(1)))).sum()),
                                first_full_positive=int(yes.sum()),second_full_positive=int((actual_b==1).sum()),
                                confirmed=int(confirmations.sum()),second_supports=int((confirmations&(actual_b==1)).sum()),
                                second_within_margin=int((confirmations&(actual_b==0)).sum()),
                                second_prefers_original=int((confirmations&(actual_b==-1)).sum()),
                                exclusions=int(exclusions.sum()),excluded_but_second_reverses=int((exclusions&(actual_b==1)).sum()),
                                same_three_way_full=int((actual_a==actual_b).sum())))
    finally:
        out.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);run(p.parse_args().root)
