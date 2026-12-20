import argparse
import csv
import gzip
import hashlib
import numpy as np
from common import HERE,PREV,Ledger,Review,adaptive,audit,oldrun,previous_select,previous_gain,old_paths,development,origin,ordered,static_scores
from frontier import select
from selection import sampled_second_moment


class PaidLimit(Exception):
    pass


def bounded_prefix(algorithm, values, budget):
    """Stop the predecessor at its last authorized acquisition, including a partial batch."""
    purchased = []
    def buy(ids):
        permitted = ids[:budget-len(purchased)]
        purchased.extend(permitted.tolist())
        if len(purchased) == budget:
            raise PaidLimit()
        return values[permitted].copy()
    try:
        return algorithm(buy)[:budget]
    except PaidLimit:
        return np.asarray(purchased, dtype=int)


def obtain(pub,y,grades,keep,tie,k,method,batch,static=None,board='',seed=0):
    arc=pub.arc
    if k==0:return np.array([],int)
    if method in ('no_direction','candidate','active_width'):
        def algorithm(buy):
            review=Review(y)
            def limited(ids):
                observed=buy(ids)
                review.open[ids]=True
                return observed
            review.query=limited
            return adaptive(arc,review,tie,method,batch)
        order=bounded_prefix(algorithm,y,k)
    elif method in ('focus_forecast','focus','margin_only'):
        order=previous_select(arc,Review(y),tie,k,method,batch)
    elif method in ('uniform','answers','old_bits','entropy','second_moment','irt_disc'):
        scores=static if static is not None else static_scores(arc,irt=method=='irt_disc')
        order=ordered(scores[method],tie)[:k]
    elif method=='sawade_pps':
        tag=int.from_bytes(hashlib.sha256(board.encode()).digest()[:4],'little')
        order=sampled_second_moment(arc,np.random.default_rng([20261206,tag,seed]))[:k]
    elif method in ('focus_gain','pooled_gain','focused_fixed'):
        assert not pub.has_withdrawals and pub.margin==10 and np.all(pub.lower>=arc.bits)
        def algorithm(buy):
            return previous_gain(arc,pub.lower,pub.upper,buy,tie,method,batch_percent=batch)
        order=bounded_prefix(algorithm,grades,k)
    else:
        order=select(pub,Ledger(y,grades,keep),tie,k,method,batch)
    assert len(order)==k==len(set(order)) and np.all((order>=0)&(order<len(y)))
    return order


def run(boards,methods,budgets,seeds,out,batch=5,save=True,margin=10):
    output=HERE/'results'/(out+'.csv.gz')
    with gzip.open(output,'wt',newline='') as f:
        w=csv.writer(f);w.writerow(['board','method','seed','budget','rows','models','eligible','flips','confirmed','decided','order'])
        for board,build in boards:
            pub,y,grades,keep=build(margin);arc=pub.arc;n=len(y);fset=(y.sum(0)>0)
            static=static_scores(arc,irt='irt_disc' in methods) if len(arc.left) else {}
            for seed in range(seeds):
                tie=audit.priority(board,seed,n)
                for method in methods:
                    if method in ('focus_gain','pooled_gain','focused_fixed') and (pub.has_withdrawals or pub.margin!=10 or np.any(pub.lower<arc.bits)):continue
                    for b in budgets:
                        k=oldrun.budget(n,b)
                        if len(arc.left):
                            ids=obtain(pub,y,grades,keep,tie,k,method,batch,static,board,seed)
                            c,d=oldrun.evaluate_subset(arc,y,ids)
                        else:ids=ordered(np.zeros(n),tie)[:k];c=d=0
                        w.writerow([board,method,seed,b,n,grades.shape[1],len(arc.left),int(fset.sum()),c,d,' '.join(map(str,ids)) if save else ''])
            f.flush()


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--methods',required=True);a.add_argument('--budgets',default='50');a.add_argument('--seeds',type=int,default=1);a.add_argument('--out',required=True);a.add_argument('--only',default='');a.add_argument('--margin',type=int,default=10);a.add_argument('--batch',type=int,default=5);a.add_argument('--nosave',action='store_true');args=a.parse_args()
    terms=args.only.split(',')
    items=[(p.stem,lambda m,path=p:development(path,m)) for p in old_paths() if not args.only or p.stem in terms or origin(p.stem) in terms]
    run(items,args.methods.split(','),[int(i) for i in args.budgets.split(',')],args.seeds,args.out,args.batch,not args.nosave,args.margin)
