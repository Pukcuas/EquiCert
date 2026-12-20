"""Run on old/new archives, using a common deterministic tie for all policies."""
import argparse
import csv
import gzip
import hashlib
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OLD = PROJECT/'experiments/foldbench-20261206-baselines'
sys.path[:0] = [str(OLD), str(PROJECT/'experiments/revision-evidence-20261205')]
from policies import Review, adaptive, ordered, static_scores
import audit_new as audit
import run as oldrun
from selection import select, sampled_second_moment


def development():
    base = PROJECT/'experiments/revision-evidence-20261205/prepared'
    return [(p.stem,p) for p in sorted(base.glob('*.npz'))]


def compare(items, methods, budgets, seeds, filename, margin=10, pct=5, loader=None):
    out = HERE/'results'/filename
    queues = out.with_suffix('').with_suffix('.queues.csv.gz')
    with gzip.open(out,'wt',newline='') as fp, gzip.open(queues,'wt',newline='') as fq:
        write = csv.writer(fp)
        write.writerow(['board','rows','models','pairs','flips','seed','method','budget','paid','confirmed','decided'])
        q = csv.writer(fq)
        q.writerow(['board','seed','method','budget','order'])
        for board,path in items:
            if loader:
                arc,true = loader(path,margin)
            else:
                with np.load(path) as a:
                    arc,true = oldrun.board_arrays(a,margin,audit)
            n,m = arc.bits.shape
            if not len(arc.left):
                for seed in range(seeds):
                    for method in methods:
                        for b in budgets:
                            write.writerow([board,n,m,0,0,seed,method,b,oldrun.budget(n,b),0,0])
                continue
            truth = true.sum(0) > 0
            simple = static_scores(arc,irt='irt_disc' in methods)
            for seed in range(seeds):
                tie = audit.priority(board,seed,n)
                for method in methods:
                    sequence = None
                    if method in simple:
                        sequence = ordered(simple[method],tie)
                    elif method in ('no_direction','active_width','candidate'):
                        sequence = adaptive(arc,Review(true),tie,method,pct)
                    elif method == 'sawade_pps':
                        tag = int.from_bytes(hashlib.sha256(board.encode()).digest()[:4],'little')
                        sequence = sampled_second_moment(arc,np.random.default_rng([20261206,tag,seed]))
                    elif method in ('focus','extrapolate','focus_forecast','margin_only'):
                        sequence = select(arc,Review(true),tie,oldrun.budget(n,max(budgets)),method,pct)
                    for b in budgets:
                        k = oldrun.budget(n,b)
                        order = sequence[:k] if sequence is not None else select(arc,Review(true),tie,k,method,pct)
                        assert len(order) == len(set(order)) == k
                        confirmed,decided = oldrun.evaluate_subset(arc,true,order)
                        write.writerow([board,n,m,len(arc.left),int(truth.sum()),seed,method,b,k,confirmed,decided])
                        q.writerow([board,seed,method,b,' '.join(map(str,order))])
            fp.flush()
            fq.flush()


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--methods',required=True);ap.add_argument('--seeds',type=int,default=1)
    ap.add_argument('--budgets',default='50');ap.add_argument('--out',required=True)
    ap.add_argument('--margin',type=int,default=10);ap.add_argument('--batch',type=int,default=5)
    ap.add_argument('--boards',default='mmlu,platinum,chaos')
    args=ap.parse_args()
    names=set(args.boards.split(','))
    compare([(b,p) for b,p in development() if b.split('-')[0] in names],args.methods.split(','),[int(v) for v in args.budgets.split(',')],args.seeds,args.out,args.margin,args.batch)
