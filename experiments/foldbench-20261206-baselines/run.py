"""Replay shared item acquisition on the archived versioned benchmarks."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from policies import Archive, Review, ordered, adaptive, static_scores, cluster_at_budget

BUDGETS = (10, 20, 50, 75, 100)
PRIMARY = (10, 5, 16)
SENSITIVITY = ((5, 5, 4), (20, 5, 4), (10, 2, 4), (10, 10, 4))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(x):
    return np.asarray(x, dtype='i4')


def budget(n, percent):
    return (n * percent + 99) // 100


def board_arrays(data, margin, audit):
    x = data['old']
    g = data['choices']
    n = len(x)
    a, b = audit.pairs(x, margin)
    lo, hi = audit.bounds(x, g, int(data['k']), a, b, 'repair_full', margin, data.get('single_old'))
    diff = package(x[:, a]) - x[:, b]
    arc = Archive(x, g[:, a] != g[:, b], diff, 1000*diff-margin, lo, hi, g, a, b)
    newdiff = package(data['revised'][:, a]) - data['revised'][:, b]
    actual = (1000*newdiff-margin)*data['repair_keep'][:, None]
    if 'fixed_retention' in data and bool(data['fixed_retention']):
        # Public human grading of every submitted answer with a fixed question set.
        arc.lo = np.where(arc.different, -1000-margin, -margin).astype('i4')
        arc.hi = np.where(arc.different, 1000-margin, -margin).astype('i4')
    # Published archives identify the displayed question text with a hash. The same
    # stem may occur in multiple scored rows. Select and charge by archive row index.
    assert x.shape[0] == len(data['ids'])
    assert np.all(actual >= arc.lo) and np.all(actual <= arc.hi)
    return arc, actual


def decisions(arc, true, order):
    n = len(order)
    assert np.array_equal(np.sort(order), np.arange(n))
    low0, high0 = arc.lo.sum(0), arc.hi.sum(0)
    low = low0 + np.cumsum((true-arc.lo)[order], axis=0, dtype='i4')
    high = high0 - np.cumsum((arc.hi-true)[order], axis=0, dtype='i4')
    flips = true.sum(0) > 0
    assert np.array_equal(low[-1], true.sum(0)) and np.array_equal(low[-1], high[-1])
    assert not np.any(low[:, ~flips] > 0) and not np.any(high[:, flips] <= 0)
    start = (low0 > 0)|(high0 <= 0)
    stop = np.where(start, 0, np.argmax((low > 0)|(high <= 0), axis=0)+1)
    return flips, stop


def evaluate_subset(arc, true, ids):
    lo = arc.lo.sum(0)+(true[ids]-arc.lo[ids]).sum(0)
    hi = arc.hi.sum(0)-(arc.hi[ids]-true[ids]).sum(0)
    positive = lo > 0
    negative = hi <= 0
    truth = true.sum(0)>0
    assert not np.any(positive & ~truth) and not np.any(negative & truth)
    return int(positive.sum()), int((positive|negative).sum())


def scenario(path, data, audit, margin, batch_pct, seeds, methods, output, order_file):
    arc, true = board_arrays(data, margin, audit)
    board = path.stem
    n = len(arc.bits)
    pairs = len(arc.left)
    source = board.split('-')[0]
    if not pairs:
        return {'board':board,'source':source,'n':n,'models':len(data['names']),'pairs':0,'flips':0}
    flips = true.sum(0)>0
    row0 = dict(source=source,board=board,margin=margin,batch=batch_pct,n=n,pairs=pairs,flips=int(flips.sum()))
    classic = static_scores(arc, irt='irt_disc' in methods)
    for seed in range(seeds):
        tie = audit.priority(board, seed, n)
        for method in methods:
            row = dict(**row0, seed=seed, method=method)
            if method=='cluster_score':
                for pct in BUDGETS:
                    size = budget(n, pct)
                    rng = np.random.default_rng([20261206, int.from_bytes(hashlib.sha256(board.encode()).digest()[:4],'little'),seed,pct])
                    selected = cluster_at_budget(arc.bits, size, tie, rng)
                    assert len(selected)==size and len(np.unique(selected))==size
                    confirmed, decided = evaluate_subset(arc, true, selected)
                    output.append(dict(**row,budget=pct,paid=size,confirmed=confirmed,decided=decided,flip_cost_sum=''))
                    if order_file is not None:
                        order_file.write(json.dumps([board,seed,method,pct,selected.tolist()],separators=(',',':'))+'\n')
                continue
            if method in classic:
                order = ordered(classic[method], tie)
            else:
                order = adaptive(arc, Review(true), tie, method, batch_pct)
            label, stop = decisions(arc, true, order)
            for pct in BUDGETS:
                size=budget(n,pct)
                output.append(dict(**row,budget=pct,paid=size,confirmed=int(((stop<=size)&label).sum()),decided=int((stop<=size).sum()),flip_cost_sum=int(stop[label].sum())))
            if order_file is not None:
                order_file.write(json.dumps([board,seed,method,0,order.tolist()],separators=(',',':'))+'\n')
    return {'board':board,'source':source,'n':n,'models':len(data['names']),'pairs':pairs,'flips':int(flips.sum())}


ALL = ('uniform','old_bits','answers','entropy','second_moment','irt_disc','cluster_score','active_width','no_feedback','no_direction','candidate')
SMALL = ('answers','entropy','second_moment','active_width','no_feedback','no_direction','candidate')


def run(args):
    prev = args.project/'experiments/revision-evidence-20261205'
    sys.path.insert(0, str(prev))
    import audit_new as audit
    paths = sorted((args.input or prev/'prepared').glob('*.npz'))
    if args.only:
        allowed=set(args.only.split(','))
        paths=[p for p in paths if p.stem in allowed]
    assert paths
    args.out.mkdir(exist_ok=True,parents=True)
    sizes, records=[],[]
    start=time.monotonic()
    phase=args.phase
    settings = [PRIMARY] if phase in ('main','external') else list(SENSITIVITY)
    if phase=='smoke':
        settings=[(10,5,2)]
    orders = gzip.open(args.out/(phase+'-queues.jsonl.gz'),'wt') if phase!='sensitivity' else None
    methods=ALL if phase!='sensitivity' else SMALL
    try:
        for p in paths:
            with np.load(p,allow_pickle=False) as raw:
                data=dict(raw)
            for margin,batch,seeds in settings:
                info=scenario(p,data,audit,margin,batch,seeds,methods,records,orders)
                if phase!='sensitivity':
                    info['sha256']=sha256(p)
                    sizes.append(info)
            print(p.stem,flush=True)
    finally:
        if orders:
            orders.close()
    with gzip.open(args.out/(phase+'-seeds.csv.gz'),'wt',newline='') as f:
        fields=['source','board','margin','batch','n','pairs','flips','seed','method','budget','paid','confirmed','decided','flip_cost_sum']
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(records)
    meta=dict(phase=phase,boards=len(paths),settings=settings,methods=methods,elapsed_seconds=round(time.monotonic()-start,2),inputs=sizes,numpy=np.__version__,python=sys.version.split()[0],prior_implementation_sha256=sha256(prev/'audit_new.py'))
    (args.out/(phase+'-run.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print(f"{phase}: {len(records)} budget observations; {meta['elapsed_seconds']} seconds",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--only')
    parser.add_argument('--phase',choices=('main','sensitivity','smoke','external'),required=True)
    run(parser.parse_args())

