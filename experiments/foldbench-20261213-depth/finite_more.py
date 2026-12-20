"""Fine-to-coarse replay with the original joint bounds and a shared stopping rule."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / 'foldbench-20261212-comparison'
sys.path.insert(0, str(PREV))
import finite as prior
import numpy as np
import scipy
from scipy.stats import entropy

SEEDS = tuple(prior.SEEDS)
GRID = tuple(x / 100 for x in range(35, 50))
SELECTORS = ('selector_fixed', 'selector_vote')
LEGACY = ('id_active', 'random_active', 'diversity', 'avg', 'var', 'rho', 'tau_c',
          'lcmd', 'maxdist', 'sqrt_disagreement', 'width', 'product')
EXTRA = ('qbc_entropy', 'qbc_margin', 'vma', 'sawade', 'amc') + SELECTORS
METHODS = LEGACY + EXTRA
OLD_NAMES = {**{k:k for k in LEGACY}, 'vma':'hara', 'selector_fixed':'picker'}
ID_TIES = ('id_active', 'width', 'product')


def entropy_priority(x, p, classes, gamma):
    # Relabeling the two different answers permutes the entropy summands only.
    # Otherwise machine roundoff can choose a row based on its class numbering.
    if x.shape[1] == 2 and np.all(x[:, 0] != x[:, 1]):
        return np.zeros(len(x))
    return np.asarray(prior.cond_entropy(None, x, p, x.shape[1], classes, gamma)).ravel()


def public_calibration(x, classes, ties):
    """Only public coarse predictions and priority permutations enter calibration."""
    n, m = x.shape
    if not n:
        return None, {e:[] for e in GRID}
    assert (x >= 0).all() and (x < classes).all()
    vote = (x[:, :, None] == np.arange(classes)).sum(1).argmax(1)
    correct = x == vote[:, None]
    total = correct.sum(0)
    best = total == total.max()
    curve = {}
    symmetric = m == 2 and (x[:, 0] != x[:, 1]).all()
    for e in GRID:
        gamma = (1 - e) / e
        scores = []
        for tie in ties:
            if symmetric:
                prefix = correct[tie.argsort()].cumsum(0)
            else:
                p = np.full(m, 1. / m)
                remaining = np.arange(n)
                order = []
                while len(remaining):
                    h = entropy_priority(x[remaining], p, classes, gamma)
                    j = np.lexsort((tie[remaining], h))[0]
                    u = remaining[j]
                    remaining = np.delete(remaining, j)
                    order.append(u)
                    p = prior.update(None, p, x[u], vote[u], gamma)
                prefix = correct[order].cumsum(0)
            win = prefix == prefix.max(1, keepdims=True)
            # Integrate the random tie on estimated model accuracy analytically.
            scores.append(float(((win & best).sum(1) / win.sum(1)).mean()))
        curve[e] = scores
    return max(GRID, key=lambda e: np.mean(curve[e])), curve


def fixed_priorities(x, classes, clocks):
    n, m = x.shape
    if not n:
        return {k:np.empty(0) for k in ('qbc_entropy', 'qbc_margin', 'vma',
                                        'sqrt_disagreement', 'sawade', 'amc')}
    hit = (x[:, :, None] == np.arange(classes)).astype(float)
    votes = hit.mean(1)
    sorted_votes = np.sort(votes, axis=1)
    margin = 1 - (sorted_votes[:, -1] - sorted_votes[:, -2])
    margin[np.ptp(votes, axis=1) == 0] = 0  # repository's QBC special case
    h = hit.sum(1)
    q = (votes * h * (m - h)).sum(1)
    # Hara's public query implementation sums over all unordered model pairs.
    a, b = np.triu_indices(m, 1)
    delta = hit[:, b] - hit[:, a]
    assert np.allclose(q, (np.abs(delta) * votes[:, None, :]).sum((1, 2)))
    D = (1 - (votes[:, None, :] * hit).sum(2)).mean(0)
    def centered(divisor):
        z = delta - (D[a] - D[b])[None, :, None] / divisor
        return np.sqrt(((z ** 2) * votes[:, None, :]).sum(2)).sum(1)
    # The AISTATS repository divides mean model risk by the class count.
    amc = centered(classes)
    assert np.all(amc > 0)
    return dict(qbc_entropy=-entropy(votes, axis=1, base=2), qbc_margin=-margin,
                vma=clocks / (q + .01), sqrt_disagreement=clocks / (np.sqrt(q) + .01),
                sawade=clocks / (centered(1) + .01), amc=clocks / amc)


def verify(order, lo, hi, y, truth):
    """Rebuild full integer bounds and check every prefix, including stopping time."""
    L, U = lo.sum(0), hi.sum(0)
    assert len(set(order)) == len(order)
    unresolved = (L <= 0) & (U > 0)
    series = [int(unresolved.sum())]
    for i in order:
        assert 0 <= i < len(lo) and (hi[i, unresolved] > lo[i, unresolved]).any()
        L += y[i] - lo[i]
        U += y[i] - hi[i]
        assert np.all(L <= U)
        unresolved = (L <= 0) & (U > 0)
        series.append(int(unresolved.sum()))
    assert not unresolved.any() and np.array_equal(L > 0, truth)
    assert len(order) == 0 or series[-2] > 0
    digest = hashlib.sha256(np.stack((L, U)).astype('<i8').tobytes()).hexdigest()
    return series, digest, np.flatnonzero(L > 0).tolist()


def replay(task, old_runs):
    vals = prior.finite.prepare(task, 10, 'fine-coarse', 'joint')
    lo, hi, y, ident, a, b, names, ok, keys, pred, rule, old_rule, old, families = vals
    n, m = pred.shape
    L, U = lo.sum(0), hi.sum(0)
    j = np.flatnonzero((L <= 0) & (U > 0))
    pool = np.flatnonzero((hi[:, j] > lo[:, j]).any(1))
    z = pred[pool]
    assert not old[pool].any()
    _, labels = np.unique(rule[:-1], axis=0, return_inverse=True)
    coarse = np.r_[labels, -1][z]
    classes = int(labels.max()) + 1
    assert (coarse >= 0).all() and np.all(np.ptp(coarse, axis=1) > 0)
    ties = [prior.audit.priority(task, s, n)[pool] for s in SEEDS]
    chosen, curve = public_calibration(coarse, classes, ties)
    eps_rows = []
    for e, scores in curve.items():
        eps_rows.append(dict(board=task, pool=len(pool), epsilon=e, selected=int(e == chosen),
                             success_avg=float(np.mean(scores)) if scores else '',
                             **{f'seed_{s}':scores[k] if scores else '' for k, s in enumerate(SEEDS)}))

    low = lo[np.ix_(pool, j)]
    w = (hi[np.ix_(pool, j)] - low) // 1000
    r0, s0 = (-L[j]) // 1000 + 1, (U[j] + 999) // 1000
    assert np.array_equal(w.sum(0), r0 + s0 - 1)
    weight = ok[pool].astype(float)
    weight /= weight.sum(1, keepdims=True)
    scores = rule[z].astype('i4')
    proxy = np.einsum('ijk,ik->ij', scores, weight)
    gain = scores[:, a[j], :] - scores[:, b[j], :] - ((low + 10) // 1000)[:, :, None]
    metrics = prior.old_metrics(proxy) if len(pool) else {}
    idx = np.arange(len(pool))
    rows, traces = [], []
    for seed, tie in zip(SEEDS, ties):
        clocks = np.random.default_rng(seed).exponential(size=len(pool))
        fixed = fixed_priorities(coarse, classes, clocks)
        fixed.update({k:-v for k, v in metrics.items()})
        fixed.update(id_active=idx, random_active=tie,
                     diversity=-(z[:, :, None] != z[:, None, :]).sum((1, 2)))
        if len(pool):
            for k in ('lcmd','maxdist'):
                fixed[k] = prior.distance_order(proxy, tie, k == 'lcmd').argsort()
        for method in METHODS:
            eps = chosen if method == 'selector_vote' else .46 if method == 'selector_fixed' else None
            gamma = (1 - eps) / eps if eps else None
            post = np.full(m, 1. / m)
            taken = np.zeros(len(pool), bool)
            order, paid_labels = [], []
            r, s = r0.copy(), s0.copy()
            while True:
                live = np.flatnonzero((r > 0) & (s > 0))
                if not len(live):
                    break
                eligible = np.flatnonzero((w[:, live] > 0).any(1) & ~taken)
                assert len(eligible)
                if method == 'width':
                    priority = -w[np.ix_(eligible, live)].sum(1)
                elif method == 'product':
                    g = gain[eligible][:, live, :]
                    h = w[np.ix_(eligible, live)][:, :, None] - g
                    after = np.maximum(0, r[live, None] - g) * np.maximum(0, s[live, None] - h)
                    priority = np.einsum('ijk,ik->i', after, weight[eligible])
                elif method in SELECTORS:
                    priority = entropy_priority(coarse[eligible], post, classes, gamma)
                else:
                    priority = fixed[method][eligible]
                assert np.isfinite(priority).all()
                lex = idx if method in ID_TIES else tie
                u = eligible[np.lexsort((lex[eligible], priority))[0]]
                row = int(pool[u])
                taken[u] = True
                order.append(row)
                # The paid row is now allowed to reveal the new grade.
                key = int(keys[row])
                paid_labels.append(key)
                if method in SELECTORS:
                    post = prior.update(None, post, coarse[u], labels[key], gamma)
                actual = (y[row, j] - low[u]) // 1000
                assert np.array_equal(actual, gain[u, :, key])
                r -= actual
                s -= w[u] - actual

            series, digest, yes = verify(order, lo, hi, y, y.sum(0) > 0)
            reference = OLD_NAMES.get(method)
            same = ''
            if reference is not None:
                previous = old_runs[task, reference, 0 if method in ID_TIES else seed]
                same = int(order == previous)
                if method != 'selector_fixed':
                    assert same, (task, seed, method, order[:5], previous[:5])
            if method in SELECTORS and m == 2:
                assert order == old_runs[task, 'random_active', seed]
            key_fields = dict(board=task, method=method, seed=seed, paid=len(order))
            rows.append(dict(**key_fields, n=n, systems=m, pool=len(pool), pairs=len(a),
                open_start=len(j), open_end=series[-1], yes=len(yes), no=len(a)-len(yes),
                errors=0, verified=1, epsilon=eps, previous=reference,
                same_order=same, bounds_sha256=digest))
            traces.append(dict(**key_fields, rows=order, ids=ident[order].tolist(), fine_keys=paid_labels,
                               open_by_prefix=series, positive_pair_indices=yes, bounds_sha256=digest))
    return rows, traces, eps_rows


def save_csv(name, rows):
    with (ROOT / f'finite_more_{name}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(save=True):
    prior_file = PREV / 'results/stops.csv'
    with prior_file.open() as f:
        old_runs = {(x['board'], x['method'], int(x['seed'])):json.loads(x['ids'])
                    for x in csv.DictReader(f)}
    runs, traces, grid, summary = [], [], [], []
    for task in prior.tasks:
        a, b, c = replay(task, old_runs)
        runs.extend(a)
        traces.extend(b)
        grid.extend(c)
        means = {k:float(np.mean([z['paid'] for z in a if z['method'] == k])) for k in METHODS}
        summary.append(dict(board=task, pool=a[0]['pool'], **means))
        print(task, {k:round(v, 3) for k, v in means.items()}, flush=True)
    assert len(runs) == len(traces) == len(prior.tasks) * len(SEEDS) * len(METHODS)
    print('Verified',len(runs),'runs,',sum(z['paid'] for z in runs),'query steps. Fixed mismatches:',
          sum(z['same_order'] == 0 for z in runs if z['method'] == 'selector_fixed'))
    if not save:
        return
    save_csv('runs', runs)
    save_csv('summary', summary)
    save_csv('epsilon', grid)
    trace_path = ROOT / 'finite_more_trace.jsonl.gz'
    with trace_path.open('wb') as fp, gzip.GzipFile(fileobj=fp, mode='wb', mtime=0) as f:
        for row in traces:
            f.write((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode())
    inputs = [Path(__file__), PREV/'finite.py', PREV/'compare.py', prior_file, prior.F/'verify.py',
              prior.SRC/'aistats_picker.py', prior.SRC/'hara_query.py', prior.SRC/'tacl_methods.py',
              prior.SRC/'tacl_evaluate.py', Path(prior.audit.__file__), prior.OLD/'protocol.json']
    inputs.extend(prior.F/'data'/f'{task}.npz' for task in prior.tasks)
    products = [trace_path] + [ROOT/f'finite_more_{k}.csv' for k in ('runs','summary','epsilon')]
    manifest = dict(seeds=SEEDS, margin=10, direction='fine-coarse', kind='joint',
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    selector_repo='6aa57e5750153bccb04c9e96946b726d14f5d3f1',
                    hara_repo='33f6fab5f50d470bc2957a3ed1c4e86d94d82f5d',
                    inputs={str(p.relative_to(ROOT.parent)):sha(p) for p in inputs},
                    outputs={p.name:sha(p) for p in products})
    (ROOT/'finite_more_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
