"""Deterministic CPU 2PL-MAP item features for a fixed-budget revision replay."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / 'foldbench-20261212-comparison'
sys.path.insert(0, str(PREV))
import compare as base
import numpy as np
import sklearn
import scipy
from scipy.special import expit
from scipy.optimize import minimize

DIMS = (2, 5)
FIT_SEED = 42
L2 = 1.
SETTINGS = dict(maxiter=1200, ftol=1e-12, gtol=1e-6, maxcor=15, maxls=40)


def fit(old, d):
    """X[item,model]. Old responses alone determine this fit."""
    n, m = old.shape
    assert np.isin(old, [0, 1]).all()
    x, reverse, count = np.unique(old, axis=0, return_inverse=True, return_counts=True)
    count = count[:, None].astype(float)
    # Equal response rows have identical optimal conditional item parameters.
    # Scaling by sqrt(multiplicity) preserves the full-data prior and likelihood.
    root = np.sqrt(count)
    def unpack(p):
        ability = p[:m*d].reshape(m,d)
        ab = p[m*d:].reshape(len(x),d+1) / root
        return ability, ab[:, :d], ab[:, d:]
    def objective(p):
        theta, alpha, beta = unpack(p)
        z = alpha @ theta.T - beta
        loss = (count * (np.logaddexp(0., z) - x*z)).sum() + .5 * L2 * (p @ p)
        err = count * (expit(z) - x)
        grad_theta = err.T @ alpha
        grad_ab = np.column_stack((err @ theta, -err.sum(1))) / root
        grad = np.concatenate((grad_theta.ravel(), grad_ab.ravel())) + L2*p
        return float(loss), grad
    rng = np.random.default_rng(FIT_SEED)
    theta0 = rng.normal(0., .1, (m,d))
    beta0 = np.log((m - x.sum(1) + .5)/(x.sum(1) + .5))
    p0 = np.r_[theta0.ravel(), (np.column_stack((np.zeros((len(x),d)), beta0))*root).ravel()]
    # Independent directional derivative check, including both item parameters.
    u = rng.normal(size=p0.shape)
    u /= np.linalg.norm(u)
    probe = p0 + rng.normal(0., .1, p0.shape)
    diff = (objective(probe+1e-4*u)[0]-objective(probe-1e-4*u)[0])/2e-4
    err = abs(diff - objective(probe)[1] @ u)
    assert err < 1e-5, err
    start = objective(p0)[0]
    res = minimize(objective, p0, method='L-BFGS-B', jac=True, options=SETTINGS)
    theta, alpha, beta = unpack(res.x)
    ab = np.column_stack((alpha,beta))[reverse]
    z = ab[:, :d] @ theta.T - ab[:, d:]
    nll = float((np.logaddexp(0., z) - old*z).sum())
    pen = .5 * L2 * ((theta**2).sum() + (ab**2).sum())
    assert np.isclose(nll + pen, res.fun) and res.fun <= start + 1e-8
    assert res.success and np.isfinite(ab).all(), res.message
    return ab, theta, dict(n=n,systems=m,patterns=len(x),d=d,fit_seed=FIT_SEED,l2=L2,
            converged=int(res.success),iterations=res.nit,initial=start,objective=float(res.fun),
            train_ce=nll/(n*m),grad_inf=float(np.abs(res.jac).max()),grad_check=float(err),
            status=str(res.message),effective_rank=int(np.linalg.matrix_rank(ab-ab.mean(0),tol=1e-6)))


def plans(board, old, fits, arrays):
    """No loading of revised labels, keep flags or scores in this stage."""
    n, m = old.shape
    result = []
    for d in DIMS:
        start = time.perf_counter()
        ab, theta, meta = fit(old,d)
        key = f'{board}_d{d}'
        fits.append(dict(board=board,key=key,seconds=time.perf_counter()-start,**meta))
        arrays[key+'_alpha'] = ab[:, :d]
        arrays[key+'_beta'] = ab[:, d]
        arrays[key+'_theta'] = theta
        for seed in base.SEEDS:
            tie = base.audit.priority(board,seed,n)
            for pct in base.BUDGETS:
                k = (n*pct+99)//100
                start = time.perf_counter()
                ids, weights, pad = base.anchors(ab, k, seed, tie, 'tiny')
                elapsed = time.perf_counter()-start
                assert len(set(ids)) == len(ids) == k
                assert np.isclose(weights.sum(),1.) and (weights >= 0).all()
                assert not np.any(weights[k-pad:])
                result.append(dict(board=board,source=base.source_tag(board),
                    method=f'tiny_irt_d{d}',budget=pct,seed=seed,n=n,systems=m,paid=k,fit_key=key,
                    ids=ids.tolist(),weights=weights.tolist(),pad=pad,positive_weights=int((weights>0).sum()),
                    elapsed=elapsed))
    return result


def verify(values, rr):
    pub, y, new, keep = values
    arc = pub.arc
    old = arc.bits.astype('i8')
    n = len(old)
    t = old.sum(0)
    a,b = np.where((t[None,:]-t[:,None])*1000 > 10*n)
    assert sorted(zip(a,b)) == sorted(zip(arc.left,arc.right))
    same = arc.groups[:,a] == arc.groups[:,b]
    score = (1000*(new[:,a].astype('i8')-new[:,b])-10)*keep[:,None]
    lower = np.where(same,-10,-1010)
    upper = np.where(same,0 if pub.has_withdrawals else -10,990)
    assert (lower<=score).all() and (score<=upper).all()
    truth = score.sum(0)>0
    for r in rr:
        ids = np.array(r['ids'])
        unqueried = np.ones(n,bool)
        unqueried[ids] = False
        seen = score[ids].sum(0)
        yes = seen + lower[unqueried].sum(0)>0
        no = seen + upper[unqueried].sum(0)<=0
        assert not (yes & ~truth).any() and not (no & truth).any()
        assert (int(yes.sum()),int((yes|no).sum()),int(truth.sum()),len(a)) == (
                 r['yes'],r['decided'],r['flips'],r['eligible'])
        assert len(set(ids)) == len(ids) == r['paid'] == (n*r['budget']+99)//100


def score_plans(path, old, rr):
    values = base.development(path)
    pub, y, new, keep = values
    assert np.array_equal(pub.arc.bits,old) and pub.margin == 10
    if path.stem == 'wanli':
        assert not pub.has_withdrawals and keep.all()
    for r in rr:
        ids = np.array(r['ids'],int)
        w = np.array(r['weights'])
        start = time.perf_counter()
        native = w @ (new[ids] * keep[ids,None])
        r['elapsed'] += time.perf_counter()-start
        r.update(base.assess(*values,ids,native))
        # A diagnostic with positive-mass representatives only, at a smaller cost.
        z = ids[w>0]
        anchor_yes = pub.arc.lo.sum(0)+(y[z]-pub.arc.lo[z]).sum(0)>0
        r['yes_before_fill'] = int(anchor_yes.sum())
        assert r['yes_before_fill'] <= r['yes']
    verify(values,rr)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['source'],r['budget'],r['method']].append(r)
    out = []
    for (src,pct,method), rr in sorted(groups.items()):
        seed0 = [r for r in rr if r['seed']==0]
        totals = [sum(r['yes'] for r in rr if r['seed']==s) for s in base.SEEDS]
        def total(k):
            return sum(r[k] for r in seed0)
        def avg(k):
            vals = [r[k] for r in rr if r[k] is not None]
            return float(np.mean(vals)) if vals else None
        def sum_mean(k):
            return sum(r[k] for r in rr)/len(base.SEEDS)
        assert len(rr) == len(seed0)*len(base.SEEDS)
        out.append(dict(source=src,budget=pct,method=method,boards=len(seed0),
            paid=total('paid'),n=total('n'),eligible=total('eligible'),flips=total('flips'),
            yes=float(np.mean(totals)),yes_s0=totals[0],yes_s1=totals[1],yes_s2=totals[2],
            decided=sum_mean('decided'),avg_tau=avg('tau'),avg_mae=avg('mae'),
            native_tau=avg('native_tau'),native_mae=avg('native_mae'),
            avg_pad_total=sum_mean('pad'),positive_weights=sum_mean('positive_weights'),
            yes_before_fill=sum_mean('yes_before_fill')))
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csvout(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qa-only',action='store_true')
    args = parser.parse_args()
    paths = sorted(base.QA.glob('*.npz'))
    assert len(paths)==74
    if not args.qa_only:
        paths.append(ROOT/'wanli.npz')
    assert all(p.is_file() for p in paths)
    fits, arrays, results = [], {}, []
    with base.threadpool_limits(1):
        for i, path in enumerate(paths):
            # Freeze all 24 schedules for this board before opening its hidden fields.
            with np.load(path) as d:
                old = d['old'].astype(float)
            rr = plans(path.stem,old,fits,arrays)
            score_plans(path,old,rr)
            results.extend(rr)
            if (i+1)%10==0 or i<3 or i+1==len(paths):
                print(i+1,path.stem,len(old),len(rr),'schedules verified',flush=True)
    assert len(results)==len(paths)*len(DIMS)*len(base.SEEDS)*len(base.BUDGETS)
    assert len({(r['board'],r['method'],r['budget'],r['seed']) for r in results})==len(results)
    summary = summarize(results)
    products = [ROOT/f'tiny_{name}' for name in
                ('fit.csv','params.npz','runs.jsonl.gz','summary.csv')]
    csvout(products[0],fits)
    np.savez_compressed(products[1],**arrays)
    with products[2].open('wb') as fp, gzip.GzipFile(fileobj=fp,mode='wb',mtime=0) as f:
        for row in results:
            f.write((json.dumps(row,allow_nan=False,separators=(',',':'))+'\n').encode())
    csvout(products[3],summary)
    inputs = paths+[Path(__file__),PREV/'compare.py',base.SRC/'icml24_anchor.ipynb',
                    base.FRONT/'common.py',Path(base.audit.__file__),Path(base.oldrun.__file__)]
    report = dict(boards=len(paths),fits=len(fits),schedules=len(results),
                  pair_checks=sum(r['eligible'] for r in results),errors=0,dims=DIMS,
                  l2=L2,fit_seed=FIT_SEED,optimizer='L-BFGS-B',options=SETTINGS,
                  seeds=base.SEEDS,budgets=base.BUDGETS,margin=10,python=sys.version,
                  numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                  inputs={str(p.relative_to(ROOT.parent)):sha(p) for p in inputs},
                  outputs={p.name:sha(p) for p in products})
    (ROOT/'tiny_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print('verified',report['schedules'],report['pair_checks'],'pair checks')
    for r in summary:
        if r['budget']==50:
            print(r['source'],r['method'],r['yes'],r['flips'],r['decided'],r['avg_pad_total'])


if __name__ == '__main__':
    main()
