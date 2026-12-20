"""NeurIPS 2025 BenchPred estimators conditional on existing paid item schedules."""
from pathlib import Path
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent/'foldbench-20261212-comparison'
sys.path.insert(0,str(PREV))
import compare as base
import numpy as np
import scipy
import sklearn
from sklearn.linear_model import Ridge, RidgeCV

ROUTES = [ROOT/'routes.jsonl.gz',ROOT/'routes_external.jsonl.gz']
PLANNERS = ('uniform','pack_width')
ESTIMATORS = ('sample_mean','rsl','aipw','rsl_drop_self','aipw_drop_self','common')
SEEDS, BUDGETS = base.SEEDS, base.BUDGETS


def regress(old, ids, paid, check=False):
    """Old item x source-model table and paid item x target-model table only."""
    n, m = old.shape
    k = len(ids)
    assert paid.shape == (k,m) and 1<k<n and m>2
    rest = np.ones(n,bool)
    rest[ids] = False
    sample = old[ids]
    target = old.mean(0)
    def learn(cols, y):
        # Eq. 14. The observations for the ridge fit are source models.
        model = RidgeCV().fit(sample[:,cols].T,target[cols])
        score = model.predict(y.T)
        return score, float(model.alpha_)
    def adjust(cols, y):
        # Eq. 20-21. The observations are paid items. Independent ridge targets
        # use the same design and regularizer, so the solves can be batched.
        train = sample[:,cols]
        model = Ridge(alpha=10).fit(train,y)
        f_paid = model.predict(train).mean(0)
        f_rest = model.predict(old[rest][:,cols]).mean(0)
        result = y.mean(0) + (f_rest-f_paid)/(1+k/(n-k))
        # With a linear g, the intercept cancels and this is a control variate.
        simple = y.mean(0) + model.coef_ @ (target[cols]-train.mean(0))
        np.testing.assert_allclose(result,simple,rtol=1e-9,atol=1e-10)
        return result
    all_cols = np.arange(m)
    rsl, alpha = learn(all_cols,paid)
    aipw = adjust(all_cols,paid)
    rsl_drop, aipw_drop, drop_alpha = np.zeros((3,m))
    for j in range(m):
        other = all_cols[all_cols!=j]
        y = paid[:,j:j+1]
        value, drop_alpha[j] = learn(other,y)
        rsl_drop[j] = value[0]
        aipw_drop[j] = adjust(other,y)[0]
        if check:
            assert np.isclose(aipw[j],adjust(all_cols,y)[0],atol=1e-10,rtol=1e-9)
    return dict(sample_mean=(paid.mean(0),None),rsl=(rsl,alpha),aipw=(aipw,10.),
                rsl_drop_self=(rsl_drop,drop_alpha.tolist()),aipw_drop_self=(aipw_drop,10.),
                common=(target+(paid-sample).mean(0),None))


def schedules():
    books = defaultdict(list)
    for path in ROUTES:
        with gzip.open(path,'rt') as f:
            for line in f:
                r = json.loads(line)
                if r['method'] not in PLANNERS or r['board'].startswith('wanli-'):
                    continue
                assert r['archive']=='full'
                books[r['board']].append(r)
    assert set(books)=={p.stem for p in base.QA.glob('*.npz')}|{'wanli'}
    expected = {(m,s,b) for m in PLANNERS for s in SEEDS for b in BUDGETS}
    for rr in books.values():
        assert len(rr)==len(expected)
        assert {(r['method'],r['seed'],r['budget']) for r in rr}==expected
    return books


def replay(path, rows):
    values = base.development(path)
    pub, y, new, keep = values
    old = pub.arc.bits.astype(float)
    n,m = old.shape
    out = []
    for r in rows:
        ids = np.asarray(r['ids'],int)
        assert n==r['n'] and r['paid']==len(ids)==len(set(ids))==(n*r['budget']+99)//100
        if r['method']=='uniform':
            tie = base.audit.priority(path.stem,r['seed'],n)
            assert np.array_equal(ids,tie.argsort()[:len(ids)])
        # Neither unobserved grades nor hidden outcomes enter regress().
        paid = (new[ids]*keep[ids,None]).astype(float)
        forecasts = regress(old,ids,paid,check=r['seed']==0 and r['budget']==50)
        # Verifier and evaluator run only after every forecast has been formed.
        ref = base.assess(*values,ids,None)
        for field in ('eligible','flips','yes','decided','mae','tau'):
            assert ref[field]==r[field], (path.stem,field,ref[field],r[field])
        gold = (new*keep[:,None]).sum(0)
        for name,(pred,alpha) in forecasts.items():
            assert pred.shape==(m,) and np.isfinite(pred).all()
            mae = float(np.abs(pred-gold/n).mean())
            tau = base.corr(pred,gold)
            if name=='common':
                assert np.isclose(mae,ref['mae'],rtol=0,atol=1e-12)
                tau = ref['tau']  # original integer ranking preserves exact ties
            out.append(dict(board=path.stem,source=r['source'],planner=r['method'],method=name,
                      budget=r['budget'],seed=r['seed'],archive='full',n=n,paid=len(ids),systems=m,
                      eligible=ref['eligible'],flips=ref['flips'],yes=ref['yes'],decided=ref['decided'],
                      mae=ref['mae'],tau=ref['tau'],native_mae=mae,native_tau=tau,
                      outside=int(((pred<0)|(pred>1)).sum()),ids=ids.tolist(),alpha=alpha,
                      predictions=pred.tolist()))
    return out


def summarize(rr):
    groups = defaultdict(list)
    for row in rr:
        groups[row['source'],row['budget'],row['planner'],row['method']].append(row)
    summary = []
    for (source,budget,planner,name), rows in sorted(groups.items()):
        base_rows = [r for r in rows if r['seed']==0]
        def total(k):
            return sum(r[k] for r in base_rows)
        def mean(k):
            vals = [r[k] for r in rows if r[k] is not None]
            return float(np.mean(vals)) if vals else None
        assert len(rows)==len(base_rows)*len(SEEDS)
        summary.append(dict(source=source,budget=budget,planner=planner,method=name,boards=len(base_rows),
                paid=total('paid'),n=total('n'),eligible=total('eligible'),flips=total('flips'),
                yes=sum(r['yes'] for r in rows)/len(SEEDS),decided=sum(r['decided'] for r in rows)/len(SEEDS),
                native_mae=mean('native_mae'),native_tau=mean('native_tau'),
                valid_native_tau=sum(r['native_tau'] is not None for r in rows),
                avg_mae=mean('mae'),avg_tau=mean('tau'),outside=sum(r['outside'] for r in rows),
                **{f'mae_s{s}':float(np.mean([r['native_mae'] for r in rows if r['seed']==s])) for s in SEEDS}))
    return summary


def table(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(save=True):
    books = schedules()
    rows, files = [], []
    with base.threadpool_limits(1):
        for board, schedules_ in sorted(books.items()):
            path = (ROOT if board=='wanli' else base.QA)/(board+'.npz')
            files.append(path)
            rows.extend(replay(path,schedules_))
            if len(files)%15==0:
                print('verified',len(files),'boards',len(rows),'forecasts',flush=True)
    assert len(rows)==len(books)*len(PLANNERS)*len(SEEDS)*len(BUDGETS)*len(ESTIMATORS)
    assert len({(r['board'],r['planner'],r['method'],r['seed'],r['budget']) for r in rows})==len(rows)
    metrics = summarize(rows)
    for r in metrics:
        if r['budget']==50:
            print(r['source'],r['planner'],r['method'],round(100*r['native_mae'],4),r['yes'])
    if not save:
        return
    table('predictor_summary.csv',metrics)
    table('predictor.csv',[{k:v for k,v in r.items() if k not in ('ids','alpha','predictions')} for r in rows])
    with (ROOT/'predictor.jsonl.gz').open('wb') as fp, gzip.GzipFile(fileobj=fp,mode='wb',mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode())
    files.extend(ROUTES+[Path(__file__),PREV/'compare.py',base.FRONT/'common.py',
                         Path(base.audit.__file__),Path(base.oldrun.__file__)])
    output = [ROOT/x for x in ('predictor.csv','predictor_summary.csv','predictor.jsonl.gz')]
    report = dict(boards=len(books),schedules=len(rows)//len(ESTIMATORS),forecasts=len(rows),
        certificate_pair_checks=sum(r['eligible'] for r in rows if r['method']=='rsl'),
        planners=PLANNERS,estimators=ESTIMATORS,seeds=SEEDS,budgets=BUDGETS,
        sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__,python=sys.version,
        rsl_params=RidgeCV().get_params(),aipw_alpha=10.,
        inputs={str(p.relative_to(ROOT.parent)):sha(p) for p in files},outputs={p.name:sha(p) for p in output})
    (ROOT/'predictor_manifest.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
