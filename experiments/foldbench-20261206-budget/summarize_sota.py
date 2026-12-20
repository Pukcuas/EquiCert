"""Summaries in counts of eligible, true and certified model-pair reversals."""
import csv
import gzip
import json
from collections import defaultdict
import numpy as np
from experiment import HERE,OLD

R=HERE/'results'


def reader(path):
    with (gzip.open(path,'rt') if path.name.endswith('.gz') else path.open()) as f:return list(csv.DictReader(f))


def group(r):
    return r['board'].split('-')[0] if r['board'].startswith(('mmlu-','platinum-','chaos-','nq301-')) else r['board']


def summarize():
    tables=[]
    for f in sorted(R.glob('*.csv.gz')):
        if any(x in f.name for x in ['.queues.','first-confirmation','development.']):continue
        name=f.name.replace('.csv.gz','');allrows=reader(f)
        if not allrows or 'confirmed' not in allrows[0]:continue
        by=defaultdict(list);sizes=defaultdict(dict)
        for d in allrows:
            idx=group(d);b=d['board'];sizes[idx][b]=[int(d['pairs']),int(d['flips'])]
            by[(idx,d['method'],int(d['budget']),int(d['seed']))].append(int(d['confirmed']))
        method=defaultdict(list)
        for (idx,m,b,seed),v in by.items():method[(idx,m,b)].append(sum(v))
        for (idx,m,b),v in method.items():
            n,flips=np.array(list(sizes[idx].values())).sum(0)
            tables.append([name,idx,m,b,int(n),int(flips),float(np.mean(v)),min(v),max(v),len(v)])
    with (R/'summary.csv').open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['run','source','method','budget','eligible','flips','mean_confirmed','min','max','seeds']);w.writerows(tables)


def paired():
    current=reader(R/'main.csv.gz')
    prior=[]
    for f in ['main-seeds.csv.gz','main-fisher.csv.gz','main-controls.csv.gz']:
        prior+=reader(OLD/'results'/f)
    data=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));truth=defaultdict(dict)
    for d in current+prior:
        if int(d['budget'])!=50:continue
        src=group(d);b=d['board'];m=d['method']
        data[src][m][b].append(int(d['confirmed']));truth[src][b]=int(d['flips'])
    rng=np.random.default_rng(20261206);out=[]
    for src in ('mmlu','platinum'):
        b=sorted(truth[src]);f=np.array([truth[src][k] for k in b])
        single={}
        for m,boards in data[src].items():
            single[m]=np.array([np.mean(boards[k]) if k in boards else 0. for k in b])
        ours=single.pop('focus_forecast')
        for label,competitors in [('previous',['no_direction']),('strongest_including_ablations',list(single)),
                                  ('strongest_prior_controls',[m for m in single if m not in ('focus','extrapolate','sawade_pps','margin_only','no_direction')])]:
            mat=np.vstack([single[m] for m in competitors])
            which=mat.sum(1).argmax();sample=rng.multinomial(len(b),np.full(len(b),1/len(b)),size=10000)
            den=sample@f;delta=sample@ours-(mat@sample.T).max(0);valid=den>0
            lo,hi=np.percentile(100*delta[valid]/den[valid],[2.5,97.5])
            out.append([src,label,competitors[which],int(f.sum()),ours.sum(),mat.sum(1)[which],100*(ours.sum()-mat.sum(1)[which])/f.sum(),lo,hi,int(valid.sum())])
    with (R/'paired.csv').open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['source','comparison','control','flips','ours','control_count','delta_pp','low95_pp','high95_pp','valid_bootstraps']);w.writerows(out)


if __name__=='__main__':summarize();paired()
