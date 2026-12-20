import argparse
import csv
import gzip
import json
import numpy as np
from experiment import HERE,audit,oldrun
from reuse import arrays_for
from gain import queue

MODES=('fixed_gain','pooled_gain','model_gain','focus_gain','posterior_gain')


def run(panel,scope,seeds,dev=False):
    path=HERE/'external'/('reuse-'+panel+'.npz')
    arc,truth=arrays_for(path,scope)
    with np.load(path) as f:
        y=f['revised'];o=f['old'];l,h=(o,np.ones_like(o)) if scope=='anonymous' else (f[scope+'_l'],f[scope+'_u'])
    name=('gain-dev-' if dev else 'gain-')+panel+'-'+scope
    mode_list=MODES if dev else (json.loads((HERE/'gain-freeze.json').read_text())['selected'],'fixed_gain','pooled_gain','focused_old','focused_fixed')
    detail=[]
    with gzip.open(HERE/'results'/(name+'.csv.gz'),'wt',newline='') as fp,gzip.open(HERE/'results'/(name+'.queues.csv.gz'),'wt',newline='') as fq:
        w=csv.writer(fp);q=csv.writer(fq)
        w.writerow(['board','rows','models','pairs','flips','seed','method','budget','paid','confirmed','decided'])
        q.writerow(['board','seed','method','budget','order'])
        for seed in range(seeds):
            board='IFBench-panel-'+panel;n,m=o.shape
            tie=audit.priority(board,seed,n)
            for mode in dict.fromkeys(mode_list):
                order=queue(arc,l,h,lambda ids:y[ids].copy(),tie,mode)
                flips,stop=oldrun.decisions(arc,truth,order);total=int(flips.sum())
                detail.append([mode,seed,total,int(stop[flips].sum()),n])
                for b in [10,20,50,75,90,100]:
                    k=oldrun.budget(n,b)
                    w.writerow([board,n,m,len(flips),total,seed,mode,b,k,int((flips&(stop<=k)).sum()),int((stop<=k).sum())]);q.writerow([board,seed,mode,b,' '.join(map(str,order[:k]))])
    return detail

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('panel');a.add_argument('--dev',action='store_true');a.add_argument('--seeds',type=int,default=16);arg=a.parse_args()
    for tag in (['cross'] if arg.dev else ['anonymous','single','cross']):
        out=run(arg.panel,tag,arg.seeds,arg.dev)
        print(arg.panel,tag,{m:round(100*sum(v[3]/v[4] for v in out if v[0]==m)/sum(v[2] for v in out if v[0]==m),4) for m in dict.fromkeys(r[0] for r in out)})
