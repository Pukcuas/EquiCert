"""Check exact shared maxima at B50 on the supplementary IFBench contracts."""
import csv
import json
from pathlib import Path
import numpy as np
from ceiling import ceiling
from experiment import HERE,audit,oldrun
from reuse import arrays_for
from selection import select
from policies import Review


if __name__=='__main__':
    rows=[]
    for panel in ('A','B','C'):
        for tag in ('anonymous','single','cross'):
            a,y=arrays_for(HERE/'external'/('reuse-'+panel+'.npz'),tag)
            k=oldrun.budget(len(y),50);order=select(a,Review(y),audit.priority('IFBench-panel-'+panel,0,len(y)),k,'focus_forecast')
            individual,lb,ub,ids,status=ceiling(a,y,order,20)
            rows.append(dict(panel=panel,contract=tag,flips=int((y.sum(0)>0).sum()),individual=individual,feasible=lb,upper=ub,status=status,indices=ids.tolist()))
    (HERE/'results/panel-oracles.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['panel'],r['contract'],r['feasible'],r['upper']) for r in rows])
