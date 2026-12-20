"""Sensitivity to blank answers and the same short model name in an earlier panel."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import tempfile
import shutil
import numpy as np
import reuse
import prepare_external as prep
from experiment import HERE,audit,oldrun
from policies import Review,adaptive
from gain import queue


def analyze(stage):
    panels={p:json.loads((HERE/'external'/('reuse-'+p+'-inputs.json')).read_text()) for p in ('A','B','C')}
    prior={m.split('--')[-1].lower() for p in ('A','B') for m in panels[p]['roster'] if m not in panels[p]['excluded']}
    zeros=[];aliases=[];picked=[];nonempty={}
    for p in ('A','B','C'):
        folder=HERE/'external/raw'/('ifbench' if p=='A' else 'ifbench-'+p.lower())
        for m in panels[p]['roster']:
            if m in panels[p]['excluded']:continue
            with gzip.open(folder/(m+'-strict.jsonl.gz'),'rt') as f:
                count=sum(bool(json.loads(l)['response'].strip()) for l in f)
            nonempty[p+'/'+m]=count
            if not count:zeros.append([p,m])
            if p=='C':
                if m.split('--')[-1].lower() in prior:aliases.append(m)
                elif count:picked.append(m)
    with tempfile.TemporaryDirectory(prefix='alias-check-') as tmp:
        other=Path(tmp);(other/'external').mkdir()
        original=reuse.HERE;reuse.HERE=other;prep.HERE=other
        reuse.make_panel(stage,'C',picked);reuse.HERE=original;prep.HERE=original
        path=HERE/'external/robust-C.npz';shutil.copyfile(other/'external/reuse-C.npz',path)
    a,true=reuse.arrays_for(path,'cross')
    with np.load(path) as d:l,h,y=d['cross_l'],d['cross_u'],d['revised']
    rows=[]
    for seed in range(16):
        tie=audit.priority('IFBench-panel-C',seed,len(y))
        for m in ('focus_gain','candidate','focused_fixed','pooled_gain'):
            order=adaptive(a,Review(true),tie,'candidate') if m=='candidate' else queue(a,l,h,lambda ids:y[ids].copy(),tie,m)
            f,s=oldrun.decisions(a,true,order);rows.append([seed,m,int(f.sum()),float(s[f].mean()),*[int((f&(s<=oldrun.budget(len(y),p))).sum()) for p in (50,75,90)]])
    with (HERE/'results/alias-sensitivity.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['seed','method','flips','mean_first_rows','B50','B75','B90']);wr.writerows(rows)
    result={'blank_all_rows':zeros,'C_basename_overlap':aliases,'C_size':len(picked),'nonempty_answers':nonempty}
    (HERE/'results/response-coverage.json').write_text(json.dumps(result,indent=2)+'\n')
    print(zeros,aliases,len(picked),[r[1:4] for r in rows[:4]])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',type=Path);a=ap.parse_args();analyze(a.stage)
