"""Rebuild available source packages, replay all registered queues and solve independent upper bounds."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from common import HERE
from external_eval import ALL

def ready(raw,task):
    spec=json.loads((HERE/'source-freeze.json').read_text())
    if task.startswith('trec'):
        yy=task[-2:]
        for r in spec['sigir_files']:
            if '/trec-dl-20'+yy+'/' not in r['path'] and not (yy=='19' and r['path'].startswith('judgments/')):continue
            p=raw/'sigir-parts'/r['path']
            if not p.is_file() or p.stat().st_size!=r['size']:return False
    else:
        for m in spec['helm'][task]:
            for suffix,head in [('.instances','.instance-head'),('.json','.json.hdr')]:
                f=task+'-'+m
                stored=raw/'helmraw/stored'/(f+suffix+'.gz');header=raw/'helmraw'/(f+head)
                if not stored.is_file() or not header.is_file():return False
                md5=base64.b64encode(hashlib.md5(stored.read_bytes()).digest()).decode()
                if 'md5='+md5 not in header.read_text():return False
    return True

def evaluate(command):
    print('start',*command,flush=True)
    subprocess.run([sys.executable,*command],cwd=HERE,check=True)
    print('done',*command,flush=True)

def pipeline(raw,task,seconds):
    evaluate(['build_external.py',str(raw),task])
    for name in [v for v in ALL if v.split('-')[0]==task]:
        evaluate(['external_eval.py',name])
        evaluate(['external_eval.py',name,'--oracle',str(seconds)])
        if task in ('trec19','trec20','quac','narrative') and name.split('-')[-1] not in ('min','max'):
            for margin in (0,20):
                evaluate(['external_eval.py',name,'--margin',str(margin),'--seeds','1','--budgets','50','--methods','pack_width,focus_forecast,candidate,no_direction,active_width,posterior'])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('--tasks',nargs='+',default=['trec19','trec20','quac','narrative','babi3','babi15']);ap.add_argument('--wait',action='store_true');ap.add_argument('--seconds',type=float,default=40);args=ap.parse_args();raw=args.raw.resolve()
    pending=set(args.tasks);active={};fail=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        while pending or active:
            for task in list(active):
                if active[task].done():
                    try:active[task].result()
                    except Exception as e:fail.append(task);print('ERROR',task,e,flush=True)
                    del active[task]
            for task in args.tasks:
                if task in pending and len(active)<2 and ready(raw,task):
                    pending.remove(task);active[task]=pool.submit(pipeline,raw,task,args.seconds)
            if pending and not args.wait and not active:raise RuntimeError('Missing or unverified source files: '+','.join(sorted(pending)))
            if pending or active:time.sleep(2 if active else 5)
    if fail:raise RuntimeError(fail)
