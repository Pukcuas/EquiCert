"""Reuse already paid strict checks under the published IFBench loose transformation."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from experiment import HERE, audit, oldrun, compare
from policies import Archive
from prepare_external import groups,records,save_raw
from public_test import BUDGETS


def variants(raw):
    lines=raw.split('\n')
    trimmed=['\n'.join(chunk).strip() for chunk in (lines[1:],lines[:-1],lines[1:-1])]
    candidates=[raw]+trimmed
    return {s for s in candidates+[t.replace('*','') for t in candidates] if s.strip()}


def reuse_bounds(responses, strict_bits, shared):
    if shared:
        cache={}
        for text, bits in zip(responses, strict_bits):
            if text in cache and cache[text]!=bits:
                raise ValueError('Conflicting old strict traces for identical answers')
            cache[text]=bits
    lo=[];hi=[]
    for text,bits in zip(responses,strict_bits):
        table=cache if shared else {text:bits}
        texts=variants(text)
        known=[table[v] for v in texts if v in table]
        # Each instruction independently accepts any passing transformed text.
        yes=bool(known) and all(any(vec[k] for vec in known) for k in range(len(bits)))
        unknown=any(v not in table for v in texts)
        lo.append(int(yes));hi.append(int(yes or unknown))
    return lo,hi


def make_panel(stage,name,models):
    t0=time.monotonic()
    official=records((stage/'ifbench-prompts.jsonl').read_bytes());ids=[r['prompt'] for r in official];assert len(set(ids))==294
    source=stage/('ifbench' if name=='A' else 'ifbench-'+name.lower())
    tables=[];inputs=[];excluded=[]
    for model in models:
        pair={}
        for tag in ('strict','loose'):
            filename=model+'-'+tag+'.jsonl';f=source/filename
            if not f.exists():continue
            raw=f.read_bytes()
            if name!='A':
                inputs.append(dict(model=model,tag=tag,**save_raw(raw,HERE/'external/raw'/('ifbench-'+name.lower())/(filename+'.gz'))))
            rows=records(raw);idx={r['prompt']:r for r in rows}
            if len(rows)==len(idx)==len(ids) and set(idx)==set(ids):pair[tag]=idx
        if len(pair)!=2:
            excluded.append(model)
            continue
        for prompt,origin in zip(ids,official):
            a,b=pair['strict'][prompt],pair['loose'][prompt]
            assert a['response']==b['response']
            assert a['instruction_id_list']==b['instruction_id_list']==origin['instruction_id_list']
            assert all(len(x['follow_instruction_list'])==len(origin['instruction_id_list']) and x['follow_all_instructions']==all(x['follow_instruction_list']) for x in (a,b))
        tables.append((model,pair))
    assert tables
    old=[];new=[];labels=[];single_l=[];single_u=[];cross_l=[];cross_u=[]
    for prompt in ids:
        # This stage sees only the archived old record. Collect new labels
        # separately after computing both public envelopes.
        previous=[v['strict'][prompt] for _,v in tables]
        answers=[v['response'] for v in previous]
        checks=[tuple(v['follow_instruction_list']) for v in previous]
        lo1,hi1=reuse_bounds(answers,checks,False);lo2,hi2=reuse_bounds(answers,checks,True)
        single_l.append(lo1);single_u.append(hi1);cross_l.append(lo2);cross_u.append(hi2)
        labels.append(groups(answers));old.append([all(v) for v in checks])
        new.append([v['loose'][prompt]['follow_all_instructions'] for _,v in tables])
    arrays={k:np.array(v,dtype='i1') for k,v in dict(old=old,revised=new,single_l=single_l,single_u=single_u,cross_l=cross_l,cross_u=cross_u).items()}
    data=dict(**arrays,groups=np.array(labels,dtype='i2'),names=np.array([m for m,_ in tables]),ids=np.array([hashlib.sha256(s.encode()).hexdigest() for s in ids]))
    assert np.all(arrays['single_l']<=arrays['cross_l']) and np.all(arrays['cross_u']<=arrays['single_u'])
    output=HERE/'external'/('reuse-'+name+'.npz');np.savez_compressed(output,**data)
    y=arrays['revised']
    metrics={}
    for tag,lo,hi in [('anonymous',arrays['old'],np.ones_like(y)),('single',arrays['single_l'],arrays['single_u']),('cross',arrays['cross_l'],arrays['cross_u'])]:
        metrics[tag]={'exact_cells':int((lo==hi).sum()),'invalid_cells':int(((lo>y)|(hi<y)).sum()),'unknown_cells':int((lo!=hi).sum())}
    result={'roster':models,'models':len(tables),'n':len(ids),'cells':int(y.size),'excluded':excluded,'contracts':metrics,'inputs':inputs,'elapsed_prepare_includes_io_s':time.monotonic()-t0}
    (HERE/'external'/('reuse-'+name+'-inputs.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result


def arrays_for(path,tag,margin=10):
    with np.load(path) as f:
        o=f['old'].astype('i4');y=f['revised'].astype('i4');groups=f['groups']
        l,h=(o,np.ones_like(o)) if tag=='anonymous' else (f[tag+'_l'].astype('i4'),f[tag+'_u'].astype('i4'))
    a,b=audit.pairs(o,margin);d=groups[:,a]!=groups[:,b]
    lo=np.where(d,1000*(l[:,a]-h[:,b])-margin,-margin)
    hi=np.where(d,1000*(h[:,a]-l[:,b])-margin,-margin)
    old=o[:,a]-o[:,b];truth=1000*(y[:,a]-y[:,b])-margin
    if np.any(lo>truth) or np.any(hi<truth):raise ValueError('Published outcomes contradict contract')
    return Archive(o,d,old,1000*old-margin,lo,hi,groups,a,b),truth


def run_panel(name):
    path=HERE/'external'/('reuse-'+name+'.npz')
    record=json.loads((HERE/'external'/('reuse-'+name+'-inputs.json')).read_text())
    if any(item['invalid_cells'] for item in record['contracts'].values()):
        print('Excluded from conditional comparisons',name,record['contracts']);return
    methods=['focus_forecast','no_direction','margin_only','active_width','candidate','sawade_pps','answers','old_bits','entropy','second_moment','uniform']
    for tag in ('anonymous','single','cross'):
        compare([('IFBench-panel-'+name,path)],methods,((10,20,50,75,90,100) if name=='C' else BUDGETS),16,'reuse-'+name+'-'+tag+'.csv.gz',loader=lambda p,m:arrays_for(p,tag,m))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',type=Path);ap.add_argument('panel',choices=['A','B','C']);a=ap.parse_args()
    model_list=json.loads((HERE/'external-freeze.json').read_text())['ifbench']['roster'] if a.panel=='A' else json.loads((HERE/('reuse-freeze.json' if a.panel=='B' else 'gain-freeze.json')).read_text())['models']
    rec=make_panel(a.stage,a.panel,model_list)
    print({k:rec[k] for k in ['models','excluded','contracts']},flush=True)
    run_panel(a.panel)
