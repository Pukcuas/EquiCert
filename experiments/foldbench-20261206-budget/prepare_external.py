"""Build aligned, portable score matrices from fixed public grading releases."""
import argparse
import gzip
import hashlib
import io
import json
import shutil
from decimal import Decimal
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def hash_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def save_raw(raw, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('wb') as fp, gzip.GzipFile(fileobj=fp,mode='wb',mtime=0) as gz:
        gz.write(raw)
    return {'path':str(dest.relative_to(HERE)), 'sha256':hash_bytes(raw),'bytes':len(raw)}


def records(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def git_verify(raw, sha):
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==sha


def groups(values):
    keys={v:i for i,v in enumerate(dict.fromkeys(values))}
    return [keys[v] for v in values]


def instruction(stage, name, frozen):
    dest=HERE/'external'
    config=frozen['ifeval_en' if name=='mife-en' else 'ifbench']
    roster=[j['model'] for j in config['roster']] if name=='mife-en' else config['roster']
    raw=(stage/(name+'-prompts.jsonl')).read_bytes()
    git_verify(raw,{'mife-en':'4c8828aea1532468a6825a9b45b1ed01bb0170e4','ifbench':'1ba17107c6e8fc0cfaf4e11fa4d73486223b894a'}[name])
    prompt_receipt=save_raw(raw,dest/'raw'/name/'official-input.jsonl.gz')
    prompts=records(raw)
    ids=[r['prompt'] for r in prompts]
    expected=len(ids)
    assert len(set(ids))==expected
    tables=[];raw_meta=[];excluded=[]
    for i,m in enumerate(roster):
        pair=[];reason=None
        for t in ('strict','loose'):
            f=stage/name/(m+'-'+t+'.jsonl')
            if not f.exists():
                reason=f'{t} source file unavailable (recorded download failure)'
                continue
            raw=f.read_bytes()
            if name=='mife-en':
                git_verify(raw,config['roster'][i][t]['sha'])
            entry=save_raw(raw,dest/'raw'/name/(m+'-'+t+'.jsonl.gz'))
            entry.update(model=m,grade=t);raw_meta.append(entry)
            rs=records(raw)
            idx={r['prompt']:r for r in rs}
            if len(idx)!=len(rs) or set(idx)!=set(ids):
                reason=f'{t} has {len(rs)} records, {len(idx)} unique, {len(set(idx)&set(ids))}/{expected} registered prompts'
            pair.append(idx)
        if reason:
            excluded.append({'model':m,'reason':reason})
            continue
        strict,loose=pair
        for unit, prompt in enumerate(ids):
            a,b=strict[prompt],loose[prompt]
            assert a['response']==b['response'] and a['instruction_id_list']==b['instruction_id_list']==prompts[unit]['instruction_id_list']
            for row in (a,b):
                assert isinstance(row['follow_all_instructions'],bool)
                assert row['follow_all_instructions']==all(row['follow_instruction_list'])
        tables.append((m,strict,loose))
    assert len(tables)>=2
    old=np.array([[a[k]['follow_all_instructions'] for _,a,b in tables] for k in ids],dtype='i1')
    new=np.array([[b[k]['follow_all_instructions'] for _,a,b in tables] for k in ids],dtype='i1')
    labels=np.array([groups([a[k]['response'] for _,a,b in tables]) for k in ids],dtype='i2')
    same=labels[:,:,None]==labels[:,None,:]
    eq_conflicts=int(np.count_nonzero(np.triu(same & (new[:,:,None]!=new[:,None,:]),k=1)))
    violations=int(np.count_nonzero(old>new))
    # The bound contract must apply to every model pair and every row.
    # A failure invalidates the stronger contract for the entire board.
    np.savez_compressed(dest/(name+'.npz'),names=np.array([m for m,_,_ in tables]),ids=np.array([hash_bytes(k.encode()) for k in ids]),old=old,revised=new,groups=labels,monotone=violations==0,same_consistent=eq_conflicts==0)
    return {'registered':len(roster),'included':[m for m,_,_ in tables],'excluded':excluded,'rows':expected,'strict_pass_loose_fail':violations,'same_response_conflicts':eq_conflicts,'official_input':prompt_receipt,'files':raw_meta}


def normalized(pref):
    if pref is None:return None
    if pref==0:return Decimal('0.5')  # AlpacaEval exact tie encoding
    assert 1<=pref<=2
    return Decimal(pref)-1


def alpaca(stage):
    dest=HERE/'external';roster=json.loads((stage/'alpaca-download.json').read_text())
    by_model=[];meta=[];universe=set();excluded=set();identity_mismatch=[]
    for model in roster:
        tabs=[]
        for tag in ('old','new'):
            raw=(stage/'alpaca-files'/(model['model']+'-'+tag+'.json')).read_bytes()
            git_verify(raw,model[tag]['sha'])
            rec=save_raw(raw,dest/'raw'/'alpaca'/(model['model']+'-'+tag+'.json.gz'))
            rec.update(model=model['model'],grade=tag,source_path=model[tag]['path'],git_blob=model[tag]['sha']);meta.append(rec)
            rows=json.loads(raw,parse_float=Decimal);tab={r['instruction']:r for r in rows}
            assert len(tab)==len(rows)
            assert len({r['generator_2'] for r in rows})==1
            assert all(r['generator_1']=={'old':'text_davinci_003','new':'gpt4_1106_preview'}[tag] for r in rows)
            tabs.append(tab);universe.update(tab)
        a,b=tabs
        first=next(iter(a.values()))['generator_2'];second=next(iter(b.values()))['generator_2']
        if first!=second:
            identity_mismatch.append(dict(folder=model['model'],old=first,new=second))
            continue
        common=set(a)&set(b)
        bad={k for k in common if a[k]['output_2']!=b[k]['output_2'] or normalized(a[k]['preference']) is None or normalized(b[k]['preference']) is None}
        excluded|=bad
        by_model.append((model['model'],a,b))
    common=set.intersection(*(set(t) for _,a,b in by_model for t in (a,b)))-excluded
    ids=sorted(common)
    assert len(ids)>0
    # Store original decimal strings for native-score proof checks.
    old=[[str(normalized(a[k]['preference'])) for m,a,b in by_model] for k in ids]
    new=[[str(normalized(b[k]['preference'])) for m,a,b in by_model] for k in ids]
    labels=[groups([a[k]['output_2'] for m,a,b in by_model]) for k in ids]
    np.savez_compressed(dest/'alpaca.npz',names=np.array([m for m,_,_ in by_model]),ids=np.array([hash_bytes(k.encode()) for k in ids]),old=np.array(old),revised=np.array(new),groups=np.array(labels,dtype='i2'))
    return {'models':len(by_model),'rows':len(ids),'identity_mismatch':identity_mismatch,'original_unique':len(universe),'removed':len(universe-common),'files':meta}


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',type=Path);args=ap.parse_args()
    freeze=json.loads((HERE/'external-freeze.json').read_text())
    stats={'alpaca':alpaca(args.stage)}
    for name in ('mife-en','ifbench'):
        stats[name]=instruction(args.stage,name,freeze)
    (HERE/'external/inputs.json').write_text(json.dumps(stats,indent=2)+'\n')
    print({name:(v['rows'],len(v.get('included',[])) or v.get('models'),v.get('strict_pass_loose_fail')) for name,v in stats.items()})
