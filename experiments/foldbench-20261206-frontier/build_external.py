"""Align official reannotation runs and frozen HELM completions. Only this scorer sees gold."""
import argparse
import base64
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import string
import numpy as np
from common import HERE

SPEC=json.loads((HERE/'source-freeze.json').read_text())
BLOB=HERE/'sources'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verdict_headers(path,headers):
    stored=path.parent/'stored'/(path.name+'.gz')
    compressed=stored.read_bytes()
    header=headers.read_text()
    md5=base64.b64encode(hashlib.md5(compressed).digest()).decode()
    assert 'md5='+md5 in header, stored
    data=gzip.decompress(compressed) if compressed.startswith(b'\x1f\x8b') else compressed
    generation=re.findall(r'(?im)^x-goog-generation:\s*(\d+)',header)[-1]
    return {'sha256':sha(data),'stored_sha256':sha(compressed),'bytes':len(data),'stored_bytes':len(compressed),'stored_md5':md5,'generation':generation},json.loads(data)


def group_ids(values):
    lookup={}
    return [lookup.setdefault(value,len(lookup)) for value in values]


DROP_PUNCT=str.maketrans('','',string.punctuation)
def normalize(text):
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',text.lower().translate(DROP_PUNCT)).split())


def references(row):
    return sorted(r['output']['text'] for r in row['references'] if 'correct' in r['tags'])


def build_helm(raw,task):
    models=list(SPEC['helm'][task])
    index={};outputs={};counts={};receipts={};base=None
    for model in models:
        pre=raw/(task+'-'+model)
        ipath=Path(str(pre)+'.instances')
        ppath=Path(str(pre)+'.json')
        refinfo,raw_refs=verdict_headers(ipath,Path(str(pre)+'.instance-head'))
        predinfo,rows=verdict_headers(ppath,Path(str(ppath)+'.hdr'))
        receipts[model]={'instances':refinfo,'predictions':predinfo}
        refs={r['id']:r for r in raw_refs if not r.get('perturbation')}
        assert len(refs)==sum(not r.get('perturbation') for r in raw_refs)
        trial=min(r['train_trial_index'] for r in rows if not r.get('perturbation'))
        assert trial==0
        chosen=[r for r in rows if not r.get('perturbation') and r['train_trial_index']==trial]
        predictions={r['instance_id']:r for r in chosen}
        assert len(predictions)==len(chosen)
        aligned=refs.keys() & predictions.keys()
        if base is None:base=refs
        for key in aligned & base.keys():
            a,b=refs[key],base[key]
            assert a['input']['text']==b['input']['text'] and a['split']==b['split'] and references(a)==references(b),(task,model,key)
        index[model]=set(aligned);outputs[model]=predictions
        counts[model]=[len(refs),len(predictions),len(aligned)]
    ids=sorted(set.intersection(*index.values()))
    raw_group=[];norm_group=[];old=[];new=[];bit_empty=[];checks=Counter()
    prompt_hashes=[]
    bundle=BLOB/(task+'-used.jsonl.gz')
    with gzip.open(bundle,'wt') as f:
        for key in ids:
            row=base[key];gold=references(row);assert gold
            if task in ('babi3','babi15'):assert len(gold)==1
            answers=[outputs[model][key]['predicted_text'] for model in models]
            inputs=[s.strip() for s in answers]
            normalized=[(bool(r),normalize(r)) for r in inputs]
            old_row=[bool(r) and any(r==g.strip() for g in gold) for r in inputs]
            new_row=[bool(r) and any(normalize(r)==normalize(g) for g in gold) for r in inputs]
            stats=[]
            for model,r,o,n in zip(models,inputs,old_row,new_row):
                st=outputs[model][key]['stats']
                metric={m:st[m] for m in ('exact_match','quasi_exact_match') if m in st}
                for m,expected in [('exact_match',o),('quasi_exact_match',n)]:
                    if m in metric:
                        assert metric[m]==float(expected),(task,model,key,m)
                        checks[m]+=1
                stats.append(metric)
            prompt_hash=sha(row['input']['text'].encode());prompt_hashes.append(prompt_hash)
            f.write(json.dumps([key,row['split'],row['input']['text'],gold,answers,stats],ensure_ascii=False)+'\n')
            raw_group.append(group_ids(inputs));norm_group.append(group_ids(normalized));bit_empty.append([not r for r in inputs])
            old.append(old_row);new.append(new_row)
    output=HERE/'data'/(task+'.npz')
    np.savez_compressed(output,ids=ids,names=models,prompt_hash=prompt_hashes,old=np.asarray(old,'i1'),new=np.asarray(new,'i1'),raw_group=np.asarray(raw_group,'i2'),norm_group=np.asarray(norm_group,'i2'),empty=np.asarray(bit_empty,bool))
    receipt={'task':task,'models':models,'question_count':len(ids),'input_count_per_model':counts,'files':receipts,'split':dict(Counter(base[k]['split'] for k in ids)),'unique_prompt_text':len(set(prompt_hashes)),'released_metric_checks':dict(checks),'archive_sha256':sha(bundle.read_bytes())}
    (BLOB/(task+'-receipt.json')).write_text(json.dumps(receipt,indent=2))


def qrel_from(path):
    scores={}
    for line in path.read_text().splitlines():
        if not line.strip():continue
        q,_,doc,grade=line.split();val=int(grade)
        if val<0:continue
        assert (q,doc) not in scores or scores[q,doc]==val,path
        scores[q,doc]=val
    return scores


def tops(path):
    best={};ties=Counter()
    if path.suffix=='.gz':handle=gzip.open(path,'rt')
    else:handle=path.open()
    with handle as lines:
        for line in lines:
            if not line.strip():continue
            q,_,doc,rank,score,_=line.split()
            value=float(score)
            if q not in best or value>best[q][0]:
                best[q]=(value,doc);ties[q]=1
            elif value==best[q][0]:ties[q]+=1
    return {q:v[1] for q,v in best.items()}, sum(c>1 for c in ties.values())


def build_trec(raw,year):
    files=SPEC['sigir_files'];release=raw/'sigir-parts'
    official_path=raw/('dl'+year+'-qrel.txt')
    orig=qrel_from(official_path);queries=sorted({k[0] for k in orig},key=int)
    items=[f for f in files if '/trec-dl-20'+year+'/' in f['path'] or year=='19' and f['path'].startswith('judgments/')]
    verified={};raters=defaultdict(list);rankings={};ties={};incomplete={}
    for item in items:
        path=release/item['path'];content=path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\x00'+content).hexdigest()==item['sha'],path
        verified[item['path']]={'git_blob':item['sha'],'sha256':sha(content),'bytes':len(content)}
        if item['path'].startswith('judgments/'):
            for qd,judgment in qrel_from(path).items():raters[qd].append(judgment)
        else:
            rank,ntie=tops(path);missing=set(queries)-rank.keys()
            if missing:incomplete[path.name]=sorted(missing)
            else:rankings[path.name]=rank;ties[path.name]=ntie
    models=sorted(rankings)
    assert models
    docs=[[rankings[m][q] for m in models] for q in queries]
    grades=np.asarray([[orig.get((q,d),0) for d in row] for q,row in zip(queries,docs)],'i1')
    groups=np.asarray([group_ids(row) for row in docs],'i2')
    assessed=[[raters.get((q,d),[]) for d in row] for q,row in zip(queries,docs)]
    old=grades>=2
    results={'loosen':(grades>=1).astype('i1')}
    if year=='19':
        for mode in ('mean','min','max'):
            func={'mean':np.mean,'min':min,'max':max}[mode]
            results[mode]=np.asarray([[func(ls)>=2 if ls else old[i,j] for j,ls in enumerate(row)] for i,row in enumerate(assessed)],'i1')
    stem='trec'+year
    np.savez_compressed(HERE/'data'/(stem+'.npz'),ids=queries,names=models,old=old.astype('i1'),raw_group=groups,**results)
    bundle=BLOB/(stem+'-used.jsonl.gz')
    with gzip.open(bundle,'wt') as f:
        for q,row in zip(queries,docs):
            docgrade={d:[orig.get((q,d)),raters.get((q,d),[])] for d in sorted(set(row))}
            f.write(json.dumps([q,row,docgrade])+'\n')
    qd={(q,d) for q,row in zip(queries,docs) for d in row}
    receipt={'models':models,'questions':queries,'missing_models':incomplete,'tied_top_on_all_submitted_queries':ties,'used_query_docs':len(qd),'unjudged_by_nist':sum(k not in orig for k in qd),'num_secondary_raters_per_used_query_doc':dict(Counter(len(raters.get(k,[])) for k in qd)),'all_source_files':verified,'nist_qrels_sha256':sha(official_path.read_bytes()),'used_source_sha256':sha(bundle.read_bytes())}
    (BLOB/(stem+'-receipt.json')).write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('raw',type=Path);ap.add_argument('tasks',nargs='+');args=ap.parse_args()
    for task in args.tasks:
        if task.startswith('trec'):build_trec(args.raw,task[-2:])
        else:build_helm(args.raw/'helmraw',task)
        print('prepared',task,flush=True)
