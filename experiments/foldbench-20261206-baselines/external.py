"""Prepare and replay two opening QA benchmarks with their own scoring contracts."""
import argparse
import gzip
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import re
import string
import sys
import zipfile
import numpy as np
import run
import fisher

ORIGIN = '5032298f3fe69bebab4a013de5606231a948cebc'
MODELS = ('bidaf','luke','xlnet')
base_arrays = run.board_arrays


def normal(s):
    s = ''.join(c for c in s.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())


def prepare(project,folder,archive,references=None):
    folder.mkdir(exist_ok=True)
    prior=project/'experiments/rank-audit-20261205/prepared/nq301.npz'
    with np.load(prior) as f:
        assert f['keep'].all()
        np.savez_compressed(folder/'nq301-all.npz',names=f['names'],ids=f['ids'],choices=f['groups'],old=f['old'].astype('i1'),revised=f['new'].astype('i1'),repair_keep=f['keep'],k=0,fixed_retention=True)
    meta={'nq301':{'prior':str(prior.relative_to(project)),'sha256':run.sha256(prior),'rows':301,'models':12,'note':'Original answer and reference bank jointly define each shared grading unit.'}}
    if archive is not None:
        tables=[]
        raw_counts={}
        file_sha={}
        with zipfile.ZipFile(archive) as zipped:
            for model in MODELS:
                name=next(n for n in zipped.namelist() if n.endswith('/v1/dev_by_system/dev_'+model+'.jsonl'))
                raw=zipped.read(name)
                file_sha[model]=hashlib.sha256(raw).hexdigest()
                rows=[json.loads(x) for x in raw.splitlines() if x.strip()]
                data={}
                for row in rows:
                    key=(row['qid'],row['gold_index'])
                    if key not in data:
                        data[key]=(row,[])
                    original,votes=data[key]
                    assert all(row[field]==original[field] for field in ('qid','gold_index','candidate','question','reference'))
                    assert row['label'] in ('equivalent','not equivalent')
                    votes.append(int(row['label']=='equivalent'))
                raw_counts[model]=len(rows)
                tables.append(data)
        shared=set.intersection(*(set(t) for t in tables))
        chosen={}
        for qid,gold in sorted(shared):
            chosen.setdefault(qid,(qid,gold))
        ys=[];new=[];groups=[];ids=[];keep=[];conflict=0
        for key in chosen.values():
            records=[tab[key] for tab in tables]
            rows=[r[0] for r in records]
            assert len({r['reference'] for r in rows})==1 and len({r['question'] for r in rows})==1
            assert all(r['label'] in ('equivalent','not equivalent') for r in rows)
            text=[r['candidate'] for r in rows]
            assert all(isinstance(t,str) for t in text)
            old=[int(normal(t)==normal(rows[0]['reference'])) for t in text]
            vote_counts=[2*sum(v)-len(v) for _,v in records]
            keep.append(all(c!=0 for c in vote_counts))
            fresh=[int(c>0) for c in vote_counts]
            code={t:i for i,t in enumerate(dict.fromkeys(text))}
            ids.append(key[0]); ys.append(old);new.append(fresh);groups.append([code[t] for t in text])
            conflict+=int(keep[-1] and any(text[i]==text[j] and fresh[i]!=fresh[j] for i in range(3) for j in range(i)))
        if ids:
            np.savez_compressed(folder/'squadAE-common.npz',names=np.array(MODELS),ids=np.array(ids),choices=np.array(groups,dtype='i2'),old=np.array(ys,dtype='i1'),revised=np.array(new,dtype='i1'),repair_keep=np.array(keep,bool),k=0,independent_ratings=True)
        meta['squadAE']={'source':'https://github.com/google-research-datasets/answer-equivalence-dataset/tree/'+ORIGIN,'archive_sha256':run.sha256(archive),'file_sha256':file_sha,'raw_records':raw_counts,'common_question_references':len(shared),'unique_common_questions':len(ids),'withdrawn_tied_ratings':len(ids)-sum(keep),'identical_answer_conflict_rows':conflict,'models':list(MODELS),'note':'Raw answer equality is available to selectors. Per-system original ratings use strict majority; an unresolved vote withdraws the entire row. All get conservative independent-label bounds.'}
        if references is not None:
            opener=gzip.open if references.suffix=='.gz' else open
            with opener(references,'rt') as h: full=json.load(h)
            bank={q['id']:{normal(a['text']) for a in q['answers']} for doc in full['data'] for para in doc['paragraphs'] for q in para['qas']}
            by_q=[]
            for tab in tables:
                by={}
                for (qid,_),record in tab.items():by.setdefault(qid,[]).append(record)
                by_q.append(by)
            old_multi=[];new_multi=[];retain=[]
            for qid in ids:
                old_row=[];new_row=[];sure=[]
                for model_rows in by_q:
                    views=model_rows[qid];text=views[0][0]['candidate']
                    assert all(row['candidate']==text for row,_ in views)
                    old_score=int(normal(text) in bank[qid])
                    vote_gaps=[2*sum(v)-len(v) for _,v in views]
                    new_score=int(old_score or max(vote_gaps)>0)
                    old_row.append(old_score);new_row.append(new_score);sure.append(bool(new_score or 0 not in vote_gaps))
                old_multi.append(old_row);new_multi.append(new_row);retain.append(all(sure))
            np.savez_compressed(folder/'squadMulti-common.npz',names=np.array(MODELS),ids=np.array(ids),choices=np.array(groups,dtype='i2'),old=np.array(old_multi,dtype='i1'),revised=np.array(new_multi,dtype='i1'),repair_keep=np.array(retain,bool),k=0,independent_ratings=True,additive_grades=True)
            meta['squadMulti']={'source':'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json','references_file_sha256':run.sha256(references),'common_questions':len(ids),'retained':sum(retain),'scope':'Same 553 questions as the single-reference audit, non-independent protocol sensitivity.'}
    (folder/'provenance.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')


def external_arrays(data,margin,audit):
    if not bool(data.get('independent_ratings',False)):
        return base_arrays(data,margin,audit)
    public=data['choices']
    individual=np.broadcast_to(np.arange(public.shape[1]),public.shape)
    arc,truth=base_arrays({**data,'choices':individual},margin,audit)
    if data.get('additive_grades',False):
        arc.lo=np.minimum(0,1000*(arc.bits[:,arc.left].astype('i4')-1)-margin)
        arc.hi=np.maximum(0,1000*(1-arc.bits[:,arc.right].astype('i4'))-margin)
        assert ((arc.lo<=truth)&(truth<=arc.hi)).all()
    arc.groups=public
    arc.different=public[:,arc.left]!=public[:,arc.right]
    return arc,truth


def execute(project,folder,out):
    run.board_arrays=external_arrays
    fisher.board_arrays=external_arrays
    run.run(argparse.Namespace(project=project,input=folder,out=out,phase='external',only=None))
    fisher.main(project,folder,out,'external')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','run')); p.add_argument('--project',required=True,type=Path)
    p.add_argument('--folder',required=True,type=Path);p.add_argument('--archive',type=Path);p.add_argument('--references',type=Path);p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.mode=='prepare':prepare(args.project,args.folder,args.archive,args.references)
    else:execute(args.project,args.folder,args.out)

