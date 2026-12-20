"""Independent scalar-grade replay, independent bounds and a hidden-outcome intervention."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import string
import numpy as np
from common import HERE


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_board(board,margin):
    task,which=board.split('-')
    raw=HERE/'sources'/(task+'-used.jsonl.gz')
    receipt=json.loads((HERE/'sources'/(task+'-receipt.json')).read_text())
    with gzip.open(raw,'rt') as f:records=[json.loads(line) for line in f]
    output=[];inputs=[];lbs=[];ubs=[];partitions=[]
    def canonical(x):
        v=''.join(c for c in x.lower() if c not in string.punctuation)
        return ' '.join(re.sub(r'\b(?:an|a|the)\b',' ',v).split())
    for data in records:
        if task.startswith('trec'):
            q,docs,mapping=data
            old=[(mapping[d][0] or 0)>=2 for d in docs]
            revised=[]
            for d,o in zip(docs,old):
                grade,marks=mapping[d]
                if which=='loosen': revised.append((grade or 0)>=1)
                elif not marks: revised.append(o)
                elif which=='mean': revised.append(sum(marks)>=2*len(marks))
                elif which=='min': revised.append(all(v>=2 for v in marks))
                elif which=='max': revised.append(any(v>=2 for v in marks))
            partition=docs
            lb=old.copy() if which=='loosen' else [0]*len(docs)
            ub=[1]*len(docs)
        else:
            q,split,text,refs,answers,stats=data
            answers=[v.strip() for v in answers]
            old=[bool(v) and v in {s.strip() for s in refs} for v in answers]
            revised=[bool(v) and canonical(v) in {canonical(s) for s in refs} for v in answers]
            partition=answers if which=='opaque' else [(bool(v),canonical(v)) for v in answers]
            if which=='opaque':
                lb=old.copy();ub=[1]*len(old)
            else:
                accepted={partition[i] for i,b in enumerate(old) if b}
                lb=[g in accepted for g in partition]
                ub=[(bool(v) and (not task.startswith('babi') or not accepted or g in accepted)) for g,v in zip(partition,answers)]
        ids={}
        partitions.append([ids.setdefault(g,len(ids)) for g in partition])
        output.append(revised);inputs.append(old);lbs.append(lb);ubs.append(ub)
    old,new,lb,ub,group=map(lambda a:np.array(a,dtype=int),(inputs,output,lbs,ubs,partitions))
    assert np.all(lb<=new) and np.all(new<=ub)
    assert len(receipt['models'])==new.shape[1]
    n,m=old.shape
    aa=[];bb=[]
    for i in range(m):
        for j in range(i+1,m):
            diff=sum(old[:,j]-old[:,i])
            if abs(diff)*1000<=margin*n:continue
            a,b=(i,j) if diff>0 else (j,i)
            aa.append(a);bb.append(b)
    a=np.array(aa,int);b=np.array(bb,int)
    equal=group[:,a]==group[:,b]
    lo=np.where(equal,0,lb[:,a]-ub[:,b])*1000-margin
    hi=np.where(equal,0,ub[:,a]-lb[:,b])*1000-margin
    truth=(new[:,a]-new[:,b])*1000-margin
    return lo,hi,truth


def replay(board,margin):
    p=HERE/'results'/('blind-'+board+'-m'+str(margin)+'.csv.gz')
    lo,hi,true=independent_board(board,margin);n,pairs=true.shape
    truth=true.sum(0)>0;full=int(truth.sum());lo0=lo.sum(0);hi0=hi.sum(0)
    def assess(ids):
        lower=lo0+(true[ids]-lo[ids]).sum(0);upper=hi0-(hi[ids]-true[ids]).sum(0)
        positive=(lower>0);negative=(upper<=0)
        assert not (positive & ~truth).any() and not (negative & truth).any()
        return int(positive.sum()),int((positive|negative).sum())
    checks=0;primary=None
    with gzip.open(p,'rt') as f:
        for row in csv.DictReader(f):
            assert n==int(row['rows']) and pairs==int(row['eligible']) and full==int(row['flips'])
            ids=np.array(list(map(int,row['order'].split())),int)
            assert len(ids)==math.ceil(n*int(row['budget'])/100)==len(set(ids))
            assert (ids>=0).all() and (ids<n).all()
            assert assess(ids)==(int(row['confirmed']),int(row['decided']))
            checks+=1
            if (row['method'],row['seed'],row['budget'])==('pack_width','0','50'):primary=ids
    oracle=HERE/'results'/('oracle-'+board+'.csv')
    checked=None
    if margin==10:
        with oracle.open() as f:o=next(csv.DictReader(f))
        ow=np.array(list(map(int,o['order'].split())),int);k=math.ceil(n/2)
        assert len(ow)==len(set(ow))==k
        assert assess(ow)[0]==int(o['joint_feasible'])<=int(o['joint_upper'])
        bound=int(((np.sort(true-lo,axis=0)[-k:].sum(0)+lo0)>0).sum())
        assert bound==int(o['individual_upper'])
        checked=[int(o['joint_feasible']),int(o['joint_upper'])]
        # Change all unpublished outcomes outside the purchased list, then
        # prove the blind policy emits exactly the same order of purchases.
        from external_eval import make_board
        from run_frontier import obtain
        from common import audit
        pub,yy,grades,kept=make_board(board,margin);other=pub.lower.copy()
        other[primary]=grades[primary]
        counter=1000*(other[:,pub.arc.left]-other[:,pub.arc.right])-margin
        got=obtain(pub,counter,other,kept,audit.priority(board,0,n),k,'pack_width',5)
        assert np.array_equal(primary,got)
    return {'board':board,'margin':margin,'rows':n,'compared_pairs':pairs,'real_flips':full,'queues_replayed':checks,'oracle_witness_and_bound':checked,'unseen_intervention_invariant':margin==10,'false_certificates':0}

if __name__=='__main__':
    protocol=json.loads((HERE/'method-freeze.json').read_text())
    for name,h in protocol['sha256'].items():assert checksum(HERE/name)==h,name
    out=[]
    for f in sorted((HERE/'results').glob('blind-*-m*.csv.gz')):
        board,margin=f.name.removeprefix('blind-').rsplit('-m',1)
        out.append(replay(board,int(margin.split('.')[0])))
    (HERE/'results'/'independent-verification.json').write_text(json.dumps(out,indent=2))
    print('verified',len(out),'tables,',sum(r['queues_replayed'] for r in out),'queues')
