"""Standalone paired human/automatic scorer, full 13-of-25 subset enumeration on LLMJudge."""
from pathlib import Path
import csv,gzip,hashlib,json,math
import numpy as np
ROOT=Path(__file__).resolve().parent

def check(name):
    source=ROOT/'sources'/(name+'-used.jsonl.gz');receipt=json.loads((ROOT/'sources'/(name+'-receipt.json')).read_text())
    with gzip.open(source,'rt') as f:rows=[json.loads(line) for line in f]
    old=[];new=[];groups=[];names=receipt['names']
    for key,rank,labels in rows:
        old.append([int((labels[r][0] or 0)>=2) for r in rank])
        new.append([int((labels[r][1] if labels[r][1] is not None else (labels[r][0] or 0))>=2) for r in rank])
        idx={};groups.append([idx.setdefault(v,len(idx)) for v in rank])
    old=np.array(old);new=np.array(new);groups=np.array(groups);n,m=old.shape
    a=[];b=[];tot=old.sum(0)
    for i in range(m):
        for j in range(i+1,m):
            gap=tot[i]-tot[j]
            if abs(gap)*1000>n*10:
                x,z=(i,j) if gap<0 else (j,i)
                a.append(x);b.append(z)
    a=np.array(a,int);b=np.array(b,int)
    uncertain=groups[:,a]!=groups[:,b];lower=-(1000*uncertain+10);upper=1000*uncertain-10
    y=1000*(new[:,a]-new[:,b])-10;truth=y.sum(0)>0
    def evaluate(ids):
        low=lower.sum(0)+(y[ids]-lower[ids]).sum(0);high=upper.sum(0)-(upper[ids]-y[ids]).sum(0)
        pos=low>0;neg=high<=0
        assert not (pos&~truth).any() and not (neg&truth).any()
        return int(pos.sum()),int((pos|neg).sum())
    checked=0
    with gzip.open(ROOT/'results'/(name+'.csv.gz'),'rt') as f:
        for r in csv.DictReader(f):
            ids=np.array(list(map(int,r['order'].split())),int)
            assert len(ids)==len(set(ids))==math.ceil(n*int(r['budget'])/100) and (ids>=0).all() and (ids<n).all()
            assert int(r['flips'])==int(truth.sum()) and int(r['eligible'])==len(a)
            assert evaluate(ids)==(int(r['confirmed']),int(r['decided']))
            checked+=1
    k=(n+1)//2;g=(y-lower)//1000;d=(-lower.sum(0))//1000+1
    possible=np.flatnonzero((np.sort(g,axis=0)[-k:].sum(0)>=d)&truth)
    o=json.loads((ROOT/'results'/(name+'-oracle.json')).read_text())
    assert len(possible)==o['individual_upper']
    witness=np.array(o['witness'],int)
    assert len(witness)==len(set(witness))==k and evaluate(witness)[0]==o['feasible']<=o['shared_upper']
    report={'tables_rows_replayed':checked,'questions':n,'systems':m,'eligible':len(a),'flips':int(truth.sum()),'individual':len(possible),'shared_bound':o['shared_upper'],'shared_feasible':o['feasible'],'false_certificates':0}
    if name=='challenge23':
        targets=[]
        for j in possible:
            m1=sum(1<<int(i) for i in np.flatnonzero(g[:,j]>=1));m2=sum(1<<int(i) for i in np.flatnonzero(g[:,j]>=2))
            targets.append((m1,m2,int(d[j])))
        mask=(1<<k)-1;uppermask=1<<n;hist=[0]*(len(targets)+1);wins=[0]*len(targets);visited=0
        while mask<uppermask:
            count=0
            for j,(one,two,need) in enumerate(targets):
                success=(mask&one).bit_count()+(mask&two).bit_count()>=need
                count+=success;wins[j]+=success
            hist[count]+=1;visited+=1
            bit=mask&-mask;nextmask=mask+bit;mask=nextmask|(((nextmask^mask)>>2)//bit)
        exact=max(i for i,v in enumerate(hist) if v)
        assert visited==math.comb(n,k) and exact==o['shared_upper']==o['feasible']
        report['enumeration']={'k':k,'all_subsets':visited,'histogram_by_number_confirmed':hist,'optimum':exact,'individual_pairs':[{'old_loser':str(names[a[j]]),'old_leader':str(names[b[j]]),'number_of_valid_panels':wins[i]} for i,j in enumerate(possible)]}
    return report
if __name__=='__main__':
    freeze=json.loads((ROOT/'method-freeze.json').read_text())
    for n,h in freeze['sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h
    out={s:check(s) for s in ('syndl22','syndl23','challenge23')}
    (ROOT/'results/independent-audit.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out['challenge23'],indent=2))
