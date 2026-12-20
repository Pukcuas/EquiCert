"""Independent bit-mask lookup and proof of cost; no production certificate implementation."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent

def check_files():
    for file in ('method-freeze.json','control-freeze.json'):
        info=json.loads((D/file).read_text())
        for key,expected in (info.get('hashes') or info['sha256']).items():
            assert hashlib.sha256((D/key).read_bytes()).hexdigest()==expected,key

def prepare(task,margin,direction,kind):
    with np.load(D/'data'/(task+'.npz')) as f:pred,keys,labels,groups,ident,family,names=(f[k] for k in ('pred','truth','labels','classes','ids','families','names'))
    n,m=pred.shape;levels=len(labels);domain=np.arange(levels);abstention=levels
    fine=(np.arange(levels+1)[:,None]==domain)
    coarse=np.vstack((groups[:,None]==groups[None,:],np.zeros((1,levels),bool)))
    o,r=(fine,coarse) if direction=='fine-coarse' else (coarse,fine)
    old=o[pred,keys[:,None]];new=r[pred,keys[:,None]].astype('i4')
    original=old.sum(0);a=[];b=[]
    for i in range(m):
        for j in range(i+1,m):
            if abs(int(original[i])-int(original[j]))*1000<=n*margin:continue
            low,high=(i,j) if original[i]<original[j] else (j,i);a.append(low);b.append(high)
    a=np.asarray(a,int);b=np.asarray(b,int)
    # Compatibility is computed for every row and possible hidden value.
    possibilities=np.array([((o[pred,s]==old).all(1) if kind not in ('hits','misses') else ((~old|o[pred,s]).all(1) if kind=='hits' else (old|~o[pred,s]).all(1))) for s in domain]).T
    assert possibilities[np.arange(n),keys].all()
    masks=(possibilities*(1<<domain)[None,:]).sum(1)
    actual=1000*(new[:,a]-new[:,b])-margin
    ll=np.zeros((1<<levels,levels+1,levels+1),'i1');hh=np.zeros_like(ll)
    for mask in np.unique(masks):
        scores=r[:,(mask&(1<<domain))!=0].astype('i1')
        if kind in ('joint','hits','misses'):
            diff=scores[:,None,:]-scores[None,:,:]
            ll[mask]=diff.min(2);hh[mask]=diff.max(2)
        elif kind=='cell':
            ll[mask]=scores.min(1)[:,None]-scores.max(1)
            hh[mask]=scores.max(1)[:,None]-scores.min(1)
    group_eq=(r[:,None,:]==r[None,:,:]).all(2)
    same=group_eq[pred[:,a],pred[:,b]]
    if kind!='witness':
        lo=ll[masks[:,None],pred[:,a],pred[:,b]].astype('i4')
        hi=hh[masks[:,None],pred[:,a],pred[:,b]].astype('i4')
        if kind=='cell':lo[same]=0;hi[same]=0
    else:
        low=np.zeros_like(pred,'i4');high=np.ones_like(low)
        if direction=='fine-coarse':
            for c in domain:
                hit=((pred==c)&old).any(1)
                low|=hit[:,None]&group_eq[pred,c]
        else:high=old.astype('i4')
        high[pred==abstention]=0
        lo=np.where(same,0,low[:,a]-high[:,b]);hi=np.where(same,0,high[:,a]-low[:,b])
    lo=1000*lo-margin;hi=1000*hi-margin
    assert np.all(lo<=actual) and np.all(actual<=hi)
    return lo,hi,actual,ident,a,b,names,possibilities,keys,pred,r,o,old,family

def main(task):
    receipt={'task':task,'queues':0,'false_certificates':0,'proofs':[]}
    for margin in (0,10,20):
        with gzip.open(D/'results'/(task+'-m'+str(margin)+'.csv.gz'),'rt') as f:rows=list(csv.DictReader(f))
        if margin==10:
            with (D/'results'/(task+'-ablations.csv')).open() as f:ablations=list(csv.DictReader(f))
        else:ablations=[]
        for direction in ('fine-coarse','coarse-fine'):
            for kind in ('witness','cell','joint','hits','misses'):
                mainrows=[q for q in rows if q['direction']==direction and q['certificate']==kind]
                abrows=[q for q in ablations if q['direction']==direction and q['rule']==kind]
                if not (mainrows or abrows):continue
                lo,hi,y,ids,a,b,names,vers,keys,pred,r,o,old,fam=prepare(task,margin,direction,kind)
                n=len(y);lower=lo.sum(0);upper=hi.sum(0);target=y.sum(0)>0;cross=fam[a]!=fam[b]
                variable=np.flatnonzero((lo!=hi).any(1))
                for row in mainrows+abrows:
                    z=np.array(list(map(int,row['order'].split())),int)
                    k=int(row['paid']) if row in abrows else math.ceil(n*int(row['budget'])/100)
                    assert len(z)==len(set(z))==k and (z>=0).all() and (z<n).all()
                    pos=(lower+(y[z]-lo[z]).sum(0))>0
                    neg=(upper-(hi[z]-y[z]).sum(0))<=0
                    assert (not (pos&~target).any()) and (not (neg&target).any())
                    assert int(pos.sum())==int(row['confirmed']) and int((pos|neg).sum())==int(row['decided'])
                    if 'cross_flips' in row:
                        assert int((pos&cross).sum())==int(row['cross_confirmed']) and int((target&cross).sum())==int(row['cross_flips'])
                        assert int(row['residual'])==len(variable)
                    receipt['queues']+=1
                if margin!=10 or direction!='fine-coarse' or kind!='joint':continue
                already=int((lower>0).sum());total=int(target.sum())
                subset=variable
                closed=int(((lower+(y[subset]-lo[subset]).sum(0))>0).sum())
                assert closed==total
                proof={'total_real_reversals':total,'zero_review_certified':already,'jointly_sufficient_rows':len(subset),'zero_errors':True,'exact_minimum_to_certify_all':0 if already==total else (1 if len(subset)==1 else None)}
                if already<total and len(subset)==1:
                    q=int(subset[0]);candidate=np.flatnonzero(target&(lower<=0))
                    vals=[]
                    for s in np.flatnonzero(vers[q]):
                        assert np.array_equal(o[pred[q],s],old[q])
                        score=r[pred[q],s].astype('i4');delta=(score[a]-score[b])*1000-margin
                        verdict=y.sum(0)-y[q]+delta>0
                        vals.append({'possible_label_index':int(s),'uncertified_pairs_positive':int(verdict[candidate].sum())})
                    assert len({v['uncertified_pairs_positive'] for v in vals})>1
                    proof['different_valid_completions']={'row':str(ids[q]),'candidates':vals}
                receipt['proofs'].append(proof)
    (D/'results'/(task+'-verified.json')).write_text(json.dumps(receipt,indent=2))
    print(task,receipt['queues'],receipt['proofs'],flush=True)

if __name__=='__main__':
    import sys
    check_files();main(sys.argv[1])
