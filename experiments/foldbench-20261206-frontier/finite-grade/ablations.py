import csv
import gzip
import math
import sys
import json
import numpy as np
from finite import BASE,rules,public_bounds,residual_policy,Public,Archive,Ledger,audit


def from_partial(p,old,f,g,which,margin):
    a,b=audit.pairs(old.astype('i4'),margin)
    ok=np.ones((len(p),f.shape[1]),bool)
    for s in range(f.shape[1]):
        valid=f[p,s]
        matches=(~old | valid) if which=='hits' else (old | ~valid)
        ok[:,s]=matches.all(1)
    assert ok.any(1).all()
    lo=np.ones((len(p),len(a)),'i1');hi=-np.ones_like(lo)
    l=np.ones_like(p,'i1');u=np.zeros_like(l)
    _,group=np.unique(g,axis=0,return_inverse=True);groups=group.ravel()[p]
    for s in range(f.shape[1]):
        grades=g[p,s].astype('i1');on=ok[:,s,None];v=grades[:,a]-grades[:,b]
        lo=np.minimum(lo,np.where(on,v,1));hi=np.maximum(hi,np.where(on,v,-1))
        l&=(~on|grades.astype(bool));u|=(on&grades.astype(bool))
    d=old[:,a].astype('i4')-old[:,b]
    return Public(Archive(old.astype('i4'),groups[:,a]!=groups[:,b],d,1000*d-margin,lo.astype('i4')*1000-margin,hi.astype('i4')*1000-margin,groups,a,b),l,u,False,margin),ok


def main(task):
    with np.load(BASE/'data'/(task+'.npz')) as f:p,gold,labels,cl,ids,names=(f[k] for k in ('pred','truth','labels','classes','ids','names'))
    n=len(p);margin=10;details={};tie=audit.priority(task,0,n)
    with (BASE/'results'/(task+'-ablations.csv')).open('w',newline='') as out:
        w=csv.writer(out);w.writerow('direction rule rows real_flips known_keys no_old_hit variable_rows budget paid confirmed decided order'.split())
        for direct in ('fine-coarse','coarse-fine'):
            f,g=rules(labels,cl,direct);old=f[p,gold[:,None]];novel=g[p,gold[:,None]].astype('i1')
            for rule in ['hits','misses','joint']:
                if rule=='joint':pub,ok=public_bounds(p,old,f,g,'joint',margin)
                else:pub,ok=from_partial(p,old,f,g,rule,margin)
                assert ok[np.arange(n),gold].all()
                arc=pub.arc;a,b=arc.left,arc.right;truth=1000*(novel[:,a].astype('i4')-novel[:,b])-margin
                assert np.all(arc.lo<=truth) and np.all(truth<=arc.hi)
                flips=truth.sum(0)>0
                variable=np.flatnonzero((arc.lo!=arc.hi).any(1));seen=np.flatnonzero(~old.any(1))
                if rule=='joint':
                    details[direct]={'rows_without_any_old_hit':len(seen),'unique_keys_even_without_old_hits':int((ok[seen].sum(1)==1).sum()),'residual_ids':ids[variable].tolist(),'example':[]}
                for label,k in [('zero',0),('one',min(1,n)),('half',math.ceil(n/2)),('residual',len(variable))]:
                    # For the one-question diagnostic, pay for a genuinely
                    # variable row when precisely one exists. Otherwise use
                    # the frozen selector's ordinary one-question prefix.
                    idx=residual_policy(pub,Ledger(truth,novel,np.ones(n,bool)),tie,k)
                    lower=arc.lo.sum(0)+(truth[idx]-arc.lo[idx]).sum(0)
                    upper=arc.hi.sum(0)-(arc.hi[idx]-truth[idx]).sum(0)
                    positive=lower>0
                    assert not (positive&~flips).any() and not ((upper<=0)&flips).any()
                    count=int(positive.sum())
                    w.writerow([direct,rule,n,int(flips.sum()),int((ok.sum(1)==1).sum()),len(seen),len(variable),label,k,count,int((positive|(upper<=0)).sum()),' '.join(map(str,idx))])
                    if rule=='joint' and direct=='fine-coarse' and label=='one' and len(variable)==1:
                        row=int(variable[0])
                        for j in np.flatnonzero(positive&(arc.lo.sum(0)<=0))[:4]:
                            details[direct]['example'].append({'query':str(ids[row]),'old_loser':str(names[a[j]]),'old_leader':str(names[b[j]]),'old_gap':int((old[:,b[j]].astype(int)-old[:,a[j]]).sum()),'new_gap':int((novel[:,a[j]].astype(int)-novel[:,b[j]]).sum())})
    (BASE/'results'/(task+'-mechanism.json')).write_text(json.dumps(details,indent=2))
if __name__=='__main__':main(sys.argv[1])
