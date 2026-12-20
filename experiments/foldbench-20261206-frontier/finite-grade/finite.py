"""Sharp public bounds for rubric changes over a finite hidden reference alphabet."""
from pathlib import Path
import sys
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
from common import Archive,Public,audit,Ledger,ordered
from frontier import select


def rules(labels,classes,direction):
    n=len(labels)
    eq=labels[:,None]==labels
    coarse=classes[:,None]==classes
    # Last response row represents an out-of-alphabet abstention, always incorrect.
    matrices=[np.vstack((s,np.zeros(n,bool))) for s in (eq,coarse)]
    return matrices if direction=='fine-coarse' else matrices[::-1]


def public_bounds(pred,old,oldfun,newfun,kind,margin):
    n,m=pred.shape;L=oldfun.shape[1]
    a,b=audit.pairs(old.astype('i4'),margin)
    admissible=np.ones((n,L),bool)
    for s in range(L):admissible[:,s]=(oldfun[pred,s]==old).all(1)
    assert admissible.any(1).all()
    # New score as a function of the key; equivalent score functions
    # are interchangeable for every key, even when the old outputs differ.
    _,category=np.unique(newfun,axis=0,return_inverse=True)
    group=category.ravel()[pred];same=group[:,a]==group[:,b]
    if kind=='witness':
        lower=np.zeros_like(pred,dtype='i1');upper=np.ones_like(lower)
        # Give the simple comparator forward/backward monotonicity,
        # identical new-answer groups and old positive propagation.
        if np.all(oldfun<=newfun):
            for key in np.unique(group):
                known=((group==key)&old).any(1)
                lower|=(group==key)&known[:,None]
        elif np.all(oldfun>=newfun):upper=old.astype('i1')
        upper[pred==len(newfun)-1]=0
    else:
        lower=np.ones_like(pred,dtype='i1');upper=np.zeros_like(lower)
        for s in range(L):
            scores=newfun[pred,s];ok=admissible[:,s,None]
            lower&=(~ok|scores);upper|=(ok&scores)
    if kind=='joint':
        lo=np.ones((n,len(a)),'i1');hi=-np.ones_like(lo)
        for s in range(L):
            y=newfun[pred,s].astype('i1');v=y[:,a]-y[:,b]
            vis=admissible[:,s,None]
            np.minimum(lo,np.where(vis,v,1),out=lo);np.maximum(hi,np.where(vis,v,-1),out=hi)
    else:
        assert kind in ('cell','witness')
        lo=np.where(same,0,lower[:,a]-upper[:,b])
        hi=np.where(same,0,upper[:,a]-lower[:,b])
    lo=lo.astype('i4')*1000-margin;hi=hi.astype('i4')*1000-margin
    d=old[:,a].astype('i4')-old[:,b].astype('i4')
    arc=Archive(old.astype('i4'),~same,d,1000*d-margin,lo,hi,group,a,b)
    return Public(arc,lower,upper,False,margin),admissible


def residual_policy(pub,ledger,tie,budget):
    # Charging every variable-contribution row (when affordable) achieves
    # full-data decision coverage for all possible hidden keys.
    variable=(pub.arc.lo!=pub.arc.hi).any(1)
    if int(variable.sum())<=budget:
        ids=np.r_[np.flatnonzero(variable),np.flatnonzero(~variable)][:budget]
        if len(ids):ledger.buy(ids)
        return ids
    if budget==0:return np.array([],int)
    return select(pub,ledger,tie,budget,'pack_width',5)
