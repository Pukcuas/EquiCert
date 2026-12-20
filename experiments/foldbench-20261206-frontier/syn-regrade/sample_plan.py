"""Optimize a shared panel on simulated regrades, reveal only the purchased real queries."""
import hashlib
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import Ledger,ordered


def doc_features(bits,groups):
    n,m=bits.shape;rows=[];members=[];owners=[]
    strength=bits.mean(0)
    for i in range(n):
        for group in np.unique(groups[i]):
            col=np.flatnonzero(groups[i]==group);val=bits[i,col]
            assert np.all(val==val[0])
            hit=float(val[0]);mass=len(col)/m;old_mean=bits[i].mean()
            rows.append([1,hit,np.log(.02+mass),hit*np.log(.02+mass),old_mean-.5,strength[col].mean()-.5])
            members.append((i,col));owners.append(i)
    return np.asarray(rows),members,np.asarray(owners)


def observed_rows(pub,values):
    x,groups,owners=doc_features(pub.arc.bits,pub.arc.groups)
    y=np.array([values[i,col[0]] for i,col in groups],float)
    return x,y


def fitted(x,y,initial=None):
    base=np.array([-1.7,3.4,0.,0.,0.,0.]);theta=base.copy() if initial is None else initial.copy()
    for _ in range(18):
        prob=1/(1+np.exp(-np.clip(x@theta,-20,20)))
        grad=x.T@(prob-y)+5*(theta-base)
        hess=(x.T*(prob*(1-prob)))@x+5*np.eye(len(theta))
        step=np.linalg.solve(hess,grad)
        theta-=step/max(1,np.linalg.norm(step))
        if np.linalg.norm(step)<1e-8:break
    return theta


def value(slack):
    # One completed certificate is worth one unit. The small bounded
    # secondary score resolves plateaus among panels with similar counts.
    return (slack>=0).astype(float)+.14*np.exp(-np.maximum(-slack,0)/2)


def choose_panel(g,demand,k,tie,prior,carry):
    n,q=g.shape
    base=ordered(prior,tie)[:k]
    if not q or n==k:return base
    # Feasibility to clear a scenario-pair's remaining certificate threshold.
    top=np.partition(g,n-k,axis=0)[-k:].sum(0);ok=top>=demand
    if not ok.any():return base
    g=g[:,ok];demand=demand[ok]
    # Identical constraints from multiple simulated worlds receive their
    # exact multiplicity in the sample-average objective.
    patterns,freq=np.unique(np.vstack((g,demand)).T,axis=0,return_counts=True)
    g=patterns[:,:-1].T;demand=patterns[:,-1]
    w=freq/(demand+1)**1.3
    central=g@w
    seeds=[base,ordered(central,tie)[:k]]
    if len(carry):
        keep=np.zeros(n,bool);keep[carry]=True
        seeds.append(ordered(keep.astype(float)*10+central/(central.max()+1e-12),tie)[:k])
    # Each seed prioritizes one plausible whole certificate, using common
    # evidence for the other pairs to settle equal-gain choices.
    for j in np.argsort(-w,kind='stable')[:12]:
        seeds.append(ordered(g[:,j]+.4*central/(central.max()+1e-12),tie)[:k])
    def utility(slack):return float(value(slack)@freq)
    winner=max(seeds,key=lambda ids:utility(g[ids].sum(0)-demand));inside=np.zeros(n,bool);inside[winner]=True
    slack=g[winner].sum(0)-demand;current=utility(slack)
    for _ in range(8):
        ins=np.flatnonzero(inside);outs=np.flatnonzero(~inside);best=current;move=None
        for a in ins:
            possible=(value(slack-g[a]+g[outs])@freq)
            order=np.lexsort((tie[outs],-possible));v=int(order[0])
            if possible[v]>best+1e-8:
                move=(a,outs[v]);best=float(possible[v])
        if move is None:break
        a,b=move;inside[a]=False;inside[b]=True;slack+=g[b]-g[a];current=best
    ids=np.flatnonzero(inside)
    influence=np.array([current-utility(slack-g[j]) for j in ids])
    importance=influence+.01*central[ids]/(central[ids].max()+1e-12)
    return ids[ordered(importance,tie[ids])]


def select(pub,ledger,tie,k,mode,history,tag,seed=0):
    arc=pub.arc;n,m=arc.bits.shape;batch=(n*5+99)//100
    if k==0:return np.array([],int)
    features,groups,owners=doc_features(arc.bits,arc.groups)
    a,b=arc.left,arc.right;lo=arc.lo.sum(0).astype('i8');hi=arc.hi.sum(0).astype('i8')
    hist=[];known={};carry=np.array([],int);theta=None
    taghash=int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4],'little')
    rng=np.random.default_rng([20261206,taghash,seed])
    offsets=rng.random((16,len(features)))
    while len(hist)<k:
        ids=np.flatnonzero(~ledger.seen);rem=k-len(hist);active=np.flatnonzero((lo<=0)&(hi>0))
        if not len(active):
            hist.extend(ids[np.argsort(tie[ids])[:rem]].tolist());break
        if mode=='untrained_plan':
            prob=.15+.70*features[:,1]
        else:
            old_x,old_y=history;used=np.flatnonzero(ledger.seen[owners])
            labels=np.array([known[groups[i][0]][groups[i][1][0]] for i in used],float)
            # Each acquired document group contributes once, irrespective of
            # the number of retrievers returning it.
            x=np.vstack((old_x,features[used]));y=np.r_[old_y,labels]
            theta=fitted(x,y,theta);prob=1/(1+np.exp(-np.clip(features@theta,-20,20)))
        post=np.zeros((n,m));sims=np.zeros((len(offsets),n,m),'i1')
        for j,(q,columns) in enumerate(groups):
            post[q,columns]=prob[j];sims[:,q,columns]=(offsets[:,j]<prob[j])[:,None]
        l=arc.lo[np.ix_(ids,active)]/1000
        left,right=a[active],b[active]
        inc=(post[ids][:,left]-post[ids][:,right]-pub.margin/1000-l)
        deficit=-lo[active]/1000
        lead=inc.sum(0)-deficit
        diff=arc.different[np.ix_(ids,active)]
        var=post*(1-post)
        sd=np.sqrt(1+((var[ids][:,left]+var[ids][:,right])*diff).sum(0))
        probflip=1/(1+np.exp(-np.clip(1.65*lead/sd,-20,20)))
        greedy=inc@((.01+probflip)/(1+deficit)**1.6)
        if mode=='trained_gain':panel=ordered(greedy,tie[ids])[:rem]
        else:
            # In fixed-score audits every increment is an integer number of
            # grade points. Strict positivity determines the integer demand.
            gain=sims[:,ids][:,:,left]-sims[:,ids][:,:,right]-np.rint(l+pub.margin/1000).astype('i1')
            g=gain.transpose(1,0,2).reshape(len(ids),-1)
            demand=np.tile((-lo[active])//1000+1,len(offsets))
            pos=np.flatnonzero(np.isin(ids,carry))
            panel=choose_panel(g,demand,rem,tie[ids],greedy,pos)
        take=ids[panel[:min(batch,rem)]];carry=ids[panel[min(batch,rem):]]
        actual,grades,_=ledger.buy(take)
        for row,v in zip(take,grades):known[int(row)]=v
        lo+=(actual-arc.lo[take]).sum(0);hi-=(arc.hi[take]-actual).sum(0)
        hist.extend(take.tolist())
    return np.asarray(hist,int)
