"""Estimate a probability over compatible reference grades; certify with sharp intervals only."""
from pathlib import Path
import datetime,hashlib,json,csv,sys
import numpy as np
from finite import BASE,rules,public_bounds,Ledger,audit,ordered,residual_policy
from run_frontier import obtain

def weights_and_prob(p,states,theta):
    n,L=states.shape
    counts=np.column_stack([(p==s).sum(1) for s in range(L)])
    # A shared two-parameter prior transfers between different system rosters.
    total=(p<L).sum(1)[:,None]
    votes=np.log((counts+.5)/(total+.5*L))
    # Extreme grades are identifiable from the public ordered scale.
    extreme=np.broadcast_to(np.abs(np.linspace(-1,1,L))[None,:],votes.shape)
    v=theta[0]*votes+theta[1]*extreme
    v=np.where(states,v,-np.inf);v-=v.max(1)[:,None]
    prob=np.exp(v);return votes,extreme,prob/prob.sum(1)[:,None]

def compatible(p,gold,f):
    bits=f[p,gold[:,None]]
    return bits,np.column_stack([(f[p,s]==bits).all(1) for s in range(f.shape[1])])

def fit(task,direction):
    with np.load(BASE/'data'/(task+'.npz')) as f:p,g,labels,cl=(f[k] for k in ('pred','truth','labels','classes'))
    fo,_=rules(labels,cl,direction);_,states=compatible(p,g,fo);n=len(p)
    theta=np.array([1.,0.]);index=np.arange(n)
    for _ in range(32):
        votes,ext,probs=weights_and_prob(p,states,theta);features=np.stack((votes,ext),axis=2)
        avg=(probs[:,:,None]*features).sum(1)
        delta=features-avg[:,None,:];grad=(avg-features[index,g]).sum(0)+2*theta
        hess=np.einsum('ns,nsi,nsj->ij',probs,delta,delta)+2*np.eye(2)
        change=np.linalg.solve(hess,grad)
        theta-=change/(1+max(0,np.linalg.norm(change)-1))
        if np.linalg.norm(change)<1e-7:break
    return theta

def select_latent(pub,ledger,tie,k,pred,newfun,states,theta,method):
    arc=pub.arc;n=len(tie);lo=arc.lo.sum(0)/1000;hi=arc.hi.sum(0)/1000
    varrow=(arc.lo!=arc.hi).any(1);active_ids=np.flatnonzero(varrow)
    if len(active_ids)<=k:return residual_policy(pub,ledger,tie,k)
    if not k:return np.array([],int)
    probs=weights_and_prob(pred,states,theta)[2]
    a,b=arc.left,arc.right;mean=np.zeros_like(arc.lo,dtype=float);second=np.zeros_like(mean)
    for s in range(states.shape[1]):
        val=newfun[pred,s].astype('i1');v=val[:,a]-val[:,b]
        mean+=probs[:,s,None]*v;second+=probs[:,s,None]*(v*v)
    gain=np.maximum(0.,mean-pub.margin/1000-arc.lo/1000)
    variance=np.maximum(0.,second-mean*mean)
    width=(arc.hi-arc.lo)/1000
    hist=[];batch=(5*n+99)//100
    while len(hist)<k:
        rows=np.flatnonzero(~ledger.seen);rem=k-len(hist);live=np.flatnonzero((lo<=0)&(hi>0))
        if not len(live):
            hist.extend(rows[np.argsort(tie[rows])][:rem].tolist());break
        v=gain[np.ix_(rows,live)]
        d=-lo[live]
        total=v.sum(0)-d
        sd=np.sqrt(.5+variance[np.ix_(rows,live)].sum(0))
        chance=1/(1+np.exp(-np.clip(1.65*total/sd,-20,20)))
        # An upper bound on what the remaining budget can add discards
        # impossible targets. A probabilistic version breaks ties.
        w=(.015+chance)/(1+d)**1.6
        if method in ('horizon_trained','horizon_uniform'):
            best=np.partition(v,len(rows)-rem,axis=0)[-rem:].sum(0)
            capacity=width[np.ix_(rows,live)]
            ub=np.partition(capacity,len(rows)-rem,axis=0)[-rem:].sum(0)
            proximity=1/(1+np.exp(-np.clip(1.65*(best-d)/sd,-20,20)))
            priority=w*(.003+proximity)*(ub>d+1e-9)
            if priority.any():w=priority
        score=v@w
        ids=rows[ordered(score,tie[rows])[:min(batch,rem)]]
        y,_,_=ledger.buy(ids)
        lo+=(y-arc.lo[ids]).sum(0)/1000;hi-=(arc.hi[ids]-y).sum(0)/1000
        hist.extend(ids.tolist())
    return np.array(hist,int)

def run(test,train):
    with np.load(BASE/'data'/(test+'.npz')) as z:p,g,labels,cl=(z[k] for k in ('pred','truth','labels','classes'))
    # Only the signed rule refinement was registered as the acquisition challenge.
    direct='coarse-fine';f,r=rules(labels,cl,direct);old,ok=compatible(p,g,f);pub,vers=public_bounds(p,old,f,r,'joint',10)
    assert np.array_equal(ok,vers)
    nv=r[p,g[:,None]].astype('i1');a,b=pub.arc.left,pub.arc.right
    y=1000*(nv[:,a].astype('i4')-nv[:,b])-10;tie=audit.priority(test,0,len(p))
    theta=fit(train,direct)
    path=BASE/'results'/(test+'-latent.csv')
    with path.open('w',newline='') as h:
        w=csv.writer(h);w.writerow('test train method budget paid eligible true_flips confirmed decided coefficient_votes coefficient_extreme order'.split())
        for budget in (20,50,75):
            k=(budget*len(p)+99)//100
            for method in ('horizon_trained','gain_trained','horizon_uniform','residual_policy','focus_forecast','no_direction','active_width','uniform'):
                ledger=Ledger(y,nv,np.ones(len(p),bool))
                if method in ('horizon_trained','gain_trained','horizon_uniform'):
                    weights=theta if method!='horizon_uniform' else np.zeros(2)
                    ids=select_latent(pub,ledger,tie,k,p,r,ok,weights,method)
                elif method=='residual_policy':ids=residual_policy(pub,ledger,tie,k)
                else:ids=obtain(pub,y,nv,np.ones(len(p),bool),tie,k,method,5)
                assert len(ids)==len(set(ids))==k
                lo=pub.arc.lo.sum(0)+(y[ids]-pub.arc.lo[ids]).sum(0);hi=pub.arc.hi.sum(0)-(pub.arc.hi[ids]-y[ids]).sum(0)
                truth=y.sum(0)>0;positive=lo>0;negative=hi<=0
                assert not (positive&~truth).any() and not (negative&truth).any()
                w.writerow([test,train,method,budget,k,len(a),int(truth.sum()),int(positive.sum()),int((positive|negative).sum()),*theta.tolist(),' '.join(map(str,ids))]);h.flush()
if __name__=='__main__':run(*sys.argv[1:])
