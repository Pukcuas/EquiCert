"""Use expected paid evidence when a grading revision only adds acceptable answers."""
import numpy as np
from policies import ordered


def queue(arc, lower, upper, query, tie, mode, old_prior=.20, batch_percent=5):
    n,m=lower.shape
    free=(upper-lower).astype(float)
    low=arc.lo.sum(0,dtype='i8');high=arc.hi.sum(0,dtype='i8')
    projection=arc.old.sum(0).astype(float)/1000
    pending=arc.different.sum(0)
    seen=np.zeros(n,bool)
    successes=np.zeros(m);counts=np.zeros(m)
    order=[]
    while not seen.all():
        active=(low<=0)&(high>0)
        if not active.any():return np.array(order+ordered(np.zeros(n),tie,~seen).tolist())
        pooled=(successes.sum()+4*old_prior)/(counts.sum()+4)
        rates=(successes+12*pooled)/(counts+12)
        if mode in ('fixed_gain','focused_fixed'):rates=np.full(m,old_prior)
        if mode=='focused_old':rates=np.zeros(m)
        if mode=='pooled_gain':rates=np.full(m,pooled)
        a=arc.left[active];b=arc.right[active];diff=arc.different[:,active]
        gain=(free[:,a]*rates[a]+free[:,b]*(1-rates[b]))*diff
        forecast=projection[active].copy()
        if mode=='posterior_gain':
            forecast+=((lower[~seen][:,a]-lower[~seen][:,b]-arc.old_diff[~seen][:,active])+free[~seen][:,a]*rates[a]-free[~seen][:,b]*rates[b]).sum(0)
        behind=np.maximum(-forecast,0)/np.sqrt(1+pending[active])
        weights=1/((1+np.maximum(-low[active]/1000,0))*(1+behind)**2)
        if mode in ('focus_gain','posterior_gain','focused_old','focused_fixed'):weights=weights**2
        score=gain@weights
        sel=ordered(score,tie,~seen)[:(n*batch_percent+99)//100]
        actual=query(sel)
        assert actual.shape==(len(sel),m)
        y=1000*(actual[:,arc.left].astype('i4')-actual[:,arc.right])-10
        low+=(y-arc.lo[sel]).sum(0);high-=(arc.hi[sel]-y).sum(0)
        projection+=(y-arc.old[sel]).sum(0)/1000
        pending-=arc.different[sel].sum(0)
        successes+=(free[sel]*(actual-lower[sel])).sum(0);counts+=free[sel].sum(0)
        seen[sel]=True;order.extend(sel.tolist())
    return np.array(order)
