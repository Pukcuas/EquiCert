"""Select entire prospective certificates before allocating the next paid batch."""
import math
import numpy as np
from common import ordered

def posterior_inputs(pub):
    arc=pub.arc;x=arc.bits
    same=arc.groups[:,:,None]==arc.groups[:,None,:]
    mass=same.mean(2)
    # A popular answer should count once when fitting the revision rate.
    weights=1/np.maximum(same.sum(2),1)
    category=x.astype(int)*15+np.minimum((mass*5).astype(int),4)*3+np.minimum((x.mean(1)*3).astype(int),2)[:,None]
    return mass,weights,category


def predict(pub,rows,observed,kept,weights,mass,category):
    arc=pub.arc;x=arc.bits
    base=.85*x+.15*mass
    if len(rows):
        # Calibration uses only paid rows. Shrink class and model estimates
        # to old correctness/popularity before the audit has enough evidence.
        w=weights[rows]
        labels=observed*kept[:,None]
        cnt=np.bincount(category[rows].ravel(),w.ravel(),minlength=30)
        wins=np.bincount(category[rows].ravel(),(w*labels).ravel(),minlength=30)
        rate=(5*base+wins[category])/(5+cnt[category])
        adjustment=(labels-rate[rows]).sum(0)/(12+len(rows))
        p=np.clip(rate+adjustment,0,1)
        retention=(kept.sum()+10)/(len(kept)+10) if pub.has_withdrawals else 1.
    else:
        p=base
        retention=.97 if pub.has_withdrawals else 1.
    p=np.clip(p,pub.lower,pub.upper)
    return p,retention


def certificates(gain,prob,excess,budget,tie,base,lookahead):
    n,p=gain.shape
    chosen=np.zeros(n,bool)
    covered=np.zeros(p,bool)
    if not p:return chosen,covered
    # The tie-breaking share is global: two equally valuable rows for one
    # pair need not be equally useful to the other pairs in the same budget.
    scale=base/(base.max()+1e-15)
    rank=np.argsort(-(gain*(1+.18*scale[:,None])+1e-10*(n-tie[:,None])/max(n,1)),axis=0,kind='stable')
    ordered_gain=np.take_along_axis(gain,rank,axis=0)
    total=gain.sum(0)
    need=np.maximum(total-excess,0)
    while chosen.sum()<budget:
        paid=gain[chosen].sum(0) if chosen.any() else np.zeros(p)
        remaining=need-paid
        covered|=remaining<=1e-9
        available=~chosen[rank]
        cumulative=np.cumsum(ordered_gain*available,axis=0)
        found=cumulative>=remaining[None,:]-1e-9
        end=found.argmax(0)
        unit_count=np.cumsum(available,axis=0)
        costs=unit_count[end,np.arange(p)]
        valid=(~covered)&found.any(0)&(costs>0)&(costs<=budget-chosen.sum())
        if not valid.any():break
        quality=prob/(1+costs)**1.3
        best=np.flatnonzero(valid)[np.argmax(quality[valid])]
        ids=rank[:end[best]+1,best];chosen[ids]=True
        covered[best]=True
    return chosen,covered


def select(pub,ledger,tie,budget,method,batch_pct=5):
    arc=pub.arc;n=len(tie);batch=(n*batch_pct+99)//100
    low=arc.lo.sum(0).astype('i8');high=arc.hi.sum(0).astype('i8')
    paid_value=np.zeros(len(low),float)
    old_projection=arc.old.sum(0).astype(float)/1000
    different=arc.different
    initial=different.sum(0);pending=initial.copy()
    delta_sum=np.zeros(len(low),float)
    all_width=(arc.hi-arc.lo)/1000
    mass,train_weight,category=posterior_inputs(pub)
    hist=[];values=[];keeps=[]
    while len(hist)<budget:
        rows=np.flatnonzero(~ledger.seen);k=budget-len(hist)
        active=(low<=0)&(high>0)
        if not active.any():
            return np.r_[hist,rows[np.argsort(tie[rows])][:k]].astype('i4')
        js=np.flatnonzero(active);width=all_width[np.ix_(rows,js)]
        a,b=arc.left[js],arc.right[js]
        p,ret=predict(pub,np.array(hist,dtype=int),np.array(values),np.array(keeps,dtype=bool),train_weight,mass,category)
        lc=arc.lo[np.ix_(rows,js)]/1000;hc=arc.hi[np.ix_(rows,js)]/1000
        estimated=np.clip(p[rows][:,a]-p[rows][:,b]-pub.margin*ret/1000,lc,hc)
        projected=paid_value[js]+estimated.sum(0)
        variances=p*(1-p)
        variance=((variances[rows][:,a]+variances[rows][:,b])*different[np.ix_(rows,js)]).sum(0)
        sd=np.sqrt(1+variance)
        z=np.clip(projected/sd,-8,8)
        prob=np.array([.5*math.erfc(-v/math.sqrt(2)) for v in z])
        excess=np.maximum(.55,projected+sd*np.exp(-z*z/2)/(np.sqrt(2*np.pi)*np.maximum(prob,1e-18)))
        # Conditional planning can hedge against the old label being wrong.
        g=np.clip((estimated-lc)*.85+width*.075,0,width)
        deficit=np.maximum(-low[js]/1000,0)
        old_forecast=old_projection[js]+pending[js]*delta_sum[js]/(12+initial[js]-pending[js])
        base_weight=1/((1+deficit)*(1+np.maximum(-old_forecast,0)/np.sqrt(1+pending[js]))**2)
        if method.startswith('horizon'):
            # Exact screen: even the most informative k rows cannot finish
            # a certificate whose total available width falls below its deficit.
            top = np.partition(width, len(rows)-k, axis=0)[-k:].sum(0)
            possible = top > deficit + 1e-9
            # Estimate how much of the remaining deficit a good k-row panel
            # could actually close. A conservative positive floor preserves
            # coverage for misspecified outcome forecasts.
            best_gain = np.partition(g, len(rows)-k, axis=0)[-k:].sum(0)
            finish = np.clip((best_gain-deficit)/np.sqrt(1+best_gain)*1.5, -8, 8)
            tilt = .025 + 1/(1+np.exp(-finish))
            target = possible * base_weight**2 * tilt
            if method=='horizon_screen':target = possible * base_weight**2
            if method=='horizon_model':target = possible * (.015+prob) * tilt/(1+deficit)**2
            if method=='horizon_blend':target *= np.sqrt(.02+prob)
            unit = g if method in ('horizon_model','horizon_gain') else width
            score = unit @ target
            if not np.any(score):score = width @ (base_weight**2)
        elif method in ('power3','power5','power8'):
            score=width@(base_weight**int(method[5:]))
        else:
            weight=(.015+prob)/(1+deficit)**1.6
            score=g@weight
            if method in ('pack','pack_width','pack_conservative','pack_partial'):
                planning_gain=width*.5 if method=='pack_width' else g
                penalty=excess*(.5 if method=='pack_conservative' else 1)
                pool=np.argsort(-weight,kind='stable')[:min(48,len(js))]
                chosen,covered=certificates(planning_gain[:,pool],prob[pool],penalty[pool],k,tie[rows],score,True)
                if covered.any() and chosen.any():
                    coverage=planning_gain[:,pool]@(weight[pool]*covered)
                    score=score/(score.max()+1e-15)+coverage/(coverage.max()+1e-15)
                    if method=='pack_partial':score+=chosen*.9
                    else:score+=chosen*3
        local_order=ordered(score,tie[rows])
        sel=rows[local_order[:min(k,batch)]]
        truth,fresh,keep=ledger.buy(sel)
        low+=(truth-arc.lo[sel]).sum(0);high-=(arc.hi[sel]-truth).sum(0)
        paid_value+=truth.sum(0)/1000
        old_projection+=(truth-arc.old[sel]).sum(0)/1000
        delta_sum+=((truth-arc.old[sel])*different[sel]).sum(0)/1000
        pending-=different[sel].sum(0)
        hist.extend(sel.tolist());values.extend(fresh.tolist());keeps.extend(keep.tolist())
    return np.asarray(hist,dtype='i4')
