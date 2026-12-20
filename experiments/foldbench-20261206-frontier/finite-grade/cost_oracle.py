"""Clairvoyant minimum paid rows for the positive certificates, with independently checkable witnesses."""
import argparse,csv,json,math
import numpy as np
import highspy
from finite import BASE,rules,public_bounds

def minimum(lo,truth,k_order,seconds):
    n=len(truth)
    flips=np.flatnonzero(truth.sum(0)>0)
    needed=flips[lo[:,flips].sum(0)<=0]
    if not len(needed):return 0,0,np.array([],int),'already-certified',len(flips),0
    need=1-lo[:,needed].sum(0);gain=truth[:,needed]-lo[:,needed]
    # Each row is bought once. Merging equal gain vectors preserves the cost.
    gain=np.minimum(gain,need)
    relevant=np.flatnonzero(gain.any(1));g=gain[relevant];assert np.all(g.sum(0)>=need)
    def trim(ids):
        total=gain[ids].sum(0)
        kept=[]
        for q in reversed(ids):
            if np.all(total-gain[q]>=need):total-=gain[q]
            else:kept.append(q)
        return np.array(kept[::-1],int)
    # Unweighted greedy feasible cover plus budget-independent blind witness.
    mask=np.ones(n,bool);remaining=need.copy();ids=[]
    while (remaining>0).any():
        value=(np.minimum(gain,remaining)/np.maximum(need,1)).sum(1)
        value[~mask]=-1
        best=int(np.argmax(value));assert value[best]>0
        ids.append(best);mask[best]=False;remaining=np.maximum(remaining-gain[best],0)
    candidates=[trim(np.asarray(ids,int)),trim(np.array(k_order,int))]
    answer=min(candidates,key=len)
    sorted_gain=np.sort(g,axis=0)[::-1]
    num=(np.cumsum(sorted_gain,axis=0)<need).sum(0)+1
    bound=int(max(num))
    if len(answer)==bound:return bound,len(answer),answer,'pair-lower-bound-met',len(flips),len(needed)
    patterns,inv,counts=np.unique(g,axis=0,return_inverse=True,return_counts=True);inv=inv.ravel()
    # For large dense problems retain a mathematically valid bracket.
    if patterns.size>1_500_000:return bound,len(answer),answer,'pair-bound/feasible',len(flips),len(needed)
    nq=len(counts);ii=np.arange(nq,dtype='i4')
    solver=highspy.Highs();solver.silent()
    for key,val in [('threads',1),('time_limit',seconds),('mip_rel_gap',0.),('random_seed',0)]:solver.setOptionValue(key,val)
    solver.addVars(nq,np.zeros(nq),counts.astype(float));solver.changeColsIntegrality(nq,ii,np.ones(nq,'u1'));solver.changeColsCost(nq,ii,np.ones(nq))
    for j,target in enumerate(need):
        s=np.flatnonzero(patterns[:,j]).astype('i4')
        solver.addRow(float(target),highspy.kHighsInf,len(s),s,patterns[s,j].astype(float))
    initial=np.zeros(n,bool);initial[answer]=True;initial=np.bincount(inv,weights=initial[relevant],minlength=nq)
    solver.setSolution(nq,ii,initial);solver.run()
    info=solver.getInfo();solution=solver.getSolution()
    if solution.value_valid:
        subsets=[relevant[np.flatnonzero(inv==i)[:v]] for i,v in enumerate(np.rint(solution.col_value).astype(int)) if v]
        if subsets:
            witness=np.concatenate(subsets)
            if np.all(gain[witness].sum(0)>=need) and len(witness)<len(answer):answer=witness
    if math.isfinite(info.mip_dual_bound):bound=max(bound,math.ceil(info.mip_dual_bound-1e-5))
    assert bound<=len(answer) and np.all(gain[answer].sum(0)>=need)
    return bound,len(answer),answer,solver.modelStatusToString(solver.getModelStatus()),len(flips),len(needed)

def work(task):
    with np.load(BASE/'data'/(task+'.npz')) as f:p,g,labels,cl=(f[k] for k in ('pred','truth','labels','classes'))
    results=[]
    for direction in ('fine-coarse','coarse-fine'):
        of,nf=rules(labels,cl,direction);old=of[p,g[:,None]];new=nf[p,g[:,None]].astype('i4')
        pub,_=public_bounds(p,old,of,nf,'joint',10);arc=pub.arc;truth=(new[:,arc.left]-new[:,arc.right])*1000-10;lo=arc.lo
        variable=np.flatnonzero((lo!=arc.hi).any(1));idx=np.r_[variable,np.flatnonzero(~(lo!=arc.hi).any(1))]
        positive=truth.sum(0)>0;low=lo.sum(0)
        if positive.any():
            # Full proposed blind residual ordering is independent of truth.
            if np.all(low[positive]>0):earliest=0
            else:
                gain=(truth[idx][:,positive]-lo[idx][:,positive])
                earliest=int(np.max((low[positive]+np.cumsum(gain,axis=0)<=0).sum(0))+1)
        else:earliest=0
        lower,upper,witness,status,flips,nonfree=minimum(lo,truth,idx,12)
        pos=lo.sum(0)+(truth[witness]-lo[witness]).sum(0)>0
        assert np.array_equal(pos,positive) and len(witness)==len(set(witness))==upper and upper<=earliest
        results.append({'direction':direction,'positive_flips':flips,'not_free':nonfree,'blind_first_full_prefix':earliest,'all_variable_rows':len(variable),'clairvoyant_lower':lower,'clairvoyant_feasible':upper,'status':status,'witness':witness.tolist()})
    (BASE/'results'/(task+'-cost-oracle.json')).write_text(json.dumps(results))
if __name__=='__main__':
    import sys
    work(sys.argv[1])
