"""Paired board inference. Independently reconstruct selected certificates from raw scores."""
from study import *
from collections import defaultdict
import statistics as st
def records(name):
    with gzip.open(R/(name+'.jsonl.gz'),'rt') as f:
        yield from map(json.loads,f)
def read(name):
    with (R/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def sourcecheck():
    hist={};stops={};dist=[];cards=[];witnesses=[];ng=0
    for ext in ['','_external','_heavy','_apw']:
        allruns=defaultdict(list)
        for r in records('routes'+ext):
            allruns[r['board']].append(r)
        cr={(r['board'],r['method'],int(r['budget']),int(r['seed']),r['verifier']):r for r in read('cross'+ext)}
        for b,book in allruns.items():
            v,k,s=data(b)
            file=(R if b in EXT else QA)/(b+'.npz')
            f=np.load(file);x=f['choices'];old=f['old'].astype('i8');gold=f['revised'].astype('i8')
            keep=f['repair_keep'].astype('i8');n=len(old)
            rev=keep@gold;tot=old.sum(0)
            l,u=np.where((tot[None,:]-tot[:,None])*100>n)
            assert sorted(zip(l,u))==sorted(zip(v[0].arc.left,v[0].arc.right))
            # Store in the same unordered-pair index order as the logged trajectories.
            ix=np.lexsort((np.maximum(l,u),np.minimum(l,u)))
            l,u=l[ix],u[ix]
            assert np.array_equal(l,v[0].arc.left) and np.array_equal(u,v[0].arc.right)
            truth=(rev[l]-rev[u])*100>keep.sum()
            z=keep[:,None]*(100*(gold[:,l]-gold[:,u])-1)
            eq=x[:,l]==x[:,u];same=old[:,l]==old[:,u]
            weak=same if k==2 else same & (old[:,l]==1) & s[:,None]
            crowded=np.zeros_like(eq)
            for grade in (0,1):
                for i in range(n):
                    a=x[i,old[i]==grade]
                    if len(a)>1 and len(set(a))==1:crowded[i]|=same[i]&(old[i,l]==grade)
            assert not (weak&~eq).any()
            mats={'bits':weak,'unanimous':crowded|weak,'full':eq}
            for vv,matched in mats.items():
                lo=100*matched.astype('i4')-101
                hi=np.where(matched,(-1 if b in EXT else 0),99)
                assert np.all((lo<=z)&(z<=hi))
                mass=np.where(truth,z-lo,hi-z)
                need=np.where(truth,1-lo.sum(0),hi.sum(0))
                curve=np.cumsum(np.sort(mass,axis=0)[::-1],axis=0)
                earliest=np.sum(curve<need,axis=0)+(need>0)
                assert (earliest<=n).all()
                if ext not in ('_heavy','_apw'):
                    for j in range(len(l)):
                        dist.append(dict(board=b,source=src(b),view=vv,i=int(l[j]),j=int(u[j]),flip=int(truth[j]),n=n,
                                    earliest=int(earliest[j]),old=int(tot[l[j]]-tot[u[j]]),gold=int(rev[l[j]]-rev[u[j]]),
                                    kept=int(keep.sum()),equal=int(matched[:,j].sum())))
                for r in book:
                    key=(b,r['method'],r['budget'],r['seed'],vv)
                    c=cr.pop(key);ids=np.array(r['ids'],int)
                    assert len(ids)==len(set(ids))==r['paid']==(n*r['budget']+99)//100
                    assert ids.min()>=0 and ids.max()<n
                    low=lo.sum(0)+(z[ids]-lo[ids]).sum(0)
                    upper=hi.sum(0)+(z[ids]-hi[ids]).sum(0)
                    p=low>0;neg=upper<=0
                    assert not np.any((p&~truth)|(neg&truth))
                    assert int(c['yes'])==p.sum() and int(c['decided'])==(p|neg).sum()
                    assert int(c['flips'])==truth.sum() and int(c['eligible'])==len(truth)
                    if r['archive']==vv:
                        for fld in ('flips','eligible','yes','decided'):assert int(c[fld])==r[fld]
                    assert np.all(earliest[p|neg]<=len(ids))
                    if r['budget']==50 and r['seed']==0 and r['method']=='pack_width':
                        for j in np.flatnonzero(truth):
                            witnesses.append(dict(board=b,source=src(b),archive=vv,A=int(l[j]),B=int(u[j]),modelA=str(f['names'][l[j]]),modelB=str(f['names'][u[j]]),
                              old=int(tot[l[j]]-tot[u[j]]),gold=int(rev[l[j]]-rev[u[j]]),n=n,kept=int(keep.sum()),lower=int(low[j]),
                              upper=int(upper[j]),paid=len(ids),needed=int(earliest[j]),yes=int(p[j])))
                    ng+=len(l)
                    hist[key]=(int(p.sum()),int((p|neg).sum()),int(truth.sum()),len(l))
        assert not cr
    for ext in ['','_external']:
        for r in records('times'+ext):
            assert len(set(r['order']))==r['n'] and len(r['first_paid'])==r['pairs']
            assert max(r['first_paid'],default=0)==r['to100']
            stops[r['board'],r['seed'],r['planner'],r['verifier']]=r
    lower=defaultdict(list)
    for d in dist:
        lower[d['board'],d['view']].append(d['earliest'])
    for r in stops.values():
        bp=r['board'],r['verifier']
        assert np.all(np.array(r['first_paid'])>=np.array(lower[bp]))
    for d in dist:
        for seed in SEEDS:
            key=d['board'],seed,d['view'],d['view']
            if key not in stops:raise ValueError(key)
    store_csv('individual_cost.csv',dist);store_csv('witness.csv',witnesses)
    print('checked',len(hist),'panels',ng,'pair positions',len(dist),'hindsight costs')
    return hist,stops
def boot(hist,times):
    out=[];decomp=[]
    methods=['answers','qbc_margin','qbc_entropy','pack','focus_forecast','vma','pack_bits','pack_unanimous','tiny_irt_d2','var','active_width','old_bits','uniform','fisher','sawade','amc','selector_fixed']
    for group in ('mmlu','platinum','chaos','wanli'):
        bs=[b for b in (*QA_BOARDS,'wanli') if src(b)==group]
        rng=np.random.default_rng(20261213)
        counts=rng.multinomial(len(bs),np.full(len(bs),1/len(bs)),size=5000)
        for metric,idx in [('yes',0),('decided',1)]:
            for pct in BUDGETS:
                for target in methods+['interaction','upgrade','wrong_verifier','replan','upgrade_one','replan_one']:
                    nums=[];denoms=[];delta=[]
                    if group=='platinum' and target=='selector_fixed':continue
                    for b in bs:
                        for seed in SEEDS:
                            get=lambda m,z:hist[b,m,pct,seed,z]
                            ff=get('pack_width','full');bf=get('pack_bits','full');bb=get('pack_bits','bits');fb=get('pack_width','bits')
                            uu=get('pack_unanimous','unanimous');bu=get('pack_bits','unanimous')
                            den=ff[idx+2]
                            effect={'upgrade':bf[idx]-bb[idx],'replan':ff[idx]-bf[idx],'wrong_verifier':fb[idx]-bb[idx],
                              'interaction':ff[idx]-fb[idx]-bf[idx]+bb[idx],'upgrade_one':bu[idx]-bb[idx],'replan_one':uu[idx]-bu[idx]}
                            if target in effect:d=effect[target]
                            else:d=ff[idx]-get(target,{'pack_bits':'bits','pack_unanimous':'unanimous'}.get(target,'full'))[idx]
                            nums.append(d);denoms.append(den)
                            if metric=='yes' and pct==50 and target=='interaction':
                                decomp.append(dict(board=b,source=group,seed=seed,flips=den,bits_bits=bb[0],bits_full=bf[0],
                                      full_bits=fb[0],full_full=ff[0],**effect))
                    diff=np.array(nums).reshape(-1,3);num=diff.mean(1)
                    den=np.array(denoms).reshape(-1,3)[:,0]
                    if not den.sum():continue
                    boot_d=counts@den
                    boot_n=counts@num
                    ci=100*boot_n[boot_d>0]/boot_d[boot_d>0]
                    nn=den>0
                    jack=[100*(num.sum()-num[i])/(den.sum()-den[i]) for i in range(len(bs)) if den[i]<den.sum()]
                    row=dict(source=group,metric=metric,budget=pct,base=target,change=float(num.sum()),sd=float(diff.sum(0).std(ddof=1)),
                            micro=100*num.sum()/den.sum(),macro=100*np.mean(num[nn]/den[nn]),boards=int(nn.sum()),valid=len(ci),
                            left=float(np.quantile(ci,.025)) if nn.sum()>=2 else '',right=float(np.quantile(ci,.975)) if nn.sum()>=2 else '',
                            wins=int((num[nn]>0).sum()),ties=int((num[nn]==0).sum()),losses=int((num[nn]<0).sum()),
                            jack_min=min(jack,default=''),jack_max=max(jack,default=''))
                    out.append(row)
        for z in ('bits','unanimous','full'):
            for seed in SEEDS:
                for b in bs:
                    r=times[b,seed,z,z]
                    assert r['to90']<=r['to100']<=r['n']
    store_csv('intervals.csv',out);store_csv('mechanism.csv',decomp)
if __name__=='__main__':
    boot(*sourcecheck())
