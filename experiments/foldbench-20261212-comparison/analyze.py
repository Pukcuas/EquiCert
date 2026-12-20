"""Independent budget verification, matched comparisons and post hoc upper bounds."""
from compare import *
from finite import table
from collections import Counter,defaultdict
from math import comb
from scipy.optimize import milp,Bounds,LinearConstraint
from functools import cache
from importlib.metadata import version
QA_BOARDS=tuple(p.stem for p in sorted(QA.glob("*.npz")))
BOARDS=QA_BOARDS+SPECIAL+FRESH
METHODS=(*STATIC,*DYNAMIC,"tiny","apw",*HEAVY)
PRIME="pack_width"
REPS=5000
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def avg(x):
    a=[i for i in x if i is not None]
    return float(np.mean(a)) if a else None
def results(b):
    with gzip.open(OUT/f"{b}.jsonl.gz","rt") as f:return [json.loads(l) for l in f]
def read_legacy():
    d={}
    for path in (OLD/'results').glob('*queries.csv'):
        for r in rows(path):
            s=int(r['seed'])
            if s not in SEEDS:continue
            d[r['board'],r['method'].replace('li_xiong_',''),int(r['budget']),s]=r
    return d
def recheck(board,v,rr,prev,agrees):
    pub,y,new,keep=v
    a=pub.arc
    x=a.bits.astype('i8')
    n,m=x.shape
    totals=x.sum(0)
    a1,b1=np.where((totals[None,:]-totals[:,None])*1000>10*n)
    assert sorted(zip(a1,b1))==sorted(zip(a.left,a.right))
    eq=(a.groups[:,a1]==a.groups[:,b1])
    delta=1000*(new[:,a1].astype('i8')-new[:,b1])
    actual=(delta-10)*keep[:,None]
    assert np.all(delta[eq]==0)
    truth=actual.sum(0)>0
    lower=np.where(eq,-10,1000*(pub.lower[:,a1].astype(int)-pub.upper[:,b1])-10)
    upper=np.where(eq,0 if pub.has_withdrawals else -10,1000*(pub.upper[:,a1].astype(int)-pub.lower[:,b1])-10)
    assert (lower<=actual).all() and (upper>=actual).all()
    methods=[x for x in METHODS if x!="apw" or n<=600]
    assert Counter((r['method'],r['budget'],r['seed']) for r in rr)==Counter((s,u,t) for s in methods for u in BUDGETS for t in SEEDS)
    for r in rr:
        z=np.array(r["ids"])
        assert r['board']==board and r['systems']==m and r['n']==n
        assert len(z)==len(set(z))==r["paid"]==(n*r['budget']+99)//100
        assert min(z)>=0 and max(z)<n
        rest=np.ones(n,bool)
        rest[z]=False
        seen=actual[z].sum(0)
        pos=seen+lower[rest].sum(0)>0
        neg=seen+upper[rest].sum(0)<=0
        assert not (pos & ~truth).any() and not (neg & truth).any()
        assert [int(t.sum()) for t in (truth,pos,pos|neg)]==[r['flips'],r['yes'],r['decided']]
        assert len(truth)==r['eligible']
        h=(board,r['method'],r['budget'],r['seed'])
        if h in prev:
            o=prev[h]
            agrees.append(dict(board=board,method=h[1],budget=h[2],seed=h[3],
              same_ids=int(r['ids']==list(map(int,o['order'].split()))),
              same_verdict_counts=int((r['yes'],r['decided'])==(int(o['confirmed']),int(o['decided'])))))
    return dict(board=board,source=source_tag(board),n=n,systems=m,kept=int(keep.sum()),eligible=len(truth),
        flips=int(truth.sum()),yes0=int((lower.sum(0)>0).sum()),negative0=int((upper.sum(0)<=0).sum()),
        schedules=len(rr),judgments=len(rr)*len(truth),errors=0)
def aggregate(records):
    aset=defaultdict(list)
    for r in records:
        aset[r['source'],r['budget'],r['method']].append(r)
    by=defaultdict(dict)
    summaries=[]
    for (src,b,m),rr in sorted(aset.items()):
        board=sorted(set(x['board'] for x in rr))
        ids={i:j for j,i in enumerate(board)}
        mat=np.zeros((len(board),len(SEEDS)))
        den=np.zeros(len(board),int)
        for x in rr:
            i=ids[x['board']]
            mat[i,x['seed']]=x['yes']
            den[i]=x['flips']
        assert len(rr)==mat.size
        by[src,b][m]=(board,mat.mean(1),den)
        total=mat.sum(0)
        nz=den>0
        y=total.mean()
        samples0=[r for r in rr if r['seed']==0]
        a=dict(source=src,budget=b,method=m,boards=len(board),positive_boards=int(nz.sum()),
              paid=sum(x['paid'] for x in samples0),n=sum(x['n'] for x in samples0),
              eligible=sum(x['eligible'] for x in samples0),flips=den.sum(),yes=y,
              yes_s0=total[0],yes_s1=total[1],yes_s2=total[2],sd=total.std(ddof=1),
              micro_pct=100*y/den.sum() if nz.any() else None,
              macro_pct=100*(mat.mean(1)[nz]/den[nz]).mean() if nz.any() else None,
              decided=sum(x['decided'] for x in rr)/3,avg_tau=avg(x['tau'] for x in rr),
              valid_tau=sum(x["tau"] is not None for x in rr),avg_mae=avg(x['mae'] for x in rr),
              native_tau=avg(x['native_tau'] for x in rr),valid_native_tau=sum(x['native_tau'] is not None for x in rr),
              native_mae=avg(x['native_mae'] for x in rr),avg_pad_total=sum(x.get('pad',0) for x in rr)/3)
        summaries.append(a)
    table('summary.csv',summaries)
    tests=[]
    for (source,b),mm in by.items():
        if source not in ('mmlu','platinum'):continue
        boards,v,den=mm[PRIME]
        rng=np.random.default_rng(20261212)
        idx=rng.integers(len(v),size=(REPS,len(v)))
        divisor=den[idx].sum(1)
        for ref,(ids,w,other) in mm.items():
            if ref==PRIME or ids!=boards:continue
            assert np.array_equal(other,den)
            d=v-w
            ok=divisor>0
            boot=100*d[idx].sum(1)[ok]/divisor[ok]
            lo,hi=np.percentile(boot,[2.5,97.5])
            tests.append(dict(source=source,budget=b,opponent=ref,delta_pp=d.sum()*100/den.sum(),lo=lo,hi=hi,
                 draws=REPS,defined=len(boot),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),
                 positive_ties=int(((d==0)&(den>0)).sum()),macro_delta_pp=100*np.mean(d[den>0]/den[den>0])))
    table('bootstrap.csv',tests)

@cache
def ways(n,k):return comb(n,k) if 0<=k<=n else 0
@cache
def favourable(n,k,q,c1,c2):
    c0=n-c1-c2
    if q>min(k,c2)*2+min(max(0,k-c2),c1):return 0
    return sum(ways(c2,i)*ways(c1,j)*ways(c0,k-i-j)
               for i in range(max(0,k-c1-c0),min(c2,k)+1)
               for j in range(max(0,k-i-c0,q-2*i),min(c1,k-i)+1))
def clairvoyant(name,v,b,bank,all_rows):
    pub,y,_,_=v
    a=pub.arc
    n=len(y)
    k=(n*b+99)//100
    true=np.flatnonzero(y.sum(0)>0)
    low=a.lo[:,true].sum(0)
    g=(y[:,true]-a.lo[:,true]).astype('i8')
    need=1-low
    if not pub.has_withdrawals:
        assert not (g%1000).any()
        g//=1000
        need=(need+999)//1000
    cumulative=np.sort(g,axis=0)[::-1].cumsum(0)
    minimum=np.where(need<=0,0,(cumulative>=need).argmax(0)+1)
    numerator=0
    exact=name in SPECIAL+FRESH
    if exact:
        for j,t in enumerate(true):
            c1,c2=int((g[:,j]==1).sum()),int((g[:,j]==2).sum())
            num=favourable(n,k,int(need[j]),c1,c2)
            numerator+=num
            all_rows.append(dict(board=name,budget=b,left=int(a.left[t]),right=int(a.right[t]),minimum=int(minimum[j]),
                q=int(need[j]),ones=c1,twos=c2,num=num,den=comb(n,k)))
    potential=(minimum<=k)
    h=int(potential.sum())
    live=potential&(minimum>0)
    src='trivial'
    upper=h
    ids=np.arange(k)
    def score(z):return int((g[z].sum(0)>=need).sum())
    if (name,b) in bank:
        ids,u,lower,upper=bank[name,b]
        assert u==h and score(ids)==lower
        src='archived_verified_witness'
    elif live.any():
        best=max((r for r in results(name) if r['budget']==b),key=lambda r:r['yes'])
        ids=np.array(best['ids'])
        if score(ids)==h:src="bound_met"
        else:
            d=need[live]
            patterns,idx,cap=np.unique(np.minimum(g[:,live],d),axis=0,return_counts=True,return_inverse=True)
            cols=len(d);vlen=len(cap)
            mat=np.vstack((np.r_[np.ones(vlen),np.zeros(cols)],np.c_[patterns.T,-np.diag(d)]))
            res=milp(c=np.r_[np.zeros(vlen),-np.ones(cols)],integrality=1,
                bounds=Bounds(0,np.r_[cap,np.ones(cols)]),
                constraints=LinearConstraint(mat,np.r_[k,np.zeros(cols)],np.r_[k,np.full(cols,np.inf)]),
                options={'time_limit':12.,'mip_rel_gap':0.0})
            src='optimal' if res.success else 'limit_'+str(res.status)
            if res.x is not None:
                use=np.rint(res.x[:vlen]).astype(int)
                rows=np.concatenate([np.flatnonzero(idx.ravel()==i)[:c] for i,c in enumerate(use) if c])
                assert len(rows)==k
                if score(rows)>score(ids):ids=rows
                if res.mip_dual_bound is not None and np.isfinite(res.mip_dual_bound):
                    upper=min(h,int((minimum==0).sum())+int(np.floor(-res.mip_dual_bound+1e-5)))
    assert len(ids)==len(set(ids))==k and min(ids)>=0 and max(ids)<n
    feasible=score(ids)
    assert feasible<=upper<=h
    assert feasible==int(((a.lo.sum(0)+(y[ids]-a.lo[ids]).sum(0))>0).sum())
    return dict(board=name,source=source_tag(name),budget=b,paid=k,n=n,flips=len(true),
        min_first=int(minimum.min()) if len(true) else None,individual=h,feasible=feasible,upper=upper,
        solved=int(feasible==upper),status=src,uniform_exact=numerator/comb(n,k) if exact else None,
        ids=" ".join(map(str,ids)))

def run():
    prev=read_legacy()
    bank={}
    for r in rows(FRONT.parent/'foldbench-20261206-budget/results/shared-oracle-final.csv'):
        bank[r['board'],50]=(np.array(list(map(int,r['chosen_rows'].split()))),int(r['individual_ceiling']),
            int(r['shared_feasible']),int(r['shared_upper']))
    for n in ('trec19-mean','trec20-loosen'):
        r=rows(FRONT/f'results/oracle-{n}.csv')[0]
        bank[n,50]=(np.array(list(map(int,r['order'].split()))),int(r['individual_upper']),
            int(r['joint_feasible']),int(r['joint_upper']))
    records=[];checks=[];overlap=[];bounds=[];single=[]
    assert len(BOARDS)==83
    for board in BOARDS:
        v=load(board)
        rr=results(board)
        checks.append(recheck(board,v,rr,prev,overlap))
        for r in rr:records.append({k:v for k,v in r.items() if k not in ('ids','draw_prob','weights','pad')}|{'pad':r.get('pad',0)})
        for b in (BUDGETS if board in FRESH+SPECIAL[3:] else (50,)):
            bounds.append(clairvoyant(board,v,b,bank,single))
        if board in FRESH+SPECIAL:print(board,[(x['budget'],x['individual'],x['feasible'],x['upper']) for x in bounds if x['board']==board],flush=True)
    assert len(prev)==len(overlap)
    table("seeds.csv",records)
    table("rechecked.csv",checks)
    table("prior_check.csv",overlap)
    table("oracle.csv",bounds)
    table("individual.csv",single)
    aggregate(records)
    print('verified',len(records),'pair decisions',sum(x['judgments'] for x in checks),
          'overlap',len(overlap),sum(x["same_ids"] for x in overlap),sum(x["same_verdict_counts"] for x in overlap),flush=True)
    (OUT/"versions.json").write_text(json.dumps({"python":sys.version,**{x:version(x) for x in
        ('numpy','scipy','scikit-learn','torch','kmedoids','threadpoolctl','joblib','tqdm')}},indent=2))
if __name__=="__main__":run()
