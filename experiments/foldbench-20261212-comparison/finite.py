"""Counterfactual relevance, minimax check, and paid stopping experiments."""
from compare import *
from functools import cache
import importlib.util
import numpy.matlib
import scipy.stats as stats
F=FRONT/'finite-grade'
spec=importlib.util.spec_from_file_location("check_finite",F/"verify.py")
finite=importlib.util.module_from_spec(spec)
spec.loader.exec_module(finite)
cond_entropy=source_fn("aistats_picker.py","compute_entropies","ModelPicker",{"stats":stats})
update=source_fn("aistats_picker.py","update_posterior","ModelPicker")
tasks=json.loads((OLD/"protocol.json").read_text())["ordinal_boards"]

def table(file,rows):
    with (OUT/file).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

supports=((0,1),(0,2),(0,1,2))
@cache
def bellman(t,q):
    if q<=0 or q>t[0]+2*sum(t[1:]):return 0
    return min(1+max(bellman(remove(t,i),q-z) for z in supports[i])
               for i,u in enumerate(t) if u)

def remove(t,i):
    return tuple(x-int(j==i) for j,x in enumerate(t))

@cache
def attainable(t):
    if not any(t):return {0}
    i=next(j for j,x in enumerate(t) if x)
    return {x+d for x in attainable(remove(t,i)) for d in supports[i]}

def test_theory():
    counts=[]
    for n in range(1,13):
        for a in range(n+1):
            for b in range(n+1-a):
                c=n-a-b
                t=(a,b,c)
                for q in range(1,a+2*(b+c)+1):
                    brute=sum(u for i,u in enumerate(t)
                        if u and any(q-max(supports[i])<=s<q for s in attainable(remove(t,i))))
                    rule=n-int(a==1 and c==0 and q%2==0)
                    opt=bellman(t,q)
                    assert opt==rule==brute
                    counts.append(dict(a=a,b=b,c=c,q=q,critical=brute,worst=opt,exception=int(rule<n)))
    table("bellman.csv",counts)
    print("games",len(counts),"exceptions",sum(x['exception'] for x in counts),flush=True)

def relevance(task,direction,vals):
    lo,hi,y,ident,a,b,names,ok,keys,pred,rule,old_rule,old,family=vals
    L,U=lo.sum(0),hi.sum(0)
    live=(L<=0)&(U>0)
    q=(-L[live])//1000+1
    w=((hi[:,live]-lo[:,live])//1000).astype('i1')
    assert np.all((0<=w)&(w<=2))
    # Only pairs with exactly one width-one row can have a parity exception.
    maybe=np.flatnonzero(((w==1).sum(0)==1)&(q%2==0))
    critical=(w>0)
    for j in maybe:
        i=np.flatnonzero(live)[j]
        alternative=(rule[pred[:,a[i]]]==rule[pred[:,b[i]]])&ok
        if not np.any((w[:,j]==2)&alternative.any(1)):
            critical[w[:,j]==1,j]=False
    necessary=critical.any(1)
    v=(hi>lo).any(1)
    count=critical.sum(0)
    drop=~necessary
    assert np.array_equal(((y[necessary].sum(0)+lo[drop].sum(0))>0),
                          ((y[necessary].sum(0)+hi[drop].sum(0))>0))
    np.savez_compressed(OUT/f'pivotal-{task}-{direction}.npz',
                        ids=ident[necessary],row=np.flatnonzero(necessary),
                        pair=np.flatnonzero(live),per_pair=count,
                        mask=np.packbits(critical[necessary],axis=1))
    return dict(board=task,direction=direction,n=len(lo),m=len(names),pairs=len(L),
                flips=int((y.sum(0)>0).sum()),at_zero=int((L>0).sum()),open=int(live.sum()),
                variable=int(v.sum()),live_rows=int((w>0).any(1).sum()),
                parity_excluded=int(((w>0)&~critical).sum()),hardest=int(count.max(initial=0)),
                universal=int(necessary.sum()))

def trial(task,vals):
    lo,hi,y,ident,a,b,names,ok,keys,pred,rule,old_rule,old,family=vals
    n,m=pred.shape
    L,U=lo.sum(0),hi.sum(0)
    pending=(L<=0)&(U>0)
    pool=np.flatnonzero((hi[:,pending]>lo[:,pending]).any(1))
    variable=np.flatnonzero((hi>lo).any(1))
    # ID, with no dynamic filtering. The verifier restarts for every rule.
    k=0
    low=L.copy()
    high=U.copy()
    for i in variable:
        if ((low>0)|(high<=0)).all():break
        low+=y[i]-lo[i]
        high-=hi[i]-y[i]
        k+=1
    yield dict(board=task,method="id_static",seed=0,paid=k,ids=variable[:k].tolist(),
               proxy_unique=None,raw_unique=None)
    z=pred[pool]
    assert not old[pool].any()
    allowed=ok[pool].astype(float)
    weight=allowed/allowed.sum(1,keepdims=True)
    scores=rule[z].astype('i4')
    proxy=np.einsum('ijk,ik->ij',scores,weight)
    # Hara et al. (11), old votes normalized over all non-abstaining systems.
    # This is a forecast of label frequency, not an extra observed grade.
    labels=np.arange(rule.shape[1])
    count=(z[:,:,None]==labels).sum(1)
    votes=np.divide(count,count.sum(1,keepdims=True),out=weight.copy(),where=count.sum(1,keepdims=True)>0)
    hits=scores.sum(1)
    loss=np.sum(votes*hits*(m-hits),axis=1)+.01
    loss2=np.sqrt(np.sum(votes*hits*(m-hits),axis=1))+.01
    _,classes=np.unique(rule[:-1],axis=0,return_inverse=True)
    coarse=np.r_[classes,-1][z]
    cls=int(classes.max())+1
    diversity=(z[:,:,None]!=z[:,None,:]).sum((1,2))
    methods=("id_active","random_active","diversity","avg","var","rho","tau_c","lcmd","maxdist",
             "hara","sqrt_disagreement","picker","width","product")
    metrics=old_metrics(proxy) if len(pool) else {}
    # Work in exact integer units of the raw score sum.
    j=np.flatnonzero(pending)
    r0=(-L[j])//1000+1
    s0=(U[j]+999)//1000
    w=(hi[np.ix_(pool,j)]-lo[np.ix_(pool,j)])//1000
    assert np.all(w.sum(0)==r0+s0-1)
    contribution=scores[:,a[j],:]-scores[:,b[j],:]
    gain=contribution-((lo[np.ix_(pool,j)]+10)//1000)[:,:,None]
    actual=(y[np.ix_(pool,j)]-lo[np.ix_(pool,j)])//1000
    for seed in SEEDS:
        tie=audit.priority(task,seed,n)[pool]
        rng=np.random.default_rng(seed)
        clocks=rng.exponential(size=len(pool))
        for method in methods:
            if seed and method in ("id_active","width","product"):continue
            idx=np.arange(len(pool))
            if method in metrics:
                fixed=-metrics[method]
            elif method in ("lcmd","maxdist") and len(pool):
                fixed=distance_order(proxy,tie,method=="lcmd").argsort()
            elif method=="diversity":
                fixed=-diversity
            elif method in ("hara","sqrt_disagreement"):
                fixed=clocks/(loss if method=="hara" else loss2)
            elif method=="random_active":fixed=tie
            else:fixed=idx
            posterior=np.ones(m)/m
            r,s=r0.copy(),s0.copy()
            taken=np.zeros(len(pool),bool)
            order=[]
            while ((r>0)&(s>0)).any():
                live=np.flatnonzero((r>0)&(s>0))
                active=np.flatnonzero((w[:,live]>0).any(1)&~taken)
                if method=="width":
                    priority=-w[np.ix_(active,live)].sum(1)
                elif method=="product":
                    g=gain[active][:,live,:]
                    h=w[np.ix_(active,live)][:,:,None]-g
                    after=np.maximum(0,r[live,None]-g)*np.maximum(0,s[live,None]-h)
                    priority=np.einsum('ijk,ik->i',after,weight[active])
                elif method=="picker":
                    priority=np.asarray(cond_entropy(None,coarse[active],posterior,m,cls,.54/.46)).ravel()
                else:
                    priority=fixed[active]
                lex=idx if method in ("id_active","width","product") else tie
                u=active[np.lexsort((lex[active],priority))[0]]
                order.append(int(pool[u]))
                taken[u]=True
                if method=="picker":
                    posterior=update(None,posterior,coarse[u],classes[keys[pool[u]]],.54/.46)
                r-=actual[u]
                s-=w[u]-actual[u]
            # Reconstruct full decisions from the paid answers, including initially closed pairs.
            low=L+(y[order]-lo[order]).sum(0)
            high=U+(y[order]-hi[order]).sum(0)
            assert np.all((low>0)|(high<=0)) and np.array_equal(low>0,y.sum(0)>0)
            yield dict(board=task,method=method,seed=seed,paid=len(order),ids=order,
                    proxy_unique=len(np.unique(proxy,axis=0)),raw_unique=int(len(pool)>0))

def main():
    test_theory()
    structs=[]
    runs=[]
    old=list(csv.DictReader((OLD/"results/factorial-stop.csv").open()))
    for task in tasks:
        for direction in ("fine-coarse","coarse-fine"):
            v=finite.prepare(task,10,direction,"joint")
            structs.append(relevance(task,direction,v))
            if direction=="fine-coarse":
                rows=list(trial(task,v))
                for r in rows:
                    if r["method"] in ("id_static","width"):
                        orig=next(x for x in old if x['board']==task and x['selector_evidence']=="joint" and
                            x["selection"]==("id" if r["method"]=="id_static" else "width"))
                        assert r["paid"]==int(orig['paid']),(task,r,orig)
                runs.extend(rows)
                print(task,[(x['method'],x['paid']) for x in rows if not x['seed']],flush=True)
            del v
    table("relevance.csv",structs)
    table("stops.csv",runs)

if __name__=="__main__":main()
