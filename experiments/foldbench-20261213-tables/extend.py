"""Post-hoc tests of archive size, one-sided grading and roster permutations."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"foldbench-20261212-comparison"
sys.path.insert(0,str(BASE))
from archive_factorial import *
from common import Public, Review
from policies import Archive
from selection import select as forecast
from functools import cache
def save(file,data):
    with (HERE/file).open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
@cache
def number(n,used,k):
    if n==0:return 1
    return used*number(n-1,used,k)+(number(n-1,used+1,k) if used<k else 0)
def code(seq,limit):
    seen={};x=0
    for i,v in enumerate(seq):
        t=len(seen)
        x+=seen.setdefault(v,t)*number(len(seq)-1-i,t,limit)
    assert len(seen)<=limit
    return x
def decode(x,n,limit):
    seen=0;out=[]
    for i in range(n):
        block=number(n-i-1,seen,limit)
        if x<block*seen:
            z,x=divmod(x,block)
        else:
            z=seen;x-=block*seen;seen+=1
        out.append(z)
    assert x==0 and seen<=limit
    return out

def layout(bits,k,single,kind):
    for i,old in enumerate(bits):
        for flag in (0,1):
            ids=np.flatnonzero(old==flag)
            n=len(ids)
            if n==0:continue
            limit=(1 if single[i] else n) if flag else (k-1 if k else n)
            full=(number(n,0,limit)-1).bit_length()
            if not full:
                yield i,ids,limit,'full',0
            elif kind=='bits':
                yield i,ids,limit,'none',0
            elif kind=='unanimous' and full>1:
                yield i,ids,limit,kind,1
            elif kind in ('first','largest') and full>n:
                yield i,ids,limit,kind,n
            else:
                yield i,ids,limit,'full',full

def pack_archive(bits,k,single,answers,kind):
    payload=[]
    for i,ids,limit,mode,w in layout(bits,k,single,kind):
        if not w:continue
        seq=answers[i,ids].tolist()
        if mode=='full':
            s=code(seq,limit)
        elif mode=='unanimous':
            s=int(len(set(seq))==1)
        else:
            anchor=seq[0] if mode=='first' else max(seq,key=seq.count)
            s=sum(int(a==anchor)<<j for j,a in enumerate(seq))
        assert 0<=s<2**w
        payload.append(format(s,'0%db'%w))
    return ''.join(payload)
def unpack(bits,k,single,payload,kind):
    # The decoder has no access to the submitted answers.
    groups=np.full_like(bits,-1,dtype='i4')
    pos=0
    for i,ids,limit,mode,w in layout(bits,k,single,kind):
        u=int(payload[pos:pos+w],2) if w else 0
        pos+=w
        if mode=='full':lab=decode(u,len(ids),limit)
        elif mode=='unanimous' and u:lab=[0]*len(ids)
        elif mode in ('first','largest'):lab=[0 if (u>>j)&1 else j+1 for j in range(len(ids))]
        else:lab=list(range(len(ids)))
        groups[i,ids]=np.asarray(lab)+int(bits[i,ids[0]])*(bits.shape[1]+1)
    assert pos==len(payload) and (groups>=0).all()
    return groups
def from_groups(v,groups,perm=None):
    pub,y,new,keep=v
    a=pub.arc
    if perm is None:perm=np.arange(new.shape[1])
    old=a.bits[:,perm].astype('i4')
    lo=pub.lower[:,perm].astype('i4');hi=pub.upper[:,perm].astype('i4')
    x=groups[:,perm]
    new=new[:,perm].astype('i4')
    left,right=audit.pairs(old,10)
    diff=old[:,left]-old[:,right]
    eq=x[:,left]==x[:,right]
    l=np.where(eq,-10,1000*(lo[:,left]-hi[:,right])-10)
    u=np.where(eq,0 if pub.has_withdrawals else -10,1000*(hi[:,left]-lo[:,right])-10)
    arc=Archive(old,~eq,diff,1000*diff-10,l,u,x,left,right)
    val=(1000*(new[:,left]-new[:,right])-10)*keep[:,None]
    assert np.all(l<=val) and np.all(val<=u)
    return Public(arc,lo,hi,pub.has_withdrawals,10),val,new,keep
def summary(v,ids):
    a=v[0].arc
    assert len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<len(v[1])
    low,high=a.lo.copy(),a.hi.copy()
    low[ids]=high[ids]=v[1][ids]
    pos=low.sum(0)>0;neg=high.sum(0)<=0
    truth=v[1].sum(0)>0
    assert not (pos&~truth).any() and not (neg&truth).any()
    return dict(yes=int(pos.sum()),decided=int((pos|neg).sum()),flips=int(truth.sum()),eligible=len(truth))
def planned(b,v,seed):
    n=len(v[1]);k=(n+1)//2;tie=audit.priority(b,seed,n)
    return obtain(*v,tie,k,'pack_width',5,board=b,seed=seed) if len(v[0].arc.left) else np.argsort(tie)[:k]
def main():
    new=[];relax=[];perturb=[];archives={}
    for b in BOARDS:
        v=load(b)
        tag=source_tag(b)
        pub,y,grades,keep=v
        a=pub.arc;n,m=grades.shape
        allruns=results(b)
        oldruns={(r['method'],r['seed'],r['budget']):r for r in allruns}
        if b in QA_BOARDS:
            z=np.load(QA/(b+'.npz'));k=int(z['k'])
            single=z['single_old'].astype(bool) if k==0 else np.ones(n,bool)
            weak=bits_view(b,v)
            for kind in ('bits','unanimous','first','largest','full'):
                data=pack_archive(a.bits,k,single,a.groups,kind)
                archives[b,kind]=np.packbits(np.frombuffer(data.encode('ascii'),dtype='u1')-48)
                restored=''.join(map(str,np.unpackbits(archives[b,kind])[:len(data)]))
                groups=unpack(a.bits,k,single,restored,kind)
                mat=(groups[:,:,None]==groups[:,None,:])
                truth=(a.groups[:,:,None]==a.groups[:,None,:])
                assert not (mat&~truth).any()
                if kind=='full':assert np.array_equal(mat,truth)
                trial=from_groups(v,groups)
                if kind=='bits':assert np.array_equal(trial[0].arc.different,weak[0].arc.different)
                for seed in SEEDS:
                    ids=planned(b,trial,seed)
                    frozen=oldruns['pack_width',seed,50]
                    if kind=='full':assert ids.tolist()==frozen['ids']
                    new.append(dict(board=b,source=tag,mode=kind,seed=seed,n=n,paid=len(ids),bits=len(data),
                          bytes=len(archives[b,kind]),**summary(trial,ids),
                          full_after=summary(v,ids)['yes'],same_schedule=summary(trial,frozen['ids'])['yes'],
                          ids=ids.tolist()))
        if not pub.has_withdrawals and np.array_equal(pub.lower,a.bits) and np.all(pub.upper==1):
            assert b in ('trec20-loosen','trec22-loosen','trec23-loosen',*FRESH)
            live=a.hi>a.lo
            assert not (live&~a.different).any()
            changed=replace(a,different=live)
            for pct in BUDGETS:
                for seed in SEEDS:
                    tie=audit.priority(b,seed,n)
                    k=(n*pct+99)//100
                    for method,mask in [('focus_forecast',a),('live_only',changed)]:
                        ids=forecast(mask,Review(y),tie,k,'focus_forecast',5)
                        assert len(ids)==k
                        if method=='focus_forecast':assert ids.tolist()==oldruns[method,seed,pct]['ids']
                        relax.append(dict(board=b,budget=pct,seed=seed,method=method,paid=k,
                                previously_counted=int(a.different.sum()),variable=int(live.sum()),**summary(v,ids),
                                ids=ids.tolist()))
        # Only the public order of the model columns changes. Item priorities stay at seed 0.
        for seed in range(20):
            perm=np.random.default_rng(2026121300+seed).permutation(m)
            t=from_groups(v,a.groups,perm)
            ids=planned(b,t,0)
            assert len(ids)==(n+1)//2
            r=summary(v,ids)
            assert r==summary(t,ids)
            perturb.append(dict(board=b,source=tag,seed=seed,**r,paid=len(ids),perm=perm.tolist(),ids=ids.tolist()))
        if b in SPECIAL+FRESH:print(b,len(new),len(relax),len(perturb),flush=True)
    assert (len(new),len(relax),len(perturb))==(1110,120,1660)
    save('archive_size.csv',new);save('one_sided.csv',relax);save('permutations.csv',perturb)
    np.savez_compressed(HERE/'encoded.npz',**{a+'__'+b:v for (a,b),v in archives.items()})
if __name__=='__main__':
    with threadpool_limits(1):main()
