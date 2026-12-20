"""All partial decoders depend only on old metadata and the transmitted payload."""
from study import *
import zlib, itertools
def binary(x,w):
    assert 0<=x<(1<<w)
    return format(x,'0%db'%w) if w else ''
def raw(s):
    return np.packbits(np.frombuffer(s.encode(),dtype='u1')-48).tobytes()
def read_bits(data):
    return ''.join(str(int(x)) for x in np.unpackbits(np.frombuffer(data,dtype='u1')))
@cache
def count(n,u,h):
    if u>h or u+n<h:return 0
    if n==0:return int(u==h)
    return u*count(n-1,u,h)+count(n-1,u+1,h)
def rank(seq,h):
    seen={};x=0
    for j,v in enumerate(seq):
        u=len(seen)
        x+=seen.setdefault(v,u)*count(len(seq)-1-j,u,h)
    assert len(seen)==h
    return x
def unrank(n,h,x):
    u=0;out=[]
    for i in range(n):
        d=count(n-i-1,u,h)
        if x<u*d:
            z,x=divmod(x,d)
        else:
            z=u;x-=u*d;u+=1
        out.append(z)
    assert u==h and x==0
    return out
def exhaustive():
    cnt=0
    for n in range(1,9):
        for q in range(1,n+1):
            assert sum(count(n,0,h) for h in range(1,q+1))==number(n,0,q)
            for x in range(number(n,0,q)):
                y=decode(x,n,q);h=len(set(y))
                assert unrank(n,h,rank(y,h))==y;cnt+=1
    print('rank tests',cnt,flush=True)

def lossless(blocks,g):
    flat=[];card=[];mixed=[];canonical=bytearray();radix=1;val=0
    for i,ids,q,_,w in blocks:
        if not w:continue
        n=len(ids);seq=g[i,ids].tolist()
        x=code(seq,q); c=number(n,0,q)
        flat.append(binary(x,w))
        h=len(set(seq));m=min(q,n)
        card.append('1'*(h-1)+('0' if h<m else '')+binary(rank(seq,h),(count(n,0,h)-1).bit_length()))
        mixed.append('0' if not x else '1'+binary(x-1,(c-2).bit_length()))
        canonical.extend(decode(x,n,q))
        radix*=c;val=val*c+x
    z9=zlib.compress(bytes(canonical),9)
    assert zlib.decompress(z9)==canonical
    codes=[''.join(flat),''.join(card),''.join(mixed),binary(val,(radix-1).bit_length())]
    f=min(range(4),key=lambda j:len(codes[j]))
    packet=binary(f,2)+codes[f] if codes[0] else ''
    assert len(packet)<=len(codes[0])+2
    return codes,f,raw(packet),len(z9) if canonical else 0
def restore(blocks,bits,packet):
    z=read_bits(packet);mode=int(z[:2] or '0',2);ptr=2 if z else 0
    def take(w):
        nonlocal ptr
        assert ptr+w<=len(z)
        u=int(z[ptr:ptr+w] or '0',2);ptr+=w;return u
    g=np.full_like(bits,-1,dtype='i4')
    if mode==3:
        prod=1
        for _,idx,q,_,w in blocks:prod*=number(len(idx),0,q)
        val=take((prod-1).bit_length())
    for i,idx,q,_,w in (reversed(blocks) if mode==3 else blocks):
        n=len(idx);c=number(n,0,q)
        if not w:y=[0]*n
        elif mode==0:y=decode(take(w),n,q)
        elif mode==1:
            h=1
            while h<min(n,q) and take(1):h+=1
            y=unrank(n,h,take((count(n,0,h)-1).bit_length()))
        elif mode==2:y=decode(1+take((c-2).bit_length()),n,q) if take(1) else [0]*n
        else:val,x=divmod(val,c);y=decode(x,n,q)
        g[i,idx]=np.array(y)+int(bits[i,idx[0]])*(bits.shape[1]+1)
    if mode==3:assert val==0
    assert not any(int(x) for x in z[ptr:]) and len(z)-ptr<8
    return g

def meta(a,blocks,method):
    n,m=a.bits.shape
    # Only the old score matrix and the eligible pair list are used to choose subgroups.
    delta=a.bits.sum(0).astype(float);delta=np.abs(delta[:,None]-delta[None,:])
    ok=np.zeros((m,m),bool);ok[a.left,a.right]=ok[a.right,a.left]=True
    weights=ok/(1+delta)
    agreeing=a.bits.astype(float).T@a.bits.astype(float)
    np.fill_diagonal(agreeing,0)
    for i,ids,q,_,w in blocks:
        if not w:continue
        t=len(ids);wt=weights[np.ix_(ids,ids)]
        if method=='pair':
            ii,jj=np.triu_indices(t,1);u=np.argmax(wt[ii,jj]);idx=ids[[ii[u],jj[u]]]
        elif method=='triple':
            idx=ids[np.argsort(-wt.sum(0),kind='stable')[:3]]
        elif method=='eligible':
            idx=ids[wt.sum(0)>0]
            if len(idx)<2:idx=ids
        else:idx=ids
        yield i,idx,float(wt.sum()/2),int(ok[np.ix_(ids,ids)].sum()/2)
def codec(a,blocks,method,budget,payload=None):
    # decoder branch needs only bits, left and right. A supplied stream never reads groups.
    enc=payload is None
    public=list(meta(a,blocks,method)); out=[];ptr=0
    def transfer(value,w):
        nonlocal ptr
        if enc:out.append(binary(value,w))
        else:value=int(payload[ptr:ptr+w] or '0',2)
        ptr+=w;return value
    g=np.empty_like(a.bits,dtype='i4');opts=[];j=0
    for i,ids,q,_,w in blocks:
        g[i,ids]=ids
        if not w:g[i,ids]=ids[0];continue
        row,idx,weight,edges=public[j];j+=1
        same=transfer(int(len(set(a.groups[i,idx]))==1) if enc else 0,1)
        if same:g[i,idx]=idx[0];continue
        if method in ('index','weighted','edges','shuffle'):
            wid=(number(len(ids),0,q)-2).bit_length()
            val={'index':0,'weighted':weight,'edges':edges,'shuffle':0}[method]
            opts.append((-val/max(1,wid),j,i,ids,q,wid))
    if method=='shuffle':np.random.default_rng(20261213).shuffle(opts)
    else:opts.sort()
    for _,j,i,ids,q,w in opts:
        if ptr+w>budget:continue
        x=transfer(code(a.groups[i,ids].tolist(),q)-1 if enc else 0,w)
        g[i,ids]=ids[decode(x+1,len(ids),q)]
    assert ptr<=budget
    if enc:return ''.join(out)
    assert ptr==len(payload)
    return g
def main():
    exhaustive();sizes=[];stats=[];rows=[];packets={}
    for b in boards():
        v,k,s=data(b);a=v[0].arc;bits=a.bits;n,m=bits.shape
        blocks=list(layout(bits,k,s,'full'));nflag=sum(int(w>0) for *_,w in blocks)
        codes,mode,packet,z9=lossless(blocks,a.groups)
        baseline=len(codes[0])
        assert codes[0]==pack_archive(bits,k,s,a.groups,'full')
        restored=restore(blocks,bits,packet)
        truth=a.groups[:,:,None]==a.groups[:,None,:]
        assert np.array_equal(restored[:,:,None]==restored[:,None,:],truth)
        packets[b+'@exact']=np.frombuffer(packet,dtype='u1')
        sizes.append(dict(board=b,source=src(b),rows=n,systems=m,flags=nflag,flat=baseline,card=len(codes[1]),
                   mixed=len(codes[2]),radix=len(codes[3]),mode=mode,bytes_flat=(baseline+7)//8,
                   bytes_card=(len(codes[1])+7)//8,bytes_packet=len(packet),bytes_zlib=z9))
        weak=panel(b,v,k,s)['bits'][0].arc.different
        extra=int((weak&~a.different).sum())
        jobs=[('bits',0),('pair',nflag),('triple',nflag),('eligible',nflag),('unanimous',nflag),('full',baseline)]
        for pct in (25,50,75):
            for name in ('index','shuffle','edges','weighted'):jobs.append((name+str(pct),max(nflag,(baseline*pct)//100)))
        for name,budget in jobs:
            how=name.rstrip('0123456789')
            if name=='bits':g=unpack(bits,k,s,'','bits');payload=''
            elif name=='full':g=restored;payload=codes[0]
            else:
                payload=codec(a,blocks,how,budget)
                pkt=raw(payload)
                packets[b+'@'+name]=np.frombuffer(pkt,dtype='u1')
                # Erase all answers for this reconstruction.
                public=replace(a,groups=None)
                g=codec(public,blocks,how,budget,read_bits(pkt)[:len(payload)])
                if name=='unanimous':
                    u=unpack(bits,k,s,pack_archive(bits,k,s,a.groups,name),name)
                    assert np.array_equal(g[:,:,None]==g[:,None,:],u[:,:,None]==u[:,None,:])
            assert not ((g[:,:,None]==g[:,None,:])&~truth).any()
            vv=from_groups(v,g)
            eq=int((weak&~vv[0].arc.different).sum())
            stats.append(dict(board=b,source=src(b),method=name,budget=budget,used=len(payload),cap_bytes=(budget+7)//8,
                         possible=extra,recovered=eq,n=n))
            for seed in SEEDS:
                idx=planned(b,vv,seed)
                rows.append(dict(board=b,source=src(b),method=name,seed=seed,paid=len(idx),**summary(vv,idx),ids=idx.tolist()))
        if len(sizes)%10==1:print('boards',len(sizes),b,flush=True)
    store_csv('size'+label()+'.csv',sizes);store_csv('coverage'+label()+'.csv',stats)
    store_csv('caps'+label()+'.csv',rows)
    np.savez_compressed(R/('packets'+label()+'.npz'),**packets)
if __name__=='__main__':main()
