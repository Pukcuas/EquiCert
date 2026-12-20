"""Paired resampling and independent integer replay of every new schedule."""
from extend import *
from pathlib import Path
import csv,collections,statistics
def newrows(s):
    with (HERE/(s+'.csv')).open() as fp:return list(csv.DictReader(fp))
def intervals():
    q=newrows('archive_size')
    prev=rows(BASE/'results/integer_proof.csv')
    upp=newrows('full_proof')
    lower={x['board']:int(x['upper']) for x in prev}
    full={x['board']:int(x['certified']) for x in upp}
    fields=['bits','unanimous','first','largest','full']
    out=[]
    for source in ('mmlu','platinum'):
        names=sorted(x['board'] for x in prev if x['source']==source)
        val={}
        for mode in fields:
            val[mode]=np.array([statistics.mean(int(x['yes']) for x in q if x['board']==name and x['mode']==mode) for name in names])
        val['bitcap']=np.array([lower[n] for n in names])
        val['fullcap']=np.array([full[n] for n in names])
        den=np.array([int(next(r['flips'] for r in prev if r['board']==n)) for n in names])
        idx=np.random.default_rng(20261212).integers(len(names),size=(5000,len(names)))
        denominator=den[idx].sum(1)
        ok=denominator>0
        for test,base in [('full','bits'),('full','bitcap'),('fullcap','bitcap'),('unanimous','bits'),('unanimous','bitcap'),('unanimous','full'),('first','bitcap'),('largest','bitcap')]:
            delta=val[test]-val[base]
            samples=100*delta[idx].sum(1)[ok]/denominator[ok]
            low,high=np.percentile(samples,[2.5,97.5])
            loo=100*(delta.sum()-delta)/(den.sum()-den)
            keep=den>0
            out.append(dict(source=source,test=test,base=base,difference=delta.sum(),pp=100*delta.sum()/den.sum(),
                low=low,high=high,valid=int(ok.sum()),macro=100*np.mean(delta[keep]/den[keep]),
                w=int((delta[keep]>0).sum()),t=int((delta[keep]==0).sum()),l=int((delta[keep]<0).sum()),
                omit_lo=loo.min(),omit_hi=loo.max()))
    save('paired.csv',out)
    for d in out:
        if d['test'] in ('unanimous','full'):print(*(d[f] for f in ('source','test','base','pp','low','high','macro')),flush=True)
def recheck():
    groups=collections.defaultdict(list)
    for f in ('permutations','one_sided','archive_size','mask_orders'):
        for r in newrows(f):groups[r['board']].append((f,r))
    total=[];stored=np.load(HERE/'encoded.npz')
    for b in BOARDS:
        pub,truth,new,keep=load(b)
        old=pub.arc.bits.astype('i4')
        new=new.astype('i4')
        answers=pub.arc.groups
        n,m=old.shape
        prev=old.sum(0)
        i,j=np.where(100*(prev[None,:]-prev[:,None])>n)
        actual=(100*(new[:,i]-new[:,j])-1)*keep[:,None]
        target=actual.sum(0)>0
        if b in QA_BOARDS:
            with np.load(QA/(b+'.npz')) as f:
                k=int(f['k']);single=f['single_old'].astype(bool) if k==0 else np.ones(n,bool)
            payloads={}; pieces=list(layout(old,k,single,'first'))
            for mode in ('bits','first','unanimous','largest','full'):
                width=sum(x[-1] for x in layout(old,k,single,mode))
                payload=''.join(str(z) for z in np.unpackbits(stored[b+'__'+mode])[:width])
                assert payload==pack_archive(old,k,single,answers,mode)
                payloads[mode]=unpack(old,k,single,payload,mode)
        trueeq=answers[:,i]==answers[:,j]
        for f,r in groups[b]:
            ids=json.loads(r['ids'])
            rate=int(r.get('budget',50))
            assert len(set(ids))==len(ids)==(n*rate+99)//100 and min(ids)>=0 and max(ids)<n
            eq=trueeq
            if f=='archive_size':
                lab=payloads[r['mode']]
                eq=(lab[:,i]==lab[:,j])
            if f=='mask_orders':
                order=np.random.default_rng(2026121300+int(r['order'])).permutation(m)
                lab=payloads['first'].copy()
                for a,block,_,md,_ in pieces:
                    if md!='first':continue
                    opts=[x for x in order if x in block]
                    if r['mode']=='first':pick=opts[0]
                    elif r['mode']=='best_old':pick=max(opts,key=lambda x:prev[x])
                    elif r['mode']=='worst_old':pick=min(opts,key=lambda x:prev[x])
                    else:pick=max(opts,key=lambda x:sum(answers[a,k]==answers[a,x] for k in opts))
                    for x in opts:lab[a,x]=(-1 if answers[a,x]==answers[a,pick] else -x-2)-int(old[a,x])*(m+1)
                eq=lab[:,i]==lab[:,j]
            assert not (eq&~trueeq).any()
            lo=np.where(eq,-1,100*(pub.lower[:,i].astype(int)-pub.upper[:,j])-1)
            hi=np.where(eq,0 if pub.has_withdrawals else -1,100*(pub.upper[:,i].astype(int)-pub.lower[:,j])-1)
            lo[ids]=actual[ids];hi[ids]=actual[ids]
            yes=lo.sum(0)>0;no=hi.sum(0)<=0
            assert not np.any((yes&~target)|(no&target))
            assert (int(yes.sum()),int((yes|no).sum()))==(int(r['yes']),int(r['decided'])),(b,f,r['mode'])
        total.append(dict(board=b,schedules=len(groups[b]),verdict_positions=len(groups[b])*len(target),errors=0))
    save('schedule_check.csv',total)
    print('verified',sum(t['schedules'] for t in total),sum(t['verdict_positions'] for t in total))
if __name__=='__main__':intervals();recheck()
