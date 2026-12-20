"""No trained selector required. Recompute paid-prefix times and positive witnesses from raw grades."""
from pathlib import Path
import csv,json,gzip
from collections import defaultdict
import numpy as np
R=Path(__file__).resolve().parent
D=R.parent/'revision-evidence-20261205'/'prepared'
hist=defaultdict(list)
for suffix in ('','_external'):
    for x in map(json.loads,gzip.open(R/('times'+suffix+'.jsonl.gz'),'rt')):hist[x['board']].append(x)
count=paid=0
by=defaultdict(int)
wit=defaultdict(list)
for r in csv.DictReader((R/'witness.csv').open()):wit[r['board'],r['A'],r['B']].append(r)
for b,traces in hist.items():
    external=b.startswith('wanli')
    d=np.load((R if external else D)/(b+'.npz'))
    old=d['old'].astype('i8');x=d['choices'];new=d['revised'].astype('i8');keep=d['repair_keep'].astype('i8')
    n,m=old.shape;tot=old.sum(0);k=int(d['k'])
    single=np.ones(n,bool) if k else d['single_old'].astype(bool)
    # Enumerate each unordered pair only once. Reorient from trailing to leading.
    ij=[(i,j) if tot[i]<tot[j] else (j,i) for i in range(m) for j in range(i+1,m) if 100*abs(tot[i]-tot[j])>n]
    assert len(traces)==45
    firsts=defaultdict(dict)
    for j,(a,c) in enumerate(ij):
        y=keep*(100*(new[:,a]-new[:,c])-1)
        equal=x[:,a]==x[:,c]
        common=old[:,a]==old[:,c]
        weak=common if k==2 else common&(old[:,a]==1)&single
        whole=common&np.all((old!=old[:,a,None])|(x==x[:,a,None]),axis=1)
        assert (whole<=equal).all() and (weak<=whole).all()
        if y.sum()>0:
            w=wit[b,str(a),str(c)];assert len(w)==3
            if int(w[0]['needed'])>int(w[0]['paid']) and int(w[-1]['yes']):by[w[-1]['source']]+=1
        for view,eq in zip(['bits','unanimous','full'],[weak,whole,equal]):
            if y.sum()>0:target=int(1+101*n-100*eq.sum());gain=y+101-100*eq
            else:
                upper=99-(99+int(external))*eq
                target=int(upper.sum());gain=upper-y
            assert np.min(gain)>=0
            for r in traces:
                if r['verifier']!=view:continue
                assert int(y.sum()>0)==r['truth'][j]
                first=int(np.searchsorted(np.r_[0,np.cumsum(gain[r['order']])],target,side='left'))
                assert first==r['first_paid'][j] and first<=n
                firsts[r['planner'],r['seed'],view][j]=first
                count+=1
    for r in traces:
        f=sorted(firsts[r['planner'],r['seed'],r['verifier']].values())
        assert len(f)==r['pairs']
        assert (f[(len(f)*9+9)//10-1] if f else 0)==r['to90'] and max(f,default=0)==r['to100']
        paid+=1
        if r['verifier']=='bits':
            rows=[s for s in traces if s['planner']==r['planner'] and s['seed']==r['seed']]
            assert all(s['order']==r['order'] for s in rows)
            u,v,w=[np.array(s['first_paid']) for s in rows]
            assert np.all(w<=v) and np.all(v<=u)
assert len(hist)==78 and paid==3510 and count==306225
assert by=={'platinum':15,'wanli-1':2}
report=dict(boards=len(hist),paths=paid,positions=count,extra=dict(by),violations=0)
print(report)
(R/'prefix_check.json').write_text(json.dumps(report,indent=2)+'\n')
