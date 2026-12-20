from pathlib import Path
import argparse,csv,gzip,hashlib,json,sys,tarfile
from collections import Counter
import numpy as np
from sample_plan import select,observed_rows
from common import PROJECT,Ledger,audit,oldrun,ordered,static_scores,make_fixed
from run_frontier import obtain
from build_external import qrel_from,tops,group_ids
BASE=Path(__file__).resolve().parent
PREV=PROJECT/'experiments/foldbench-20261206-frontier'
def old(name):
    with np.load(PREV/'data/trec19.npz') as f:v=dict(f)
    return make_fixed(v['old'],v[name],v['raw_group'],v['raw_group'],np.zeros_like(v['old']),np.ones_like(v['old']))
def loadyear(name):
    if name.startswith('dev'):return old(name.split('-')[-1])
    with np.load(BASE/'data'/(name+'.npz')) as f:v=dict(f)
    return make_fixed(v['old'],v['new'],v['groups'],v['groups'],np.zeros_like(v['old']),np.ones_like(v['old']))

def prepare(raw):
    spec=json.loads((BASE/'source-freeze.json').read_text());synthetic=None
    def verify(x):
        path=raw/x['path'];data=path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==x['sha'],path
        return path
    synthetic=qrel_from(verify(spec['new_grades'][0]))
    with tarfile.open(BASE/'sources/syndl-originals.tar.gz','w:gz',compresslevel=2) as archive:
        x=spec['new_grades'][0];archive.add(raw/x['path'],x['path'],recursive=False)
        for yy,files in spec['systems_and_topics'].items():
            original=qrel_from(raw/('nist-'+yy+'.txt'));archive.add(raw/('nist-'+yy+'.txt'),'nist-'+yy+'.txt',recursive=False)
            paths=[]
            for x in files:
                path=verify(x);archive.add(path,x['path'],recursive=False)
                if path.name=='test-queries.tsv':
                    tids={line.split()[0] for line in path.read_text().splitlines() if line.strip()}
                else:paths.append(path)
            qids=sorted(({q for q,d in original}&tids),key=int);assert qids
            docs={};missing={};nties={}
            for path in paths:
                top,num= tops(path);absent=set(qids)-top.keys()
                if absent:missing[path.name]=sorted(absent)
                else:docs[path.name]=top;nties[path.name]=num
            names=sorted(docs);assert len(names)>=2
            responses=[[docs[m][q] for m in names] for q in qids]
            groups=np.array([group_ids(r) for r in responses],'i2')
            old_scores=np.array([[original.get((q,d),0)>=2 for d in r] for q,r in zip(qids,responses)],'i1')
            new_scores=np.array([[synthetic.get((q,d),original.get((q,d),0))>=2 for d in r] for q,r in zip(qids,responses)],'i1')
            unique={(q,d) for q,r in zip(qids,responses) for d in r}
            label='syndl'+yy
            np.savez_compressed(BASE/'data'/(label+'.npz'),old=old_scores,new=new_scores,groups=groups,ids=qids,names=names)
            with gzip.open(BASE/'sources'/(label+'-used.jsonl.gz'),'wt') as f:
                for q,r in zip(qids,responses):f.write(json.dumps([q,r,{d:[original.get((q,d)),synthetic.get((q,d))] for d in set(r)}])+'\n')
            rec={'query_ids':qids,'names':names,'dropped_systems':missing,'distinct_query_doc':len(unique),'with_old_grade':sum(x in original for x in unique),'with_new_grade':sum(x in synthetic for x in unique),'both':sum(x in original and x in synthetic for x in unique),'changed_system_cells':int((old_scores!=new_scores).sum()),'nist_sha256':hashlib.sha256((raw/('nist-'+yy+'.txt')).read_bytes()).hexdigest(),'tie_top_queries_before_intersection':nties}
            (BASE/'sources'/(label+'-receipt.json')).write_text(json.dumps(rec,indent=2))
def run(name,seeds,budgets,variants):
    pub,y,grades,keep=loadyear(name);n=len(y);arc=pub.arc
    if name.startswith('dev'):
        # Transparent development smoke; conditional train includes the
        # already-explored human revision and cannot be called held out.
        prior=old('mean')
    else:prior=old('mean')
    history=observed_rows(prior[0],prior[2]);static=static_scores(arc,irt=True) if len(arc.left) else {}
    with gzip.open(BASE/'results'/(name+'.csv.gz'),'wt',newline='') as out:
        w=csv.writer(out);w.writerow('board budget seed method n m eligible flips confirmed decided order'.split())
        for budget in budgets:
            k=(n*budget+99)//100
            for s in range(seeds):
                tie=audit.priority(name,s,n)
                for method in variants:
                    if not len(arc.left):ids=ordered(np.zeros(n),tie)[:k]
                    elif method in ('trained_sample_plan','untrained_plan','trained_gain'):
                        ids=select(pub,Ledger(y,grades,keep),tie,k,method,history,name,s)
                    else:ids=obtain(pub,y,grades,keep,tie,k,method,5,static,name,s)
                    assert len(ids)==k==len(set(ids))
                    pos,dec=oldrun.evaluate_subset(arc,y,ids)
                    w.writerow([name,budget,s,method,n,grades.shape[1],y.shape[1],int((y.sum(0)>0).sum()),pos,dec,' '.join(map(str,ids))]);out.flush()
def oracle(name):
    from ceiling import ceiling
    pub,y,grades,keep=loadyear(name);k=(len(y)+1)//2
    with gzip.open(BASE/'results'/(name+'.csv.gz'),'rt') as f:
        row=max([r for r in csv.DictReader(f) if r['budget']=='50'],key=lambda x:int(x['confirmed']))
    ids=np.array(list(map(int,row['order'].split())),int)
    ind,lb,ub,witness,status=ceiling(pub.arc,y,ids,60)
    assert lb==oldrun.evaluate_subset(pub.arc,y,witness)[0] and len(set(witness))==len(witness)==k
    (BASE/'results'/(name+'-oracle.json')).write_text(json.dumps({'individual_upper':int(ind),'feasible':int(lb),'shared_upper':int(ub),'status':status,'witness':witness.tolist()},indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action');ap.add_argument('name');ap.add_argument('--seeds',type=int,default=3);ap.add_argument('--budgets',default='50,20,75,90');ap.add_argument('--methods',default='trained_sample_plan,trained_gain,untrained_plan,pack_width,pack,focus_forecast,candidate,no_direction,active_width,sawade_pps,irt_disc,uniform');a=ap.parse_args()
    if a.action=='prepare':prepare(Path(a.name))
    elif a.action=='oracle':oracle(a.name)
    else:run(a.name,a.seeds,[int(k) for k in a.budgets.split(',')],a.methods.split(','))
