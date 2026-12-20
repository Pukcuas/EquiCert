"""Offline replay of published P1 outputs against the old and revised FOL references."""
from pathlib import Path
import sys,json,hashlib,csv
from collections import Counter,defaultdict
BASE=Path(__file__).resolve().parent
SRC=BASE/'source'
sys.path[:0]=[str(BASE/'deps'),str(SRC),str(BASE.parent)]
import z3
import numpy as np
from evaluation_results.pipeline2.automatic_regime import compute_accuracy as grader
from core.formalism.fol import FOL,FOLSolver
from study import panel,order,summary,pack_archive,from_groups
from common import make_fixed
from dataclasses import replace
MODELS=('Qwen3-30B-A3B','gemma-4-31B-it','gpt-4o-mini')
def read(p): return [json.loads(row) for row in p.open() if row.strip()]
def predictions(b,m): return read(SRC/'pipeline2/phi_hat_generation/results'/f'{b}__{m}__P1.jsonl')
def refs(b):return read(SRC/'core/dataset/datasets'/b/'dataset_rawpairs.jsonl')

COMMIT='bac88aa1ca01c4b2fcf7ca05dad0a2c5623b2588'
ARCHIVES=('bits','unanimous','full')
BUDGETS=(20,50,75,90)
SEEDS=(0,1,2)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def write_csv(path,items):
    with (BASE/path).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(items)
def compact(o):
    return json.dumps(o,ensure_ascii=False,separators=(',',':'))
def mark(output,gold):
    if not output or not gold:
        return 0,False
    label=grader._phi_hat_gt_label(output,gold,False)
    equality=grader._are_equivalent(output,gold)
    assert (equality is True)==(label=='yes')
    return int(label=='yes'),equality is None
def parseable(formula):
    if not formula:
        return False
    try:
        _=FOL(formula).signature
        return True
    except Exception:
        return False

def collect(b):
    records=refs(b)
    assert len(set(str(r['id']) for r in records))==len(records)
    pred={}
    for m in MODELS:
        pred[m]={}
        for r in predictions(b,m):
            sid=str(r['id_source_dataset'])
            assert r['id']==f'{b}__{sid}__{m}__P1' and r['source_dataset']==b
            assert r['generator_model']==m and r['generator_prompt_id']=='P1'
            assert sid not in pred[m]
            pred[m][sid]=r
        assert set(pred[m])=={str(r['id']) for r in records}
    # Recompute using the original fixed-commit loader as an additional alignment check.
    native=[grader.load_phi_hat_gt(b,s,'P1') for s in ('qwen3','gemma','gpt4omini')]
    data=[];cells=[];unknown_rows=set()
    for item in records:
        sid=str(item['id'])
        rr=[pred[m][sid] for m in MODELS]
        assert all(t['p']==item['NL_sentence'] for t in rr)
        # No grouping decision may read a reference or a score.
        outputs=[t['phi_hat'] for t in rr]
        assert all(isinstance(x,str) for x in outputs)
        labels={};groups=[]
        valid=[parseable(x) for x in outputs]
        for j,x in enumerate(outputs):
            name=('literal',x) if valid[j] else ('unparsed',j)
            groups.append(labels.setdefault(name,len(labels)))
        old_ref=item['FOL_sentence_old'];new_ref=item['FOL_sentence_new']
        assert old_ref, (b,sid,'old reference missing')
        keep=bool(new_ref) and not bool(item.get('ambiguity'))
        old=[];new=[]
        for j,x in enumerate(outputs):
            y0,u0=mark(x,old_ref)
            y1,u1=mark(x,new_ref) if keep else (0,False)
            if u0 or u1:unknown_rows.add(sid)
            old.append(y0);new.append(y1)
            given=rr[j].get('label')
            current=grader._phi_hat_gt_label(x,new_ref,not keep)
            assert int(current=='yes')==y1 and native[j][sid]==current
            cells.append(dict(task=b,id=sid,model=MODELS[j],group=groups[j],
                output_sha256=hashlib.sha256(x.encode('utf8')).hexdigest(),
                parseable=int(valid[j]),empty=int(not x),old=y0,retained=int(keep),
                revised=y1 if keep else '',old_unknown=int(u0),new_unknown=int(u1),
                stale_reference=int(rr[j]['phi_gold']!=new_ref),
                cached_label=given,live_label=current,
                cached_changed=int(given!=current) if given is not None else ''))
        for j in range(len(outputs)):
            for k in range(j):
                if groups[j]==groups[k]:
                    assert outputs[j]==outputs[k] and old[j]==old[k] and new[j]==new[k]
        data.append((sid,groups,old,new,int(keep)))
    return data,cells,unknown_rows
def view(data,fixed):
    ids,group,old,new,keep=zip(*data)
    g=np.asarray(group,int)
    old=np.asarray(old,'i4');new=np.asarray(new,'i4');keep=np.asarray(keep,bool)
    n=len(ids)
    assert keep.any() and (not fixed or keep.all())
    zeros=np.zeros_like(old);ones=np.ones_like(old)
    pub,actual,_,_=make_fixed(old,new,g,g,zeros,ones,10)
    v=from_groups((replace(pub,has_withdrawals=not fixed),actual,new,keep),g)
    single=np.zeros(n,bool)
    vv=panel('logic',v,0,single)
    widths={z:len(pack_archive(old,0,single,g,z)) for z in ARCHIVES}
    assert np.array_equal(v[1],vv['full'][1])
    return ids,old,new,keep,vv,widths

def detail(v):
    pub,_,new,keep=v
    a=pub.arc
    left,right=a.left,a.right
    old=np.asarray(a.bits,int)
    n=len(keep)
    assert ((old.sum(0)[right]-old.sum(0)[left])*100>n).all()
    eq=a.groups[:,left]==a.groups[:,right]
    low=np.where(eq,-1,-101)
    high=np.where(eq,0 if pub.has_withdrawals else -1,99)
    actual=(100*(new[:,left].astype(int)-new[:,right])-1)*keep[:,None]
    assert np.array_equal(v[1],actual*10)
    assert np.array_equal(a.lo,low*10) and np.array_equal(a.hi,high*10)
    truth=actual.sum(0)>0
    minimum=[]
    for j,pos in enumerate(truth):
        gain,demand=(actual[:,j]-low[:,j],1-low[:,j].sum()) if pos else (high[:,j]-actual[:,j],high[:,j].sum())
        top=np.r_[0,np.cumsum(np.sort(gain)[::-1])]
        z=int(np.searchsorted(top,demand))
        assert z<=n
        minimum.append(z)
    def audit(ids):
        bought=np.zeros(n,bool)
        bought[ids]=True
        assert int(bought.sum())==len(ids)
        lo=low[~bought].sum(0)+actual[bought].sum(0)
        hi=high[~bought].sum(0)+actual[bought].sum(0)
        assert not ((lo>0)&~truth).any() and not ((hi<=0)&truth).any()
        yes=int((lo>0).sum());no=int((hi<=0).sum())
        check=summary(v,ids)
        assert (yes,yes+no,len(truth),int(truth.sum()))==tuple(check[a] for a in ('yes','decided','eligible','flips'))
        return dict(yes=yes,no=no,decided=yes+no,undecided=len(truth)-yes-no,
                    eligible=len(truth),flips=int(truth.sum()),
                    reachable_yes=sum(int(pos and k<=len(ids)) for pos,k in zip(truth,minimum)),
                    reachable_decided=sum(int(k<=len(ids)) for k in minimum),
                    pair_state=''.join('+' if x>0 else '-' if y<=0 else '?' for x,y in zip(lo,hi)))
    return audit,minimum,truth

def audit_panel(board,data,fixed,scores,pairs,trials):
    ids,old,new,keep,vv,widths=view(data,fixed)
    n=len(ids)
    for j,m in enumerate(MODELS):
        scores.append(dict(board=board,model=m,n=n,retained=int(keep.sum()),
            old=int(old[:,j].sum()),revised=int((keep@new)[j]),
            eq_rows=int(sum(len(set(row[1]))<len(MODELS) for row in data))))
    checks={}
    for z,v in vv.items():
        checks[z],minimum,truth=detail(v)
        a=v[0].arc
        for p,(i,j) in enumerate(zip(a.left,a.right)):
            pairs.append(dict(board=board,archive=z,index=p,former_loser=MODELS[i],former_leader=MODELS[j],
                old_gap=int(old[:,j].sum()-old[:,i].sum()),new_gap=int(keep@(new[:,i]-new[:,j])),
                n=n,retained=int(keep.sum()),flip=int(truth[p]),minimum=minimum[p],
                guaranteed_equal=int((a.groups[:,i]==a.groups[:,j]).sum())))
    for pct in BUDGETS:
        budget=(pct*n+99)//100
        for seed in SEEDS:
            for plan,v in vv.items():
                bought=order(board,v,seed,budget)
                assert len(set(bought))==len(bought)==budget
                previous=(0,0)
                for z in ARCHIVES:
                    res=checks[z](bought)
                    assert previous[0]<=res['yes'] and previous[1]<=res['decided']
                    previous=res['yes'],res['decided']
                    trials.append(dict(board=board,budget=pct,seed=seed,planner=plan,
                        verifier=z,n=n,paid=budget,plan_bits=widths[plan],verify_bits=widths[z],
                        **res,ids=[ids[k] for k in bought]))

def main():
    assert z3.get_version_string()=='4.16.0' and grader._Z3_TIMEOUT==5000
    assert FOLSolver().are_equivalent(FOL('P(a)'),FOL('(P(a) ∧ P(a))'))
    assert not FOLSolver().are_equivalent(FOL('P(a)'),FOL('Q(a)'))
    sig={str(f.relative_to(BASE)):sha(f) for f in sorted(SRC.rglob('*'))
         if f.is_file() and f.suffix in ('.py','.jsonl','.txt')}
    manifest=BASE/'metadata.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())['inputs']==sig
    scores=[];pairs=[];trials=[];marks=[];stats={}
    for b in ('folio','malls'):
        data,cells,unknown=collect(b)
        marks.extend(cells)
        subset=[row for row in data if row[4]]
        stats[b]=dict(n=len(data),retained=len(subset),unresolved_rows=sorted(unknown),
                stale_reference=sum(x['stale_reference'] for x in cells),
                stale_label=sum(int(x['cached_changed'] or 0) for x in cells),
                empty=sum(x['empty'] for x in cells),
                unparsed=sum(1-x['parseable'] for x in cells))
        print(b,stats[b],flush=True)
        audit_panel(b,data,False,scores,pairs,trials)
        audit_panel(b+'-fixed',subset,True,scores,pairs,trials)
        if unknown:
            clean=[row for row in data if row[0] not in unknown]
            audit_panel(b+'-resolved',clean,False,scores,pairs,trials)
    write_csv('items.csv',marks)
    write_csv('scores.csv',scores)
    write_csv('pairs.csv',pairs)
    with (BASE/'traces.jsonl').open('w') as stream:
        for r in trials:
            stream.write(compact(r)+'\n')
    write_csv('cross.csv',[{k:v for k,v in row.items() if k!='ids'} for row in trials])
    summary_rows=[]
    grouper=defaultdict(list)
    for row in trials:
        if row['planner']==row['verifier']:
            grouper[(row['board'],row['budget'],row['planner'])].append(row)
    for (b,p,z),group in grouper.items():
        assert [r['seed'] for r in group]==list(SEEDS)
        common={k:group[0][k] for k in ('n','paid','plan_bits','eligible','flips','reachable_yes','reachable_decided')}
        means={k+'_mean':sum(r[k] for r in group)/len(group) for k in ('yes','no','decided','undecided')}
        per_seed={k+'_seeds':'|'.join(str(r[k]) for r in group) for k in ('yes','decided')}
        summary_rows.append(dict(board=b,budget=p,archive=z,**common,**means,**per_seed))
    write_csv('summary.csv',summary_rows)
    manifest.write_text(json.dumps(dict(commit=COMMIT,z3=z3.get_version_string(),
        timeout_ms=grader._Z3_TIMEOUT,models=MODELS,inputs=sig,plan_sha256=sha(BASE/'plan.md'),
        stats=stats,traces=len(trials)),indent=2)+'\n')
    print(f'validated {len(marks)} model outputs, {len(trials)//3} schedules, {len(trials)} verifier replays')
if __name__=='__main__':
    main()
