"""Public WANLI test join by immutable ID. No feedback, training, or tuning."""
from pathlib import Path
import sys, hashlib, json, collections, unicodedata, os
R=Path(__file__).resolve().parent
Q=R.parent/'revision-evidence-20261205'
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,str(Q))
import predict
import numpy as np
class Paths:
    def __truediv__(self,key):
        return (Q if key=='sources/models' else R)/key

def normalize(r):
    return tuple(' '.join(unicodedata.normalize("NFKC",r[k]).lower().split()) for k in ('premise','hypothesis'))
def dataset():
    assert hashlib.sha256((R/'plan.md').read_bytes()).hexdigest()=='670e319ecb37fec06c90bb823a793481a36e54b1eac0bd51bc29465f4e1dadea'
    ver={e['path']:e for e in json.loads((R/'tree.json').read_text())}
    test=(R/'test_mirror.jsonl').read_bytes()
    assert hashlib.sha1(b'blob '+str(len(test)).encode()+b'\x00'+test).hexdigest()==ver['test.jsonl']['oid']
    path=R/'annotations.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ver['anonymized_annotations.jsonl']['lfs']['oid']
    t={r['id']:r for r in map(json.loads,test.splitlines())}
    assert len(t)==5000
    a=collections.defaultdict(list)
    for r in map(json.loads,path.open()):
        if r['id'] in t:a[r['id']].append(r)
    seen={normalize(r['example']) for s in ['snli','mnli_m'] for r in map(json.loads,(Q/'sources'/('chaosNLI_'+s+'.jsonl')).open())}
    counts=collections.Counter(test=len(t));rows=[]
    for i,z in t.items():
        assert len({r['label'] for r in a[i]})==1
        match=[r for r in a[i] if r['revised'] is False and all(z[k]==r[k]==r['revised_'+k] for k in ('premise','hypothesis'))]
        if not match:counts['changed']+=1;continue
        if normalize(z) in seen:counts['overlap']+=1;continue
        label=match[0]['label']
        if not all(x in predict.LABELS for x in [label,z['gold']]):counts['invalid']+=1;continue
        rows.append(dict(id=str(i),premise=z['premise'],hypothesis=z['hypothesis'],old=predict.LABELS.index(label),gold=predict.LABELS.index(z['gold'])))
    counts['included']=len(rows);counts['unique']=len(set(map(normalize,rows)))
    print(counts,flush=True)
    (R/'split.json').write_text(json.dumps(counts,indent=2))
    (R/'wanli_locked.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return rows

def run():
    rows=dataset()
    ids=np.array([r["id"] for r in rows])
    pairs=[(r["premise"],r["hypothesis"]) for r in rows]
    names=['mobile','distil','deberta','mini2','base4']
    predict.TASKS=('wanli',);predict.examples=lambda root,task:(ids,pairs)
    preds=[]
    for m in names:
        predict.predict(Paths(),m,2,24)
        f=np.load(R/'predictions'/m/'wanli.npz')
        assert np.array_equal(f['ids'],ids)
        preds.append(f['decision'])
    x=np.stack(preds,1)
    for key in ['all',0,1,2]:
        a=np.array([r['old'] for r in rows]);b=np.array([r['gold'] for r in rows])
        sel=a==key if key!='all' else np.ones(len(x),bool)
        p=x[sel];a=a[sel];b=b[sel]
        np.savez_compressed(R/('wanli'+('' if key=='all' else '-'+str(key))+'.npz'),names=names,ids=ids[sel],choices=p.astype('i2'),
            old=(p==a[:,None]).astype('i1'),revised=(p==b[:,None]).astype('i1'),old_key=a,author_key=b,
            repair_keep=np.ones(len(a),bool),filter_keep=np.ones(len(a),bool),fixed_retention=True,k=3)
if __name__=='__main__':run()
