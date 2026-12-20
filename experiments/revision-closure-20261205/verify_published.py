from pathlib import Path
import ast,csv,gzip,hashlib,io,itertools,json,re,tarfile,unicodedata
from collections import defaultdict
import numpy as np
import pyarrow as pa
import argparse
parser=argparse.ArgumentParser(description='Independently enumerate old answers for each published-key comparison.')
local=Path(__file__).resolve().parent
parser.add_argument('--evidence',type=Path,default=local.parent/'revision-evidence-20261205')
parser.add_argument('--results',type=Path,default=local/'results')
args=parser.parse_args()
E=args.evidence
P=E.parent/'rank-audit-20261205'
R=args.results
def rd(p):
 with p.open() as f:return list(csv.DictReader(f))
expected={(r['board'],r['policy'],r['archive'],r['challenger'],r['old_leader']):r for r in rd(R/'published-keys-pairs.csv')}
board_expected={(r['board'],r['policy'],r['archive']):r for r in rd(R/'published-keys-boards.csv')}
def archive(path):
 with tarfile.open(path) as f:return {m.name:f.extractfile(m).read() for m in f if m.isfile()}
experts=archive(P/'sources/redux-release.tar.gz');submissions=archive(P/'sources/redux.tar.gz')
def parse_key(v,options):
 s=str(v).strip()
 if s.lower() in list('abcd'):return 'abcd'.index(s.lower())
 try:
  z=float(s)
  if z in [0,1,2,3]:return int(z)
 except ValueError:pass
 matching=[i for i,x in enumerate(options) if x.casefold()==s.casefold()]
 return matching[0] if len(matching)==1 else None
def boards():
 for name in sorted(experts):
  if not name.endswith('.arrow'):continue
  subject=name.split('/')[0];tag='mmlu-'+subject
  f=dict(np.load(E/'prepared'/(tag+'.npz')))
  ann=defaultdict(set)
  for x in pa.ipc.open_stream(pa.BufferReader(experts[name])).read_all().to_pylist():
   typ=str(x['error_type']).strip().lower();ch=tuple(x['choices'])
   ann[x['question'],ch,int(x['answer'])].add((typ,parse_key(x['correct_answer'],ch) if typ=='wrong_groundtruth' else None))
  oo=[];nn=[];xx=[];kk=[];ff=[];ii=[]
  for x in csv.DictReader(io.StringIO(submissions['outputs/multi_expert_helm/'+subject+'.csv'].decode('utf-8-sig'))):
   a=[x[m].strip().upper() for m in f['names']]
   if any(v not in 'ABCD' or len(v)!=1 for v in a):continue
   old=int(x['groundtruth_answer']);labels=ann[x['question'],tuple(ast.literal_eval(x['choices'])),old]
   assert len(labels)==1
   kind,new=next(iter(labels));oo.append(old);nn.append(old if new is None else new);xx.append(['ABCD'.index(v) for v in a]);ff.append(kind=='ok');kk.append(kind=='ok' or kind=='wrong_groundtruth' and new is not None)
   words=re.findall(r'\w+',unicodedata.normalize('NFKC',x['question']).casefold());ii.append(hashlib.sha256(' '.join(words).encode()).hexdigest())
  assert np.array_equal(ii,f['ids'])
  yield tag,f,np.array(oo),np.array(nn),np.array(xx),np.array(ff),np.array(kk)
 for task in ['alphanli','mnli_m','snli']:
  tag='chaos-'+task;f=dict(np.load(E/'prepared'/(tag+'.npz')));raw=[json.loads(x) for x in (E/'sources'/('chaosNLI_'+task+'.jsonl')).read_text().splitlines()]
  labs=['1','2'] if task=='alphanli' else ['e','n','c'];oo=np.array([labs.index(str(x['old_label'])) for x in raw]);vv=np.array([[x['label_counter'].get(k,0) for k in labs] for x in raw]);nn=vv.argmax(1);keep=(vv==vv.max(1)[:,None]).sum(1)==1
  assert np.array_equal(vv,f['votes'])
  choices=[]
  for mod in f['names']:
   z=np.load(E/'predictions'/str(mod)/(task+'.npz'));assert np.array_equal(z['ids'],f['ids']);log=z['logits'].astype(float)
   choices.append((log[:,0]-np.logaddexp.reduce(log,axis=1)).reshape(-1,2).argmax(1) if task=='alphanli' else log.argmax(1))
  yield tag,f,oo,nn,np.array(choices).T,keep&(oo==nn),keep
counts=dict(boards=0,raw_item_records=0,pair_condition_rows=0,real_changed_item_pair_archive_checks=0,board_condition_rows=0)
records=[];witnesses=[]
for tag,f,old,new,answers,withdraw,keep in boards():
 n,h=answers.shape;k=int(f['k']);names=list(f['names']);o=(answers==old[:,None]).astype(int)
 assert np.array_equal(o,f['old']) and np.array_equal(keep,f['repair_keep']) and np.array_equal(withdraw,f['filter_keep'])
 assert np.array_equal((answers==new[:,None])[keep],f['revised'][keep]);assert np.array_equal(answers[:,:,None]==answers[:,None,:],f['choices'][:,:,None]==f['choices'][:,None,:])
 totals=o.sum(0);pairs=[]
 for a,b in itertools.combinations(range(h),2):
  if 100*abs(totals[a]-totals[b])>n:pairs.append((a,b) if totals[a]<totals[b] else (b,a))
 aa,bb=np.array(pairs).T;counts['boards']+=1;counts['raw_item_records']+=n
 for policy,target,ret in [('delete',old,withdraw),('repair',new,keep)]:
  actual=((answers==target[:,None])[:,aa].astype(int)-(answers==target[:,None])[:,bb])[ret].sum(0)
  changed=ret&(old!=target)
  for arch in ['bits','partition','named']:
   lower=np.zeros(len(pairs),int);upper=np.zeros(len(pairs),int);local=[]
   for i in np.flatnonzero(ret):
    real=(answers[i,aa]==target[i]).astype(int)-(answers[i,bb]==target[i])
    if arch=='named' or old[i]==target[i]:lo=hi=real
    elif arch=='partition':
     other=[v for v in range(k) if v!=old[i]];poss=[]
     for perm in itertools.permutations(other):
      mapping=dict(zip(other,perm));x=np.array([old[i] if v==old[i] else mapping[v] for v in answers[i]])
      assert np.array_equal(x==old[i],o[i])
      poss.append((x[aa]==target[i]).astype(int)-(x[bb]==target[i]))
     lo=np.min(poss,axis=0);hi=np.max(poss,axis=0)
     counts['real_changed_item_pair_archive_checks']+=len(pairs)
    else:
     vals=[]
     for a,b in pairs:
      allowed_a=[old[i]] if o[i,a] else [v for v in range(k) if v!=old[i]]
      allowed_b=[old[i]] if o[i,b] else [v for v in range(k) if v!=old[i]]
      gaps=[int(x==target[i])-int(y==target[i]) for x,y in itertools.product(allowed_a,allowed_b)]
      vals.append((min(gaps),max(gaps)))
     lo,hi=np.array(vals).T;counts['real_changed_item_pair_archive_checks']+=len(pairs)
    lower+=lo;upper+=hi
   yes=100*lower>ret.sum();no=100*upper<=ret.sum();positive=100*actual>ret.sum();unresolved=~(yes|no)
   for p,(a,b) in enumerate(pairs):
    r=expected[tag,policy,arch,names[a],names[b]]
    computed=dict(n=n,kept=int(ret.sum()),old_gap=int(totals[a]-totals[b]),min_new_gap=int(lower[p]),actual_new_gap=int(actual[p]),max_new_gap=int(upper[p]),actual_reversal=int(positive[p]))
    assert all(int(r[q])==v for q,v in computed.items()),(tag,arch,p,computed,r)
    assert r['decision']==('confirm' if yes[p] else 'exclude' if no[p] else 'unresolved')
   b=board_expected[tag,policy,arch];vals=dict(original_items=n,kept_items=int(ret.sum()),different_key_items=int(changed.sum()),eligible=len(pairs),actual_reversals=int(positive.sum()),certified=int(yes.sum()),excluded=int(no.sum()),unresolved=int(unresolved.sum()),unresolved_actual=int((unresolved&positive).sum()),unresolved_nonreversal=int((unresolved&~positive).sum()))
   assert all(int(b[q])==v for q,v in vals.items())
   records.append(dict(source=b['source'],policy=policy,archive=arch,**vals));counts['pair_condition_rows']+=len(pairs);counts['board_condition_rows']+=1
for s in rd(R/'published-keys-summary.csv'):
 rr=[r for r in records if all(r[k]==s[k] for k in ['source','policy','archive'])]
 assert len(rr)==int(s['boards'])
 for key in rr[0]:
  if key not in ['source','policy','archive']:assert sum(r[key] for r in rr)==int(s[key])
assert counts['pair_condition_rows']==len(expected)
print(json.dumps(counts,indent=2))
