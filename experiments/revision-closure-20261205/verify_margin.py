"""Independent raw-archive enumeration for the post-hoc MMLU public-key margin sensitivity.
No imports from published_keys.py or sensitivity.py. Writes only a temporary receipt.
"""
from fractions import Fraction
from pathlib import Path
import ast,csv,gzip,hashlib,io,itertools,json,re,tarfile,unicodedata
from collections import defaultdict
import numpy as np
import pyarrow as pa
import argparse
local=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='Independently validate the named-key margins, including newly eligible model pairs.')
parser.add_argument('--evidence',type=Path,default=local.parent/'revision-evidence-20261205')
parser.add_argument('--results',type=Path,default=local/'results')
parser.add_argument('--receipt',type=Path)
args=parser.parse_args()
E=args.evidence
P=E.parent/'rank-audit-20261205'
R=args.results
def rd(p):
 with p.open() as f:return list(csv.DictReader(f))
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

TABLE=R/'published-keys-margin-by-subject.csv'
SUMMARY=R/'published-keys-margin-summary.csv'
by_subject={(r['board'],r['archive'],Fraction(r['margin_points'])):r for r in rd(TABLE)}
assert len(by_subject)==len(rd(TABLE))
summary={(r['archive'],Fraction(r['margin_points'])):r for r in rd(SUMMARY)}
assert len(summary)==len(rd(SUMMARY))
MARGINS=(Fraction(0),Fraction(1,2),Fraction(1),Fraction(2))
FIELDS=('eligible','actual','confirmed','unresolved','unresolved_actual','either_lead')
counts=dict(raw_subjects=0,raw_rows=0,raw_model_score_cells=0,unordered_pairs=0,
            changed_retained_rows=0,enumerated_changed_item_pair_archives=0,
            classified_eligible_pair_archive_margin_cases=0,newly_eligible_below_one_point_pairs=0,
            newly_eligible_pair_archive_margin_cases=0,newly_eligible_actual_by_margin={},
            by_subject_rows=0,by_subject_integer_cells=0,summary_rows=0,summary_integer_cells=0,
            leave_one_subject_rates=0)
recomputed=[]
for tag,f,old,new,answers,withdraw,keep in boards():
    n,h=answers.shape;k=int(f['k']);assert k==4 and h==14
    old_scores=(answers==old[:,None]).astype(int)
    new_scores=(answers==new[:,None]).astype(int)
    assert np.array_equal(old_scores,f['old'])
    assert np.array_equal(new_scores[keep],f['revised'][keep])
    assert np.array_equal(keep,f['repair_keep']) and np.array_equal(withdraw,f['filter_keep'])
    assert np.array_equal(answers[:,:,None]==answers[:,None,:],f['choices'][:,:,None]==f['choices'][:,None,:])
    totals=old_scores.sum(0)
    pairs=[(a,b) if totals[a]<totals[b] else (b,a) for a,b in itertools.combinations(range(h),2)]
    aa,bb=np.array(pairs).T
    old_leads=totals[bb]-totals[aa]
    changed=keep&(new!=old)
    actual=((new_scores[:,aa]-new_scores[:,bb])[keep]).sum(0)
    unchanged=((new_scores[:,aa]-new_scores[:,bb])[keep&~changed]).sum(0)
    limits={arch:[unchanged.copy(),unchanged.copy()] for arch in ('bits','partition')}
    limits['named']=[actual.copy(),actual.copy()]
    for q in np.flatnonzero(changed):
        wrong_labels=[z for z in range(k) if z!=old[q]]
        # Enumerate every full-roster relabeling compatible with the anonymous partition.
        # Unoccupied labels are harmless duplicate histories; all occupied assignments occur.
        gaps=[]
        for label_order in itertools.permutations(wrong_labels):
            rename=dict(zip(wrong_labels,label_order));rename[int(old[q])]=int(old[q])
            history=np.array([rename[int(x)] for x in answers[q]])
            assert np.array_equal(history==old[q],old_scores[q])
            assert np.array_equal(history[:,None]==history[None,:],answers[q,:,None]==answers[q,None,:])
            gaps.append((history[aa]==new[q]).astype(int)-(history[bb]==new[q]))
        partition_low=np.min(gaps,axis=0);partition_high=np.max(gaps,axis=0)
        limits['partition'][0]+=partition_low;limits['partition'][1]+=partition_high
        # With only correctness retained, each pair assignment extends to a full roster:
        # assign every other old-correct model the old key and every old-wrong model any wrong key.
        bit_gaps=[]
        for a,b in pairs:
            aa_allowed=[int(old[q])] if old_scores[q,a] else wrong_labels
            bb_allowed=[int(old[q])] if old_scores[q,b] else wrong_labels
            possible=[int(x==new[q])-int(y==new[q]) for x,y in itertools.product(aa_allowed,bb_allowed)]
            bit_gaps.append((min(possible),max(possible)))
        lo,hi=np.array(bit_gaps).T
        limits['bits'][0]+=lo;limits['bits'][1]+=hi
        counts['enumerated_changed_item_pair_archives']+=2*len(pairs)
    assert np.all(limits['bits'][0]<=limits['partition'][0])
    assert np.all(limits['partition'][0]<=actual) and np.all(actual<=limits['partition'][1])
    assert np.all(limits['partition'][1]<=limits['bits'][1])
    # Determine eligibility afresh from all 91 unordered pairs, not the primary eligible file.
    eligible_by_margin={m:[j for j,v in enumerate(old_leads) if Fraction(int(v),n)>m/100] for m in MARGINS}
    primary=set(eligible_by_margin[Fraction(1)])
    lower_union=set(eligible_by_margin[Fraction(0)])|set(eligible_by_margin[Fraction(1,2)])
    counts['newly_eligible_below_one_point_pairs']+=len(lower_union-primary)
    for m in MARGINS:
        eligible=eligible_by_margin[m]
        new_cases=set(eligible)-primary
        if m<1:
            counts['newly_eligible_pair_archive_margin_cases']+=3*len(new_cases)
            key=str(float(m))
            counts['newly_eligible_actual_by_margin'][key]=counts['newly_eligible_actual_by_margin'].get(key,0)+sum(Fraction(int(actual[j]),int(keep.sum()))>m/100 for j in new_cases)
        for arch,(lo,hi) in limits.items():
            vals=dict.fromkeys(FIELDS,0)
            for j in eligible:
                observed=Fraction(int(actual[j]),int(keep.sum()))
                low=Fraction(int(lo[j]),int(keep.sum()));high=Fraction(int(hi[j]),int(keep.sum()))
                truth=observed>m/100;confirm=low>m/100
                unresolved=low<=m/100<high
                either=low<-m/100 and high>m/100
                vals['eligible']+=1;vals['actual']+=truth;vals['confirmed']+=confirm
                vals['unresolved']+=unresolved;vals['unresolved_actual']+=unresolved and truth
                vals['either_lead']+=either
                assert not confirm or truth
                assert not either or unresolved
                counts['classified_eligible_pair_archive_margin_cases']+=1
            r=by_subject[tag,arch,m]
            for key,value in vals.items():assert int(r[key])==value,(tag,arch,str(m),key,r[key],value)
            recomputed.append(dict(board=tag,archive=arch,margin=m,**vals))
            counts['by_subject_rows']+=1;counts['by_subject_integer_cells']+=len(vals)
    counts['raw_subjects']+=1;counts['raw_rows']+=n;counts['raw_model_score_cells']+=n*h
    counts['unordered_pairs']+=len(pairs);counts['changed_retained_rows']+=int(changed.sum())

concentration=[]
for (arch,m),saved in sorted(summary.items()):
    rows=[r for r in recomputed if r['archive']==arch and r['margin']==m]
    totals={k:sum(r[k] for r in rows) for k in FIELDS}
    extras=dict(boards=len(rows),boards_with_actual=sum(r['actual']>0 for r in rows),
                boards_with_unresolved_actual=sum(r['unresolved_actual']>0 for r in rows),
                max_one_board_unresolved_actual=max(r['unresolved_actual'] for r in rows))
    for key,v in dict(totals,**extras).items():assert int(saved[key])==v,(arch,str(m),key)
    # Remove each subject explicitly and resummate the other 56, rather than subtracting the summary.
    leave=[]
    for omitted in rows:
        others=[r for r in rows if r['board']!=omitted['board']]
        numerator=sum(r['unresolved_actual'] for r in others);denominator=sum(r['actual'] for r in others)
        if denominator:leave.append((omitted['board'],Fraction(numerator,denominator)))
    minimum=min(v for _,v in leave);maximum=max(v for _,v in leave)
    assert saved['leave_one_unresolved_fraction_min']==f'{float(minimum):.6f}'
    assert saved['leave_one_unresolved_fraction_max']==f'{float(maximum):.6f}'
    counts['leave_one_subject_rates']+=len(leave)
    counts['summary_rows']+=1;counts['summary_integer_cells']+=len(totals)+len(extras)
    concentration.append(dict(archive=arch,margin_points=float(m),**totals,**extras,
        max_subjects=[r['board'] for r in rows if r['unresolved_actual']==extras['max_one_board_unresolved_actual']],
        leave_one_min=float(minimum),leave_one_max=float(maximum),
        leave_one_min_subjects=[s for s,v in leave if v==minimum],
        leave_one_max_subjects=[s for s,v in leave if v==maximum]))
assert counts['by_subject_rows']==len(by_subject)==684
assert counts['summary_rows']==len(summary)==12
receipt=dict(status='PASS',post_hoc=True,review_independence='same-family',acceptance_status='provisional',
    counts=counts,concentration=concentration,
    checked_input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [TABLE,SUMMARY]},
    implementation='Raw MMLU Arrow and response CSV reconstruction; explicit legal-history enumeration; Fraction comparisons; no producer imports',
    limitations=['No model inference or new human labels','Individual-pair extrema; no joint-ranking feasibility claim','Leave-one is descriptive sensitivity, not a confidence interval'])
if args.receipt: args.receipt.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(counts,indent=2))
for r in concentration:
    if r['margin_points']==1 and r['archive']!='named':print(json.dumps(r,ensure_ascii=False))
