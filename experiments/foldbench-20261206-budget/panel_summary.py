"""Summarize the blind, common-information comparison and its per-pair costs."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiment import HERE,audit,oldrun
from reuse import arrays_for

R=HERE/'results'


def read(path):
    with (gzip.open(path,'rt') if path.name.endswith('.gz') else path.open()) as f:return list(csv.DictReader(f))


def summarize():
    costs=read(R/'first-confirmation-costs.csv.gz');records=read(R/'summary.csv')
    out=[]
    for panel in ('A','B','C'):
        for tag in ('anonymous','single','cross'):
            names={f'reuse-{panel}-{tag}',f'reuse-extra-{panel}-{tag}',f'reuse-aux-{panel}-{tag}',f'gain-{panel}-{tag}'}
            cells=defaultdict(dict)
            for d in records:
                if d['run'] in names:
                    cells[d['method']][d['budget']]=float(d['mean_confirmed'])
            c=defaultdict(list)
            for d in costs:
                if d['run'] in names and int(d['flips']):
                    c[d['method']].append(100*float(d['sum_fractions'])/int(d['flips']))
            for m,x in cells.items():
                # A cluster medoid set for a fixed budget is not a nested queue;
                # such a selector has a valid coverage metric and no stop-cost metric.
                out.append([panel,tag,m,x.get('50'),x.get('75'),x.get('90'),np.mean(c[m]) if c[m] else None])
    with (R/'panels.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['panel','contract','method','B50','B75','B90','mean_first_cost_pct']);writer.writerows(out)
    scores=[r for r in out if r[0]=='C' and r[1]=='cross' and r[-1] is not None]
    comparator=min((r for r in scores if r[2]!='focus_gain'),key=lambda r:r[-1])[2]
    chosen='focus_gain'
    path=HERE/'external/reuse-C.npz';arc,y=arrays_for(path,'cross')
    with np.load(path) as data:names=data['names'];old=data['old'].mean(0);new=data['revised'].mean(0)
    flips=y.sum(0)>0
    paid=defaultdict(list)
    for f in (R/'gain-C-cross.queues.csv.gz',R/'reuse-C-cross.queues.csv.gz',R/'reuse-extra-C-cross.queues.csv.gz',R/'reuse-aux-C-cross.queues.csv.gz'):
        for row in read(f):
            if row['budget']!='100' or row['method'] not in (chosen,comparator):continue
            q=np.fromstring(row['order'],sep=' ',dtype='i4')
            ff,stops=oldrun.decisions(arc,y,q);assert np.array_equal(ff,flips)
            paid[row['method']].append(stops[flips])
    assert len(paid[chosen])==len(paid[comparator])==16
    mine=np.mean(paid[chosen],axis=0);other=np.mean(paid[comparator],axis=0)
    a,b=arc.left[flips],arc.right[flips]
    with (R/'blind-pairs.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['challenger','old_leader','old_lead_pp','new_lead_pp','ours_mean_rows','best_control','control_mean_rows'])
        for i,j,u,v in zip(a,b,mine,other):wr.writerow([names[i],names[j],100*(old[j]-old[i]),100*(new[i]-new[j]),u,comparator,v])
    def org(name):return name.split('--')[0] if '--' in name else name
    families=np.array([org(s) for s in names]);sensitivity={}
    for fam in sorted(set(families[a])|set(families[b])):
        mask=(families[a]!=fam)&(families[b]!=fam)
        if mask.any():sensitivity[fam]={'retained_pairs':int(mask.sum()),'mean_rows_saved':round(float((other-mine)[mask].mean()),4)}
    result={'eligible':len(arc.left),'flips':len(a),'comparator':comparator,'ours_mean_rows':float(mine.mean()),'control_mean_rows':float(other.mean()),'earlier_equal_later':[int((mine<other).sum()),int((mine==other).sum()),int((mine>other).sum())],'leave_one_publisher_out_scoring_only':sensitivity}
    (R/'blind-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':print(json.dumps(summarize()))
