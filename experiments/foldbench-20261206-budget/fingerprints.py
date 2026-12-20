"""Fingerprint complete answer vectors to find identical submissions across panels."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    lookup=defaultdict(list);all_names={}
    for name in ('A','B','C'):
        base=HERE/'external/raw'/('ifbench' if name=='A' else 'ifbench-'+name.lower())
        with gzip.open(HERE/'external/raw/ifbench/official-input.jsonl.gz','rt') as f:
            prompts=[json.loads(row)['prompt'] for row in f]
        report=json.loads((HERE/'external'/('reuse-'+name+'-inputs.json')).read_text())
        for model in report['roster']:
            if model in report['excluded']:continue
            with gzip.open(base/(model+'-strict.jsonl.gz'),'rt') as f:
                ans={r['prompt']:r['response'] for r in map(json.loads,f)}
            assert set(ans)==set(prompts)
            raw=json.dumps([ans[q] for q in prompts],ensure_ascii=False,separators=(',',':')).encode()
            fp=hashlib.sha256(raw).hexdigest();lookup[fp].append([name,model]);all_names[name+'/'+model]=fp
    repeated={fp:m for fp,m in lookup.items() if len(m)>1}
    near=[]
    for q in all_names:
        for k in all_names:
            if q>=k:continue
            if q.split('/')[-1].split('--')[-1].lower()==k.split('/')[-1].split('--')[-1].lower():near.append([q,k,all_names[q]==all_names[k]])
    out={'registered_complete_directory_ids':len(all_names),'unique_full_response_vectors':len(lookup),'repeated_fingerprints':repeated,'matching_basename':near,'sha256_by_directory':all_names}
    (HERE/'results/answer-fingerprints.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='sha256_by_directory'})


if __name__=='__main__':main()
