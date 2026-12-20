import collections
import hashlib
import json
import re
from pathlib import Path
import sys
import zipfile
from prepare_judge import BASE,save

def parse(data):
    table={};conflicts=set();invalid=0;short=0
    for row in data.decode('utf-8-sig',errors='replace').splitlines():
        parts=row.rstrip().split('\t')
        if not row.strip():continue
        if len(parts)<3:
            short+=1;continue
        item,topic,label=parts[:3]
        key=item.strip()+'|'+topic.strip()
        try:
            v=int(label.strip());v=v+2 if -2<=v<=2 else 5
        except ValueError:v=5
        invalid+=v==5
        if key in table and v!=table[key]:conflicts.add(key)
        table[key]=v
    return table,conflicts,invalid,short

def task(path,year):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        files=[k for k in z.namelist() if not k.startswith('__MACOSX/') and '/._' not in k]
        gold=[s for s in files if re.search('SemEval'+year+r'_task4_subtaskC_test(?:_(?:arabic|english))?_gold\.txt$',s,re.I)]
        assert gold
        for gpath in gold:
            lang='ar' if 'arabic' in gpath.lower() else 'en'
            suffix=r'[-_]c(?:[-_]'+('arabic' if lang=='ar' else 'english')+')?' if year=='2017' else r'[-_]c'
            seen=[];excluded=[];meta={}
            for k in files:
                fname=Path(k).name
                if not re.search(suffix+r'\.output$',fname,re.I):continue
                portions=Path(k).parts
                if any(p.startswith('_') for p in portions) or 'baseline' in fname.lower():
                    excluded.append(k);continue
                if year=='2017' and not re.search('arabic|english',fname,re.I):
                    raise ValueError('ambiguous submission language: '+k)
                seen.append(k)
            assert seen,(path,gpath)
            truth,conflict,_,short=parse(z.read(gpath));good={k for k,v in truth.items() if v<5}-conflict
            all_keys=good.copy();names=[];families=[];ranks=[]
            for k in sorted(seen):
                v,c,invalid,bad=parse(z.read(k));good&=v.keys()-c
                entrant=Path(k).parts[1]
                name=entrant+'/'+Path(k).stem if year=='2017' else Path(k).stem
                names.append(name);families.append(entrant);ranks.append(v)
                meta[k]={'available':len(v),'conflicts':len(c),'abstentions':invalid,'malformed_rows':bad,'sha256':hashlib.sha256(z.read(k)).hexdigest()}
            keys=sorted(good);assert keys and len(names)==len(set(names))
            taskname='sem'+year[-2:]+'-'+lang
            save(taskname,keys,names,families,[truth[k] for k in keys],[[r[k] for r in ranks] for k in keys],[-2,-1,0,1,2],[-1,-1,0,1,1],{'source_zip':path.name,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'gold_file':gpath,'gold_rows':len(all_keys),'unparsed_gold_records':short,'excluded_organizer_baselines':excluded,'submitted_teams':meta,'names':names})
            print(taskname,len(keys),len(names),flush=True)
if __name__=='__main__':task(Path(sys.argv[1]),sys.argv[2])
