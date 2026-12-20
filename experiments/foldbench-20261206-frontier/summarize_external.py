from pathlib import Path
import csv
import json
import gzip
from common import HERE

def main():
    out=HERE/'results';rows=[]
    for fp in sorted(out.glob('blind-*-m10.csv.gz')):
        with gzip.open(fp,'rt') as f:log=list(csv.DictReader(f))
        board=log[0]['board']
        with (out/('oracle-'+board+'.csv')).open() as f:oracle=next(csv.DictReader(f))
        for b in (0,20,50,75,90,100):
            subset=[x for x in log if x['budget']==str(b) and x['seed']=='0'];by={x['method']:int(x['confirmed']) for x in subset}
            other={k:v for k,v in by.items() if k!='pack_width'}
            first=subset[0];best=max(other.values());winners='/'.join(k for k,v in other.items() if v==best)
            rows.append((board,b,first['rows'],first['models'],first['eligible'],first['flips'],by['pack_width'],by['focus_forecast'],by['uniform'],best,winners,*([oracle['joint_feasible'],oracle['joint_upper'],oracle['individual_upper']] if b==50 else ['','',''])))
    with (out/'盲测比较.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('board budget rows models eligible flips proposed former_champion random best_other tied_other_names joint_feasible joint_upper individual_upper'.split());w.writerows(rows)
if __name__=='__main__':main()
