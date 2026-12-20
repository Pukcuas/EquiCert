"""Exploratory joint hindsight cap for the one-flag protocol only."""
from study import *
from bounds import exclude
def run():
    rows=[];log=[]
    for b in QA_BOARDS:
        v,k,s=data(b);d=panel(b,v,k,s)['unanimous']
        rec=clairvoyant(b,d,50,{},[])
        assert summary(d,np.array(list(map(int,rec['ids'].split()))))['yes']==rec['feasible']
        cert='direct'
        if rec['individual']>rec['feasible']:
            a=d[0].arc;truth=d[1].sum(0)>0
            g=(d[1][:,truth]-a.lo[:,truth])//10
            assert np.array_equal(g*10,d[1][:,truth]-a.lo[:,truth])
            req=1-a.lo[:,truth].sum(0)//10
            possible=np.sort(g,axis=0)[-rec['paid']:].sum(0)>=req
            assert possible.sum()==rec['individual']
            try:
                exclude(b,g,req,possible,rec['paid'],d[3].astype(int),rec['feasible'],log)
                cert='integer elimination'
            except AssertionError:
                cert='solver only'
            print(b,rec['individual'],rec['feasible'],rec['upper'],cert,flush=True)
        rows.append(dict(**rec,certificate=cert))
    store_csv('onecap.csv',rows)
    if log:store_csv('onecap_layers.csv',log)
    for g0 in ('mmlu','platinum','chaos'):
        print(g0,[sum(r[k] for r in rows if r['source']==g0) for k in ['individual','feasible','upper']])
if __name__=='__main__':run()
