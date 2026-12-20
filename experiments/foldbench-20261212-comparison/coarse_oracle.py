"""Strong coarse-information ceiling and paired 2x2 interactions."""
from archive_factorial import *
def main():
    certs=[];est=[]
    assigned=rows(OUT/'archive_factorial.csv')
    for name in QA_BOARDS:
        v=bits_view(name,load(name))
        # Never use a full-archive solution as evidence. Only its IDs can seed a
        # feasible coarse certificate recomputed from scratch, as for any panel.
        row=clairvoyant(name,v,50,{},[])
        certs.append(row)
        if row["flips"]:print(name,row["individual"],row["feasible"],row["upper"],flush=True)
    table("oracle_bits.csv",certs)
    for name in ('mmlu','platinum'):
        boards=sorted({r["board"] for r in assigned if r["source"]==name})
        ids={b:i for i,b in enumerate(boards)}
        cells=np.zeros((len(boards),2,2))
        den=np.zeros(len(boards))
        # Accumulate counts before taking the mean across the three seeds.
        for r in assigned:
            if r['board'] not in ids or r['planner'] not in ('bits','full'):continue
            i=ids[r['board']]
            cells[i,int(r['planner']=='full'),int(r['verifier']=='full')]+=int(r['yes'])
            den[i]=int(r['flips'])
        cells/=3
        v00,v01,v10,v11=cells.reshape(len(boards),4).T
        delta={'both':v11-v00,'verifier_given_old':v01-v00,'planner_given_old':v10-v00,
               'planner_given_full':v11-v01,'verifier_given_full':v11-v10,
               'interaction':(v11-v10)-(v01-v00)}
        idx=np.random.default_rng(20261212).integers(len(boards),size=(REPS,len(boards)))
        tot=den[idx].sum(1);valid=tot>0
        for effect,x in delta.items():
            boot=100*x[idx].sum(1)[valid]/tot[valid]
            lo,hi=np.percentile(boot,[2.5,97.5])
            loo=(x.sum()-x)*100/(den.sum()-den)
            est.append(dict(source=name,effect=effect,delta=x.sum(),pp=x.sum()*100/den.sum(),lo=lo,hi=hi,
                valid=int(valid.sum()),wins=int((x>0).sum()),losses=int((x<0).sum()),
                leave_min=loo.min(),leave_max=loo.max()))
    table('interactions.csv',est)
if __name__=='__main__':main()
