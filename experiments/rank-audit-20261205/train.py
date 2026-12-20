"""Fit on one released QA collection, then freeze before auditing other sources."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def fit(X,y,penalty=0.01):
    mu=X.mean(0); sd=np.maximum(X.std(0),1e-6)
    design=np.column_stack([np.ones(len(X)),(X-mu)/sd])
    def loss(w):
        logit=design@w
        loss=np.mean(np.logaddexp(0,logit)-y*logit)+penalty*(w[1:]@w[1:])/2
        grad=design.T@(expit(logit)-y)/len(y)
        grad[1:]+=penalty*w[1:]
        return loss,grad
    result=minimize(loss,np.zeros(design.shape[1]),jac=True,method="L-BFGS-B",
                    options={"ftol":1e-14,"gtol":1e-10,"maxiter":500})
    if not result.success: raise RuntimeError(result.message)
    return mu,sd,result.x,int(result.nit)

def predict(X,mu,sd,w):
    return expit((X-mu)/sd@w[1:]+w[0])

def scores(p,y):
    p=np.clip(p,1e-14,1-1e-14)
    return dict(answers=int(y.size),brier=float(np.mean((p-y)**2)),
                nll=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))))

def train(prepared,out,other_ids=None):
    out.mkdir(parents=True,exist_ok=True)
    datasets={p.stem:dict(np.load(p)) for p in sorted(prepared.glob("*.npz"))}
    logs={}
    for tag,other in (("evouna-nq","evouna-tq"),("evouna-tq","evouna-nq")):
        src=datasets[tag]
        id_sources={k:v["ids"] for k,v in datasets.items()}
        if other_ids: id_sources.update(other_ids)
        forbidden=set().union(*(set(id_sources[n].tolist()) for n in (other,"nq301","mmlu-filter")))
        fit_pool=src["keep"] & ~np.isin(src["ids"],sorted(forbidden))
        hold=np.array([int(i[:8],16)%10==0 for i in src["ids"]])
        tr=fit_pool & ~hold; val=fit_pool & hold
        X,y=src["X"][tr],src["new"][tr]
        mu,sd,w,nit=fit(X.reshape(-1,X.shape[-1]),y.ravel())
        np.savez_compressed(out/(tag+"-weights.npz"),mu=mu,sd=sd,w=w,ids=src["ids"][tr])
        logs[tag]=dict(train_prompts=int(tr.sum()),validation_prompts=int(val.sum()),
                       prompt_hashes_excluded_for_overlap=int((src["keep"] & np.isin(src["ids"],sorted(forbidden))).sum()),
                       fit=scores(predict(X,mu,sd,w),y),valid=scores(predict(src["X"][val],mu,sd,w),src["new"][val]),
                       iterations=nit,penalty=.01,coefficients=w.tolist(),transferred_to={})
        for name,target in datasets.items():
            expected="evouna-tq" if name=="evouna-nq" else "evouna-nq"
            if tag!=expected: continue
            assert not set(src["ids"][tr]).intersection(target["ids"])
            pred=predict(target["X"],mu,sd,w)
            np.save(out/(name+"-p.npy"),pred,allow_pickle=False)
            logs[tag]["transferred_to"][name]=scores(pred[target["keep"]],target["new"][target["keep"]])
    (out/"training.json").write_text(json.dumps(logs,indent=2)+"\n")
    print({s:[v["train_prompts"],v["fit"]["answers"],v["validation_prompts"]] for s,v in logs.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();train(a.prepared,a.out)
