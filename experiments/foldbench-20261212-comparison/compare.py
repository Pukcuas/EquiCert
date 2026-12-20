"""Budget-matched replay. All official routines receive old matrices or paid entries only."""
import argparse
import ast
import contextlib
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import io
import sys
import tarfile
import time
import types
import warnings

for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["TQDM_DISABLE"] = "1"
import numpy as np
import scipy
from scipy.stats import kendalltau, rankdata
from scipy.special import xlogy
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits
import kmedoids

ROOT = Path(__file__).resolve().parent
FRONT = ROOT.parent/"foldbench-20261206-frontier"
OLD = ROOT.parent/"foldbench-20261208-comparison"
QA = ROOT.parent/"revision-evidence-20261205"/"prepared"
OUT = ROOT/"results"
SRC = ROOT/"sources"
sys.path[:0] = [str(FRONT), str(OLD), str(SRC)]
from common import audit, make_fixed, development, oldrun
from run_frontier import obtain
from fisher import fit_items
from run_summ_eval import load_panel
from run_emnlp import select as emnlp
from sources.mrmr_eval.mrmr import MRMRPred_MID_y, MRMRPred_MIQ_y
from active_estimators import LUREEstimator
from external_eval import make_board

BUDGETS = (20, 50, 75, 90)
SEEDS = (0, 1, 2)
HEAVY = ("bestsample", "anneal", "mrmr_mid", "mrmr_miq")
STATIC = ("uniform","old_bits","answers","avg","var","rho","tau_c","lcmd","maxdist","lure")
DYNAMIC = ("fisher","active_width","candidate","no_direction","focus_forecast","pack","pack_width")
SPECIAL = ("challenge23","trec19-mean","trec20-loosen","trec22-loosen","trec23-loosen",
           "summeval-s46-s5","summeval-s5-s55")
FRESH = ("wmt23-ende","wmt23-zhen")

def source_fn(filename, function, cls=None, extra=None):
    """Extract exact author functions without importing their unrelated dependencies."""
    path = SRC/filename
    body = ast.parse(path.read_text()).body
    if cls:
        body = next(x.body for x in body if isinstance(x, ast.ClassDef) and x.name == cls)
    node = next(x for x in body if isinstance(x, ast.FunctionDef) and x.name == function)
    scope = dict(np=np, scipy=scipy, **(extra or {}))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec",
                 flags=__import__("__future__").annotations.compiler_flag), scope)
    return scope[function]

absolute = source_fn("tacl_evaluate.py","get_model_absolute")
module = types.SimpleNamespace(evaluate=types.SimpleNamespace(get_model_absolute=absolute))
tacl = [source_fn("tacl_methods.py", name, extra={"subset2evaluate":module})
        for name in ("metric_avg","metric_var","metric_consistency")]
pmf = source_fn("active_acquisition.py","get_pmf_distr","Acquisition")

def old_metrics(x):
    data = [{"scores":{j:{"old":v} for j,v in enumerate(row)}} for row in x]
    avg, var, tau_c = (np.asarray(fn(data,metric="old")) for fn in tacl)
    rank = rankdata(x,axis=1)
    rank -= rank.mean(1,keepdims=True)
    target = rankdata(x.mean(0))
    target -= target.mean()
    norm = np.linalg.norm(rank,axis=1)*np.linalg.norm(target)
    rho = np.divide(rank @ target,norm,out=np.zeros(len(x)),where=norm>0)
    return dict(avg=avg,var=var,rho=rho,tau_c=tau_c)

def distance_order(features, tie, lcmd=True):
    # Pre-permute rows to use the same independent tie-break for all selectors.
    seq = np.argsort(tie)
    x = features[seq].astype(float)
    nearest = np.full(len(x),np.inf)
    owner = np.zeros(len(x),int)
    used = np.zeros(len(x),bool)
    pick = int(np.argmax(np.sum(x*x,axis=1)))
    order = []
    for t in range(len(x)):
        used[pick] = True
        order.append(seq[pick])
        sq = np.sum((x-x[pick])**2,axis=1)
        closer = sq < nearest
        owner[closer] = t
        nearest[closer] = sq[closer]
        if not nearest.any():
            order.extend(seq[~used])
            break
        valid = ~used
        if lcmd:
            mass = np.bincount(owner,weights=nearest,minlength=t+1)
            valid &= mass[owner] == mass.max()
        pick = np.argmax(np.where(valid,nearest,-np.inf))
    return np.asarray(order,int)

def anchors(x, k, seed, tie, kind):
    n = len(x)
    if kind == "tiny":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",ConvergenceWarning)
            km = KMeans(n_clusters=k, n_init="auto", random_state=seed)
            km.fit(x, sample_weight=np.full(n,1/n))
        reps = pairwise_distances(km.cluster_centers_,x).argmin(1)
        membership = km.labels_
    else:
        # APW-hard uses archived binary correctness as the proxy for logit confidence.
        z = x-x.mean(1,keepdims=True)
        norms = np.linalg.norm(z,axis=1,keepdims=True)
        z = np.divide(z,norms,out=np.zeros_like(z),where=norms>0)
        corr = np.clip(z @ z.T,-1,1)
        for flag in (0,1):
            same_constant = (norms[:,0]==0) & (x[:,0]==flag)
            corr[np.ix_(same_constant,same_constant)] = 1.
        np.fill_diagonal(corr,1.)
        reps = np.array(kmedoids.fasterpam(1-corr,k,init="random",random_state=seed,n_cpu=1).medoids,int)
        membership = corr[reps].argmax(0)
    # Merge repeated anchors for scoring. Never charge twice for a repeat.
    weights = np.bincount(reps[membership],minlength=n)/n
    first = list(dict.fromkeys(reps.tolist()))
    count = len(first)
    unused = np.ones(n,bool)
    unused[first] = False
    ids = np.asarray(first,int)
    extra = np.flatnonzero(unused)
    ids = np.r_[ids, extra[np.argsort(tie[extra])[:k-count]]]
    assert abs(weights[ids].sum()-1) < 1e-8
    return ids,weights[ids],k-count

def active_entropy(old, tie, seed):
    rate = old.mean(1)
    entropy = -xlogy(rate,rate)-xlogy(1-rate,1-rate)
    rng = np.random.default_rng(seed)
    pool = np.argsort(tie)
    ids,prob = [],[]
    while len(pool):
        q = pmf(None,entropy[pool],0.1)
        pick = rng.multinomial(1,q).argmax()
        ids.append(pool[pick])
        prob.append(q[pick])
        pool = np.delete(pool,pick)
    return np.asarray(ids), np.asarray(prob)

def fisher_prefix(x, tie, paid_grades, retained, items, k):
    # The initial calibration batch and the last batch both respect the remaining cap.
    a,b = items
    n,m = x.shape
    ability = np.zeros(m)
    seen = np.zeros(n,bool)
    valid = np.zeros(n,bool)
    answers = np.zeros((n,m))
    ids = []
    scores = a.copy()
    while len(ids)<k:
        batch = min(25 if not ids else (n*5+99)//100,k-len(ids))
        chosen = np.lexsort((tie,-np.where(seen,-np.inf,scores)))[:batch]
        assert not seen[chosen].any()
        seen[chosen] = True
        valid[chosen] = retained[chosen]
        answers[chosen] = paid_grades[chosen]
        ids.extend(chosen)
        if len(ids)==k:
            break
        for _ in range(12):
            p = scipy.special.expit(a[valid,None]*ability+b[valid,None])
            step = (a[valid] @ (p-answers[valid])+ability) / ((a[valid]**2) @ (p*(1-p))+1)
            ability -= np.clip(step,-1,1)
            if abs(step).max()<1e-6:
                break
        p = scipy.special.expit(a[:,None]*ability+b[:,None])
        scores = a*a*(p*(1-p)).sum(1)
    return np.array(ids,int)

def mt_data(lang):
    path = SRC/f"mqm-{lang}.tar.gz"
    tree = json.loads((SRC/"mqm-index.json").read_text())["tree"]
    sha = next(x["sha"] for x in tree if x["path"].endswith("/mqm_generalMT2023_"+lang+".3ratingsPerSegment.tsv.tar.gz"))
    blob = path.read_bytes()
    assert hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest()==sha
    annot = {}
    from collections import Counter
    severities = Counter()
    with tarfile.open(path,"r:gz") as t:
        members = [m for m in t if m.name.endswith(".tsv") and not Path(m.name).name.startswith("._")]
        assert len(members)==1
        f = t.extractfile(members[0])
        assert f.readline().decode().startswith("system\tdoc\tdocSegId\tglobalSegId\trater")
        for data in f:
            row = data.decode("utf8").rstrip("\n").split("\t")
            if len(row)<9:
                assert not data.strip()
                continue
            system,doc,seg,gid,rater = row[:5]
            category,severity = (x.strip().lower() for x in row[7:9])
            if not rater:
                continue
            severities[severity]+=1
            severity_id = 2 if ("major" in severity or "non-translation" in category or "critical" in severity) else int("minor" in severity)
            reviews = annot.setdefault((doc,seg,gid),{}).setdefault(system,{})
            reviews[rater] = max(reviews.get(rater,0),severity_id)
    systems = sorted(set(s for d in annot.values() for s in d))
    roster = [s for s in systems if not s.lower().startswith(("ref","human"))]
    keys = sorted(k for k,d in annot.items() if all(len(d.get(s,{}))==3 for s in roster))
    assert len(roster)>1 and keys,(systems,severities,len(annot))
    # One record per rater even for segments with several marked error spans.
    votes = np.array([[sorted(annot[k][s].values()) for s in roster] for k in keys],dtype=np.int8)
    meta = dict(systems=roster,excluded=sorted(set(systems)-set(roster)),original=len(annot),
                retained=len(keys),severities=dict(severities),git_blob=sha,
                archive_sha256=hashlib.sha256(blob).hexdigest(),votes=int(votes.size))
    return (votes[:,:,1]==0).astype(int),(votes[:,:,1]<2).astype(int),keys,meta

def load(board, margin=10):
    if board.startswith(("mmlu-","platinum-","chaos-")):
        return development(QA/(board+".npz"),margin)
    if board in ("trec19-mean","trec20-loosen"):
        return make_board(board,margin)
    loosen = False
    if board.startswith("summeval"):
        _,left,right = board.split("-")
        mats = load_panel()[0]
        old,new=mats[left],mats[right]
        groups = np.broadcast_to(np.arange(old.shape[1]),old.shape)
    elif board in FRESH:
        old,new,keys,meta = mt_data(board.split("-")[-1])
        groups = np.broadcast_to(np.arange(old.shape[1]),old.shape)
        loosen = True
    else:
        tag = "challenge23" if board=="challenge23" else "syndl"+board[4:6]
        with np.load(FRONT/f"syn-regrade/data/{tag}.npz") as f:
            old,new,groups=f["old"],f["new"],f["groups"]
            if tag!="challenge23":
                with gzip.open(FRONT/f"syn-regrade/sources/{tag}-used.jsonl.gz","rt") as g:
                    raw=[json.loads(line) for line in g]
                assert [q for q,_,_ in raw]==f["ids"].astype(str).tolist()
                grade=np.array([[(labels[x][0] or 0) for x in outputs] for _,outputs,labels in raw])
                assert np.array_equal(grade>=2,old)
                new=(grade>=1).astype(int)
                loosen=True
    lower=old if loosen else np.zeros_like(old)
    return make_fixed(old,new,groups,groups,lower,np.ones_like(old),margin)

def source_tag(name):
    return name.split("-")[0] if name.startswith(("mmlu-","platinum-","chaos-")) else name

def corr(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0:
        return None
    return float(kendalltau(a,b).statistic)

def assess(pub,y,new,keep,ids,native):
    arc=pub.arc
    n,k=len(new),len(ids)
    assert len(set(ids))==k and min(ids)>=0 and max(ids)<n
    assert np.all(arc.lo<=y) and np.all(y<=arc.hi)
    full=y.sum(0)>0
    lower=arc.lo.sum(0)+(y[ids]-arc.lo[ids]).sum(0)
    upper=arc.hi.sum(0)+(y[ids]-arc.hi[ids]).sum(0)
    assert not ((lower>0)&~full).any() and not ((upper<=0)&full).any()
    revised=new*keep[:,None]
    gold=revised.sum(0)
    numerator=k*arc.bits.sum(0)+n*(revised[ids]-arc.bits[ids]).sum(0)
    return dict(eligible=len(full),flips=int(full.sum()),yes=int((lower>0).sum()),
                decided=int(((lower>0)|(upper<=0)).sum()),tau=corr(numerator,gold),
                mae=float(np.abs(numerator/(k*n)-gold/n).mean()),
                native_tau=corr(native,gold) if native is not None else None,
                native_mae=float(np.abs(native-gold/n).mean()) if native is not None else None)

def strategies(board, values, seed, pct, cached):
    pub,y,new,keep=values
    a=pub.arc
    old=a.bits.astype(float)
    n=len(old)
    k=(n*pct+99)//100
    tie=audit.priority(board,seed,n)
    for method in (*STATIC, *DYNAMIC, "tiny", "apw", *HEAVY):
        if method=="apw" and n>600:
            continue
        extra={}
        native=None
        start=time.perf_counter()
        if method in STATIC:
            key=(method,seed)
            if key not in cached:
                if method in ("avg","var","tau_c","rho"):
                    order=np.lexsort((tie,-cached["metrics"][method]))
                elif method in ("lcmd","maxdist"):
                    order=distance_order(old,tie,method=="lcmd")
                elif method=="lure":
                    order,cached[("probs",seed)]=active_entropy(old,tie,seed)
                else:
                    score={"answers":a.different.sum(1),"old_bits":np.count_nonzero(a.old_diff,axis=1),
                           "uniform":np.zeros(n)}[method]
                    order=np.lexsort((tie,-score))
                cached[key]=order
            ids=cached[key][:k]
            if method=="lure":
                q=cached[("probs",seed)][:k]
                extra["draw_prob"]=q.tolist()
                estimator=LUREEstimator(lambda v, label, weights:(v*weights[:,None]).mean(0))
                native=estimator.estimate(new[ids]*keep[ids,None],None,q,n)
        elif method=="fisher":
            ids=fisher_prefix(old,tie,new,keep,cached["fisher"],k)
        elif method in DYNAMIC:
            ids=obtain(pub,y,new,keep,tie,k,method,5,board=board,seed=seed) if len(a.left) else np.argsort(tie)[:k]
        elif method in ("tiny","apw"):
            ids,w,extra["pad"]=anchors(old,k,seed,tie,method)
            native=w @ (new[ids]*keep[ids,None])
            extra["weights"]=w.tolist()
        elif method in ("bestsample","anneal"):
            ids=emnlp(old,k,seed,method)
            native=(new[ids]*keep[ids,None]).mean(0)
        else:
            cls=MRMRPred_MID_y if method=="mrmr_mid" else MRMRPred_MIQ_y
            with contextlib.redirect_stderr(io.StringIO()):
                obj=cls().fit(old.T,coreset_size=k,seed=seed)
            ids=np.asarray(obj.get_coreset(),int)
            native=np.asarray(obj.predict((new[ids]*keep[ids,None]).T.astype(float))).ravel()
            assert native.shape==(old.shape[1],)
        seconds=time.perf_counter()-start
        assert len(ids)==k
        metrics=assess(pub,y,new,keep,ids,native)
        yield dict(board=board,source=source_tag(board),method=method,budget=pct,paid=k,n=n,
                   systems=old.shape[1],seed=seed,**metrics,elapsed=seconds,ids=ids.tolist(),**extra)

def run_one(board):
    start=time.perf_counter()
    values=load(board)
    x=values[0].arc.bits.astype(float)
    if board in FRESH:
        _,_,keys,meta=mt_data(board.split("-")[-1])
        (OUT/f"{board}-coverage.json").write_text(json.dumps(meta,indent=2))
        with gzip.open(OUT/f"{board}-keys.json.gz","wt") as f:
            json.dump(keys,f)
    cache={"metrics":old_metrics(x),"fisher":fit_items(x)}
    final=OUT/(board+".jsonl.gz")
    pending=final.with_suffix(".partial")
    with gzip.open(pending,"wt",compresslevel=4) as f:
        for seed in SEEDS:
            for pct in BUDGETS:
                for row in strategies(board,values,seed,pct,cache):
                    f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    pending.replace(final)
    print(board,len(x),len(values[0].arc.left),round(time.perf_counter()-start,2),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("block",choices=["qa","core","fresh","all"])
    parser.add_argument("--force",action="store_true")
    parser.add_argument("--part",type=int,default=0)
    parser.add_argument("--parts",type=int,default=1)
    args=parser.parse_args()
    by_group={"qa":[p.stem for p in sorted(QA.glob("*.npz"))],"core":SPECIAL,"fresh":FRESH}
    boards=[b for name,group in by_group.items() if args.block in ("all",name) for b in group]
    with threadpool_limits(1):
        for board in boards[args.part::args.parts]:
            if args.force or not (OUT/(board+".jsonl.gz")).exists():
                run_one(board)

if __name__=="__main__":
    main()
