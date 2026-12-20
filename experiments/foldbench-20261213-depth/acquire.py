"""Small old-score-only AEA transfer replay on all 57 MMLU panels."""
from pathlib import Path
import os, sys, time, gzip, hashlib, csv, json, warnings
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS',
          'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k] = '1'
R = Path(__file__).resolve().parent
PREV = R.parent / 'foldbench-20261212-comparison'
sys.path.insert(0,str(PREV))
import compare as c
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import sklearn
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SEEDS, BUDGETS = tuple(c.SEEDS), tuple(c.BUDGETS)
NP_STEPS, EPISODES, EPOCHS = 342, 114, 3
TRAIN_SEED = 20261213
GAMMA, LAMBDA, CLIP = .99, .95, .2
METHODS = ('uniform','cluster_score','uncertainty','aea_ppo','pack_width')


def public():
    data = {}
    names = None
    for path in sorted(c.QA.glob('mmlu-*.npz')):
        with np.load(path) as d:
            if names is None:
                names = d['names']
            assert np.array_equal(d['names'],names)
            data[path.stem] = torch.tensor(d['old'].T,dtype=torch.float32)
    assert len(data)==57 and len(names)==14 and sum(t.shape[1] for t in data.values())==5559
    return data


def features(old):
    # For each target trajectory, mask the target's own coordinate, even when
    # training on historical scores. Its unobserved training labels are hidden.
    m,n = old.shape
    x = old.T[None].expand(m,n,m).clone()
    x[torch.arange(m),:,torch.arange(m)] = -1.
    return x


class Process(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.x = nn.Sequential(nn.Linear(m,16),nn.Tanh())
        self.y = nn.Embedding(2,16)
        self.enc = nn.Sequential(nn.Linear(32,32),nn.Tanh())
        self.params = nn.Linear(32,32)
        self.dec = nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
        # Fixed antithetic draws for lower-noise training rewards and test ties.
        z = torch.randn(2,16)
        self.register_buffer('draws',torch.cat((z,-z)))
    def context(self,h,y,seen):
        t = self.enc(torch.cat((h,self.y(y.long())),dim=-1))
        ctx = (t*seen[:,:,None]).sum(1)/seen.sum(1,keepdim=True).clamp(min=1)
        mu,log = self.params(ctx).chunk(2,-1)
        return ctx,mu,log.clamp(-4,2)
    def logits(self,h,ctx,z):
        ctxz = torch.cat((ctx,z),dim=-1)[:,None,:].expand(-1,h.shape[1],-1)
        return self.dec(torch.cat((h,ctxz),dim=-1)).squeeze(-1)
    def loss(self,x,y):
        seen = torch.rand_like(y)<(.9*torch.rand(len(y),1))
        h = self.x(x)
        ctx,mu,log = self.context(h,y*seen,seen)
        _,post,stdlog = self.context(h,y,torch.ones_like(seen))
        z = post+stdlog.exp()*torch.randn_like(post)
        logits = self.logits(h,ctx,z)
        nll = (F.binary_cross_entropy_with_logits(logits,y,reduction='none')*(~seen)).sum(1)
        kl = .5*((2*(stdlog-log)).exp() + (post-mu).square()*(-2*log).exp()
                 + 2*(log-stdlog)-1).sum(1)
        return ((nll+kl)/(~seen).sum(1).clamp(min=1)).mean()
    @torch.no_grad()
    def predict(self,h,paid,seen):
        # The only score argument is the already observed, zero-filled table.
        ctx,mu,log = self.context(h,paid,seen)
        z = mu[None]+log.exp()[None]*self.draws[:,None]
        data = torch.cat((ctx[None].expand(len(z),-1,-1),z),dim=-1)
        # Factoring the first linear layer gives the same output for all draws.
        fc = self.dec[0]
        a = F.linear(h,fc.weight[:,:16],fc.bias)
        b = F.linear(data,fc.weight[:,16:])
        prob = self.dec[2]((a[None]+b[:,:,None]).tanh()).squeeze(-1).sigmoid().mean(0)
        return torch.stack((prob,prob*(1-prob)),dim=-1)


class Policy(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.x = nn.Sequential(nn.Linear(m,16),nn.Tanh())
        self.y = nn.Embedding(3,16)
        self.aux = nn.Linear(2,16)
        self.set_layer = nn.Sequential(nn.Linear(32,32),nn.Tanh())
        self.actor = nn.Linear(32,16)
        self.critic = nn.Linear(32,1)
    def forward(self,x,state,info):
        # The special value 2 denotes an unobserved item.
        h = self.x(x)
        y = self.y(state)+self.aux(info)
        pooled = self.set_layer(torch.cat((h,y),dim=-1)).mean(1)
        logits = (h*self.actor(pooled)[:,None]).sum(2)
        return logits.masked_fill(state!=2,-1e9), self.critic(pooled).squeeze(-1)


class Adam:
    # Pure tensor implementation, no optimiser compilation or disk cache.
    def __init__(self,params,lr):
        self.params = list(params)
        self.state = [(torch.zeros_like(t),torch.zeros_like(t)) for t in self.params]
        self.lr,self.t = lr,0

    def zero_grad(self,set_to_none=True):
        for t in self.params:
            t.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p,(m,v) in zip(self.params,self.state):
            m.mul_(.9).add_(p.grad,alpha=.1)
            v.mul_(.999).addcmul_(p.grad,p.grad,value=.001)
            den = v.sqrt().div_((1-.999**self.t)**.5).add_(1e-8)
            p.addcdiv_(m,den,value=-self.lr/(1-.9**self.t))


def take_step(net,opt,loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()


def error(info,old,seen):
    # Expected squared error for a Bernoulli draw, conditional on the latent MC draws.
    return (((1-2*old)*info[:,:,0]+old)*(~seen)).sum(1)/(~seen).sum(1)


@torch.no_grad()
def trajectory(np_model,policy,old,k):
    x = features(old)
    h = np_model.x(x)
    seen = torch.zeros_like(old,dtype=torch.bool)
    info = np_model.predict(h,old*seen,seen)
    previous = initial = error(info,old,seen)
    memory = []
    for _ in range(k):
        state = torch.where(seen,old,2.).long()
        logits,value = policy(x,state,info)
        act = torch.multinomial(logits.softmax(1),1)
        lp = logits.log_softmax(1).gather(1,act).squeeze(1)
        seen.scatter_(1,act,True)
        aux = np_model.predict(h,old*seen,seen)
        current = error(aux,old,seen)
        memory.append((state,info,act,lp,value,previous-current))
        previous,info = current,aux
    state,info,act,lp,val,reward = [torch.stack(a) for a in zip(*memory)]
    assert torch.allclose(reward.sum(0),initial-current,atol=1e-6)
    adv = torch.zeros_like(val)
    last,following = 0.,0.
    for i in reversed(range(k)):
        last = reward[i]+GAMMA*following-val[i]+GAMMA*LAMBDA*last
        adv[i] = last
        following = val[i]
    target = adv+val
    adv = (adv-adv.mean())/(adv.std()+1e-8)
    return (x,state,info,act,lp,target,adv),float(initial.mean()),float(current.mean())


def train(data,seed,np_steps=NP_STEPS,episodes=EPISODES):
    torch.manual_seed(TRAIN_SEED+seed)
    rng = np.random.default_rng(TRAIN_SEED+seed)
    boards = list(data)
    np_model = Process(14)
    logs = []
    opt = Adam(np_model.parameters(),lr=.003)
    for i in range(np_steps):
        if i%len(boards)==0:
            rng.shuffle(boards)
        name = boards[i%len(boards)]
        old = data[name]
        loss = np_model.loss(features(old),old)
        take_step(np_model,opt,loss)
        logs.append((seed,'np',i,name,0,float(loss.detach()),None,None))
    np_model.eval().requires_grad_(False)
    policy = Policy(14)
    opt = Adam(policy.parameters(),lr=.002)
    for i in range(episodes):
        if i%len(boards)==0:
            rng.shuffle(boards)
        name = boards[i%len(boards)]
        old = data[name]
        k = (old.shape[1]*int(rng.choice(BUDGETS))+99)//100
        batch,start,end = trajectory(np_model,policy,old,k)
        x,state,info,act,lp,ret,adv = batch
        for _ in range(EPOCHS):
            for sl in torch.randperm(k).split(16):
                length = len(sl)
                obs = x[None].expand(length,-1,-1,-1).flatten(0,1)
                scores,value = policy(obs,state[sl].flatten(0,1),info[sl].flatten(0,1))
                newlp = scores.log_softmax(1).gather(1,act[sl].flatten(0,1)).squeeze(1)
                ratio = (newlp-lp[sl].flatten()).exp()
                a = adv[sl].flatten()
                clip = torch.minimum(a*ratio, a*ratio.clamp(1-CLIP,1+CLIP))
                loss = -clip.mean()+.5*(value-ret[sl].flatten()).square().mean()
                take_step(policy,opt,loss)
        logs.append((seed,'ppo',i,name,k,float(loss.detach()),start,end))
    return np_model,policy.eval().requires_grad_(False),logs


@torch.no_grad()
def rollout(np_model,policy,old,tie,buy,mode,limit):
    m,n = old.shape
    x = features(old)
    h = np_model.x(x)
    seen = torch.zeros_like(old,dtype=torch.bool)
    paid = torch.zeros_like(old)
    order = []
    for _ in range(limit):
        info = np_model.predict(h,paid,seen)
        if mode=='aea_ppo':
            state = torch.where(seen,paid,2.).long()
            logits,_ = policy(x,state,info)
            scores = logits.softmax(1).mean(0)
        else:
            assert mode=='uncertainty'
            scores = info[:,:,1].mean(0)
        scores = scores.masked_fill(seen[0],-float('inf'))
        best = torch.where(scores==scores.max())[0].numpy()
        i = int(best[tie[best].argmin()])
        assert not seen[0,i]
        order.append(i)
        seen[:,i] = True
        paid[:,i] = buy(i)
    return np.asarray(order)


@torch.no_grad()
def estimate(np_model,old,ids,paid):
    seen = torch.zeros_like(old,dtype=torch.bool)
    seen[:,ids] = True
    table = torch.zeros_like(old)
    table[:,ids] = torch.as_tensor(paid.T,dtype=table.dtype)
    info = np_model.predict(np_model.x(features(old)),table,seen)
    return torch.where(seen,table,info[:,:,0]).double().mean(1).numpy()


def run_board(board,old,np_model,policy,seed,book):
    v = c.load(board)
    pub,y,new,keep = v
    m,n = old.shape
    assert np.array_equal(old.numpy().T,pub.arc.bits)
    tie = c.audit.priority(board,seed,n)
    long = (n*max(BUDGETS)+99)//100
    dynamic = {}
    for method in ('aea_ppo','uncertainty'):
        purchases = []
        def buy(i):
            assert i not in purchases
            purchases.append(i)
            return torch.tensor(new[i]*keep[i],dtype=old.dtype)
        order = rollout(np_model,policy,old,tie,buy,method,long)
        assert purchases==order.tolist()
        dynamic[method] = order
    for pct in BUDGETS:
        k = (n*pct+99)//100
        for method in METHODS:
            pad = 0
            if method in dynamic:
                # An online prefix is frozen before subsequent outcomes. The predictor
                # is rebuilt from scratch using only the requested prefix below.
                ids = dynamic[method][:k]
            elif method=='cluster_score':
                ids,_,pad = c.anchors(old.T.contiguous().numpy().astype(float),k,seed,tie,'tiny')
                assert ids.tolist()==book[board,seed,pct,'tiny']['ids']
            else:
                ids = np.asarray(book[board,seed,pct,method]['ids'])
            assert len(ids)==k==len(set(ids))
            native = estimate(np_model,old,ids,new[ids]*keep[ids,None])
            metrics = c.assess(*v,ids,native)
            if method not in dynamic:
                ref = book[board,seed,pct,'tiny' if method=='cluster_score' else method]
                assert all(metrics[key]==ref[key] for key in ('yes','flips','eligible','decided'))
            # Independent verification by charging only the chosen rows.
            rest = np.ones(n,bool)
            rest[ids] = False
            actual = y[ids].sum(0)
            pos = actual+pub.arc.lo[rest].sum(0)>0
            neg = actual+pub.arc.hi[rest].sum(0)<=0
            assert np.count_nonzero(pos)==metrics['yes']
            assert np.count_nonzero(pos|neg)==metrics['decided']
            yield dict(board=board,source='mmlu',method=method,seed=seed,budget=pct,n=n,paid=k,
                       systems=m,pad=pad,**metrics,ids=ids.tolist(),predictions=native.tolist())


def summary(rows):
    for pct in BUDGETS:
        for method in METHODS:
            rr = [r for r in rows if r['budget']==pct and r['method']==method]
            def reduce(key):
                return sum(r[key] for r in rr if r['seed']==0)
            def avg(key):
                values = [r[key] for r in rr if r[key] is not None]
                return float(np.mean(values)) if values else None
            yes = [sum(r['yes'] for r in rr if r['seed']==s) for s in SEEDS]
            yield dict(source='mmlu',method=method,budget=pct,boards=len(rr)//len(SEEDS),
                 n=reduce('n'),paid=reduce('paid'),eligible=reduce('eligible'),flips=reduce('flips'),
                 yes=float(np.mean(yes)),yes_s0=yes[0],yes_s1=yes[1],yes_s2=yes[2],
                 decided=sum(r['decided'] for r in rr)/len(SEEDS),
                 native_mae=avg('native_mae'),native_tau=avg('native_tau'),
                 avg_mae=avg('mae'),avg_tau=avg('tau'),pad_total=sum(r['pad'] for r in rr)/len(SEEDS))


def table(name,rows):
    with (R/name).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    start = time.monotonic()
    data = public()
    logs,states,results = [],{},[]
    models = {}
    for seed in SEEDS:
        np_model,policy,out = train(data,seed)
        logs.extend(out)
        for kind,net in [('process',np_model),('policy',policy)]:
            for key,value in net.state_dict().items():
                states[f's{seed}_{kind}.{key}'] = value.detach().numpy()
        models[seed] = np_model,policy
        print('trained',seed,round(time.monotonic()-start,2),flush=True)
    # No routes, labels or hidden retention flags were read in training.
    route = R/'routes.jsonl.gz'
    book = {}
    for r in map(json.loads,gzip.open(route)):
        if r['board'] in data and r['method'] in ('uniform','pack_width','tiny'):
            book[r['board'],r['seed'],r['budget'],r['method']] = r
    assert len(book)==len(data)*len(SEEDS)*len(BUDGETS)*3
    for seed in SEEDS:
        np_model,policy = models[seed]
        for board,old in data.items():
            results.extend(run_board(board,old,np_model,policy,seed,book))
        print('replayed',seed,len(results),round(time.monotonic()-start,2),flush=True)
    assert len(results)==57*len(METHODS)*len(BUDGETS)*len(SEEDS)
    assert len({(r['board'],r['method'],r['seed'],r['budget']) for r in results})==len(results)
    metrics = list(summary(results))
    names = ('seed','stage','update','board','horizon','loss_last_minibatch','start_error','end_error')
    table('acquire_train.csv',[dict(zip(names,r)) for r in logs])
    table('acquire.csv',[{k:v for k,v in r.items() if k not in ('ids','predictions')} for r in results])
    table('acquire_summary.csv',metrics)
    np.savez_compressed(R/'acquire_weights.npz',**states)
    with (R/'acquire.jsonl.gz').open('wb') as fp,gzip.GzipFile(fileobj=fp,mode='wb',mtime=0) as f:
        for r in results:
            f.write((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode())
    inputs = [Path(__file__),route,PREV/'compare.py',c.QA.parent/'literature/acquire2025.pdf',
              c.FRONT/'common.py',Path(c.oldrun.__file__),Path(c.audit.__file__)]
    inputs.extend(c.QA.glob('mmlu-*.npz'))
    products = [R/f'acquire{x}' for x in ('.csv','_summary.csv','_train.csv','.jsonl.gz','_weights.npz')]
    meta = dict(seeds=SEEDS,budgets=BUDGETS,train_seed_offset=TRAIN_SEED,
                np_steps=NP_STEPS,ppo_rollouts=EPISODES,ppo_epochs=EPOCHS,ppo_gamma=GAMMA,
                gae_lambda=LAMBDA,ppo_clip=CLIP,elapsed=time.monotonic()-start,
                boards=len(data),schedules=len(results),pair_checks=sum(r['eligible'] for r in results),
                errors=0,device='cpu',threads=torch.get_num_threads(),torch=torch.__version__,
                sklearn=sklearn.__version__,numpy=np.__version__,python=sys.version,
                inputs={str(p.relative_to(R.parent)):sha(p) for p in inputs},
                outputs={p.name:sha(p) for p in products})
    (R/'acquire_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    for r in metrics:
        if r['budget']==50:
            print(r['method'],r['yes'],r['decided'],r['native_mae'],r['avg_mae'])


if __name__=='__main__':
    with c.threadpool_limits(1):
        main()
