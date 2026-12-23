import sys, ast, math, time, json, resource
from pathlib import Path
import numpy as np
import networkx as nx
import torch
from tqdm import tqdm
D=Path(__file__).resolve().parents[1]
R=D/'results'
repo=D.parent/'DNIT'
sys.path.insert(0,str(repo/'mycode'))
import ComInf as ci
cfg=json.loads((D/'configs/p0.json').read_text())

def functions(path,names):
    path=repo/path
    tree=ast.parse(path.read_text())
    tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names]
    ns=dict(np=np,nx=nx,math=math,gammaln=math.lgamma,tqdm=lambda x:x)
    exec(compile(tree,str(path),'exec'),ns)
    return ns

sim=functions('mycode/process.py',['IC','Neighbour_finder','fast_mi_and_prob'])
def twind(s,fast=True):
    api=functions('baseline/TWIND.py',['run_twind_fast','fast_score','calculate_mi','get_pruning_threshold'])
    if fast:
        # Same 00,01,10,11 accumulation as calculate_mi. Preserve parent order.
        x=s.astype(float)
        counts=x.sum(0)
        joint=x.T@x
        mi=np.zeros_like(joint)
        for a in (0,1):
            for b in (0,1):
                left=counts if a else len(x)-counts
                right=counts if b else len(x)-counts
                both=(joint if b else counts[:,None]-joint) if a else (counts[None,:]-joint if b else len(x)-counts[:,None]-counts[None,:]+joint)
                valid=both>0
                p=both[valid]/len(x)
                mi[valid]+=p*np.log2(p/np.outer(left/len(x),right/len(x))[valid])
        api['calculate_mi']=lambda S,i,j:mi[i,j]
        logfac=[math.lgamma(i+1) for i in range(len(x)+2)]
        def score(S,i,parents):
            states=S[:,parents] @ (1<<np.arange(len(parents)))
            k,idx,inv=np.unique(states,return_inverse=True,return_index=True)
            n1=np.bincount(inv,weights=S[:,i]).astype(int)
            n0=np.bincount(inv)-n1
            return sum((logfac[n0[j]]+logfac[n1[j]]-logfac[n0[j]+n1[j]+1])*np.log2(np.e) for j in np.argsort(idx))
        if fast=='native':
            from native import make_score
            score=make_score(s,logfac)
        api['fast_score']=score
    edges=api['run_twind_fast'](s)
    pred=np.zeros((s.shape[1],)*2,bool)
    for i,j in edges: pred[i,j]=1
    return pred

def prune(s):
    mi=sim['fast_mi_and_prob'](s.T.astype(float))[1]
    mi=(mi+mi.T)/2
    vals=mi[np.triu_indices(len(mi),1)]
    a,b=vals.min(),vals.max()
    tau=0.
    for _ in range(200):
        low=vals<=(a+b)/2
        if low.all() or not low.any(): break
        tau=vals[low].max()
        u,v=vals[low].mean(),vals[~low].mean()
        if a==u and b==v: break
        a,b=u,v
    mask=mi>tau
    np.fill_diagonal(mask,False)
    return mask,tau

def cut(A,P,C):
    same=C[:,None]==C[None,:]
    domains=[P&same,P&~same]
    ratio=np.clip(A[domains[0]].mean()/(A[domains[1]].mean()+1e-9),1,5) if all(d.any() for d in domains) else 1
    grid=np.linspace(1e-6,.9,2000)
    out=np.zeros_like(P)
    ts=[]
    for domain,b in zip(domains,[ratio,1]):
        z=np.sort(A[domain].astype(float))
        if not len(z):
            ts.append(None)
            continue
        sums=np.r_[0,z.cumsum()]
        k=z.searchsorted(grid)
        diff=np.abs(len(z)-k-(sums[-1]-sums[k])-b*sums[k])
        t=grid[np.argmin(diff[::-1])*(-1)-1]
        ts.append(float(t))
        out[domain]=A[domain]>=t
    return out,ts

def rank(y,s):
    y=np.asarray(y,bool)
    if not y.any() or y.all():return None,None
    idx=np.argsort(-s.astype(float))
    ends=np.r_[np.flatnonzero(np.diff(s[idx])),len(y)-1]
    tp=y[idx].cumsum()[ends]
    fp=ends+1-tp
    return float(np.trapezoid(np.r_[0,tp/tp[-1]],np.r_[0,fp/fp[-1]])),float(np.diff(np.r_[0,tp])@(tp/(ends+1))/tp[-1])

def metrics(y,p):
    tp=int((y&p).sum()); fp=int((~y&p).sum()); fn=int((y&~p).sum()); tn=len(y)-tp-fp-fn
    div=lambda a,b:a/b if b else None
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),mcc=div(tp*tn-fp*fn,math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))))

def generate(n,m,gseed,cseed):
    g=nx.LFR_benchmark_graph(n,**{k:cfg[k] for k in ['tau1','tau2','mu','average_degree','min_community','max_community','max_degree']},seed=gseed,max_iters=5000)
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    c=np.array([min(g.nodes[i]['community']) for i in range(n)])
    rng=np.random.default_rng(gseed+10000)
    prob=np.zeros((n,n))
    for i,j in g.edges():
        prob[i,j]=prob[j,i]=rng.uniform(*cfg['intra' if c[i]==c[j] else 'inter'])
    np.random.seed(cseed)
    s=np.zeros((m,n),np.uint8)
    seeds=np.random.randint(n,size=m)
    for i,node in enumerate(seeds):
        active,_=sim['IC'](g,np.array([node]),prob)
        s[i,active]=1
    return c,prob,s,seeds

def run(i, native=False):
    pilot=i<0
    name='pilot' if pilot else f'g{i:02}'
    start=time.perf_counter()
    n,m=(100,100) if pilot else (cfg['n'],cfg['cascades'])
    gs,cs,ms=[cfg[k+'_seed_base']+i for k in ['graph','cascade','model']]
    torch.manual_seed(ms)
    c,prob,s,seeds=generate(n,m,gs,cs)
    print('generated',name,s.mean(),flush=True)
    t=time.perf_counter()
    P,tau=prune(s)
    print('mask',P.sum(),flush=True)
    model,train=ci.fit_network(n,s,c,cfg['gamma'],P,seed_iterations=3 if pilot else cfg['stage1'],iterations=5 if pilot else cfg['stage2'],lr=cfg['lr'],l1_lambda=cfg['l1_lambda'],device='cpu',verbose=False)
    A=model._get_prob_matrix().detach().numpy()
    pred,ts=cut(A,P,c)
    tc=time.perf_counter()-t
    print('trained',name,tc,flush=True)
    t=time.perf_counter()
    tw=twind(s,'native' if native or i>=5 else True)
    tt=time.perf_counter()-t
    if pilot: assert np.array_equal(tw,twind(s,False))
    idx=np.triu_indices(n,1)
    y=prob[idx]>0
    roc,ap=rank(y,np.maximum(A,A.T)[idx])
    rows=[]
    for method,binary,cost in [('ComInf',pred,tc),('TWIND',tw,tt)]:
        rows.append(dict(experiment='pilot' if pilot else 'P0',graph=name,graph_seed=gs,prob_seed=gs+10000,cascade_seed=cs,model_seed=ms,method=method,n=n,m=m,config='configs/p0.json',edges=int(y.sum()),mean_size=float(s.sum(1).mean()),tau=float(tau) if method=='ComInf' else None,seconds=cost,roc_auc=roc if method=='ComInf' else None,ap=ap if method=='ComInf' else None,**metrics(y,(binary|binary.T)[idx]),status='ok'))
    np.savez_compressed(R/(name+'.npz'),S=s,C=c,prob=prob,seeds=seeds,mask=P,A=A,rho=model.seed_responsibilities.numpy(),ComInf=pred,TWIND=tw)
    info=dict(rows=rows,thresholds=ts,train=train,steps=[len(v)-1 for v in model.history.values()],total=time.perf_counter()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (R/(name+'.json')).write_text(json.dumps(info,indent=2))
    print(info,flush=True)
if __name__=='__main__':
    import fcntl
    i=int(sys.argv[1])
    use_native='--native' in sys.argv
    if use_native:
        R=R/'paired'
        R.mkdir(exist_ok=True)
    with (R/f'g{i:02}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if i<0 or not (R/f'g{i:02}.json').exists():run(i,use_native)
