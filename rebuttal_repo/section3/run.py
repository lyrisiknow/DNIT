import json,sys,time,copy,resource
from pathlib import Path
import numpy as np
import torch
import networkx as nx
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'scripts'))
import p0
from p0 import ci
design=json.loads((base/'design.json').read_text())

def simulate(scale,i,ratio):
    n,m=design['scales'][scale]
    if scale=='medium':
        with np.load(p0.R/'paired'/f'g{i:02}.npz') as f:
            c=f['C']
            edges=f['prob']>0
            seeds=f['seeds']
    else:
        graph=nx.LFR_benchmark_graph(n,2,2,.1,average_degree=5,max_degree=20,min_community=30,max_community=60,seed=42+i,max_iters=5000)
        c=np.array([min(graph.nodes[j]['community']) for j in range(n)])
        edges=nx.to_numpy_array(graph,nodelist=list(range(n)))>0
        np.fill_diagonal(edges,False)
        seeds=np.random.default_rng(9021+i).integers(n,size=m)
    u,v=np.where(np.triu(edges,1))
    inner=c[u]==c[v]
    share=inner.mean()
    outer=(.075*(1+share))/(1+share*(ratio-1))
    probs=outer*np.where(inner,ratio,1)*np.random.default_rng(10042+i).uniform(2/3,4/3,len(u))
    assert probs.min()>0 and probs.max()<1
    prob=np.zeros((n,n))
    prob[u,v]=prob[v,u]=probs
    src,dst=np.where(edges)
    rng=np.random.default_rng(31000+i)
    s=np.zeros((m,n),np.uint8)
    for k,seed in enumerate(seeds):
        live=rng.random(len(src))<prob[src,dst]
        x,y=src[live],dst[live]
        active=s[k]
        active[seed]=1
        while True:
            hit=y[active[x].astype(bool)]
            if active[hit].all():break
            active[hit]=1
    return c,prob,s,seeds

def run(scale,i,r):
    ratio=design['ratios'][r]
    folder=base/'runs'/f'{scale}_{i:02}_{r}'
    folder.mkdir(exist_ok=True)
    if (folder/'done.json').exists():return
    start=time.monotonic()
    c,prob,s,seeds=simulate(scale,i,ratio)
    m,n=s.shape
    torch.manual_seed(21021+i)
    mask,tau=p0.prune(s)
    np.savez_compressed(folder/'inputs.npz',S=s,C=c,prob=prob,seeds=seeds,mask=mask)
    print('generated',s.shape,s.mean(),mask.sum(),flush=True)
    results={}
    def train(model,stage,steps):
        ci._optimize_stage(model,steps,design['lr'],100,1e-5,stage,False)
    def fresh(labels,gamma):
        return ci.LatentSeedInferenceIC(n,s,labels,gamma,design['lambda'],mask)
    initial=fresh([None]*n,0.)
    train(initial,'stage1',design['stage1'])
    initial.freeze_seeds_and_compute_ipw()
    rho=initial.seed_responsibilities.numpy()
    random=np.random.default_rng(41000+i).random(s.shape)*s
    def hits(scores):
        order=np.argsort(-scores,axis=1,kind='stable')[:,:5]
        return [float((order[:,:k]==seeds[:,None]).any(1).mean()) for k in [1,5]]
    results['hits']={'ComInf':hits(rho),'Random':hits(random),'Oracle':[1.,1.]}
    np.savez_compressed(folder/'stage1.npz',rho=rho,random=random.argmax(1),theta=initial.A_param.detach().numpy())
    results['stage1']=initial.history['stage1']
    for key in ['ComInf','NoReg','Random','Oracle']:
        t=time.monotonic()
        model=fresh([None]*n,0.) if key=='NoReg' else fresh(c,design['gamma'])
        model.A_param.data.copy_(initial.A_param.detach())
        if key in ('Oracle','Random'):
            chosen=seeds if key=='Oracle' else random.argmax(1)
            model.seed_responsibilities[torch.arange(m),torch.as_tensor(chosen).long()]=1.
            model.update_seed_responsibilities=lambda: model.seed_responsibilities
        model.freeze_seeds_and_compute_ipw()
        if key in ('ComInf','NoReg'):assert torch.equal(model.seed_responsibilities,initial.seed_responsibilities)
        train(model,'stage2',design['stage2'])
        a=model._get_prob_matrix().detach().numpy()
        np.savez_compressed(folder/(key+'.npz'),A=a)
        results[key]=dict(seconds=time.monotonic()-t,loss=model.history['stage2'])
        print(key,results[key]['seconds'],flush=True)
    results['total']=time.monotonic()-start
    results['peak_MiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    (folder/'done.json').write_text(json.dumps(results))
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2])//4,int(sys.argv[2])%4)
