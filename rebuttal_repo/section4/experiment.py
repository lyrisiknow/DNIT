import os,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,networkx as nx,torch
from multiprocessing import get_context
root=Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0,str(root.parent/'scripts'))
import p0
from p0 import ci
torch.set_num_threads(1)
def mast():
    d=p0.repo/'dataset/mastodon'
    ids,c=np.loadtxt(d/'instance.txt',int).T
    u,v=np.loadtxt(d/'edges.txt',int).T
    assert len(set(ids))==len(ids) and set(ids)==set(u)|set(v) and np.all(ids[:-1]<ids[1:])
    e=np.zeros((len(c),len(c)),bool)
    e[np.searchsorted(ids,u),np.searchsorted(ids,v)]=1
    assert e.sum()==len(u) and not e.diagonal().any()
    return c,e

def simulate(i):
    c,e=mast()
    u,v=np.where(e)
    rng=np.random.default_rng(7400+i)
    prob=np.zeros(e.shape)
    prob[u,v]=rng.uniform(.05,.10,len(u))*np.where(c[u]==c[v],2,1)
    seeds=rng.integers(len(c),size=500)
    s=np.zeros((len(seeds),len(c)),np.uint8)
    for row,k in zip(s,seeds):
        live=rng.random(len(u))<prob[u,v]
        a,b=u[live],v[live]
        row[k]=1
        while True:
            hit=b[row[a]>0]
            if row[hit].all():break
            row[hit]=1
    np.savez_compressed(f'runs/mast_{i}.npz',S=s,C=c,prob=prob,seeds=seeds)
def inputs(scale,i):
    return np.load(f'runs/mast_{i}.npz' if scale=='mast' else f'../section3/runs/{scale}_{i:02}_0/inputs.npz')
def visible(s,c,i,mode):
    x=s.copy()
    if mode.startswith('hide'):
        pos=np.random.default_rng(8400+i).permutation(np.flatnonzero(s))
        x.flat[pos[:round(len(pos)*int(mode[4:])/100)]]=0
    if mode=='instance':x[:,c==i]=0
    return x
def labels(x,c,i,mode):
    if mode=='noise':
        r=np.random.default_rng(9400+i)
        z=c.copy()
        for j in r.choice(len(c),len(c)//10,replace=False):
            z[j]=r.choice(np.setdiff1d(c,[c[j]]))
        return z
    if mode=='detect':
        w=x.T.astype(float)@x
        np.fill_diagonal(w,0)
        z=np.empty_like(c)
        for j,g in enumerate(nx.community.louvain_communities(nx.from_numpy_array(w),seed=10400+i,resolution=1,weight='weight')):
            z[list(g)]=j
        return z
    return c
def work(task):
    scale,i,mode=task
    path=Path(f'runs/{scale}_{i}_{mode}.npz')
    if path.exists():return
    f=inputs(scale,i)
    x=visible(f['S'],f['C'],i,mode)
    x=x[x.any(1)]
    c=labels(x,f['C'],i,mode)
    mask,tau=p0.prune(x)
    torch.manual_seed(21021+i)
    m=ci.LatentSeedInferenceIC(len(c),x,c,.1,.001,mask)
    ci._optimize_stage(m,50,.01,100,1e-5,'stage1',False)
    m.freeze_seeds_and_compute_ipw()
    ci._optimize_stage(m,100,.01,100,1e-5,'stage2',False)
    a=m._get_prob_matrix().detach().numpy()
    assert np.isfinite(a).all() and not a[~mask].any()
    np.savez_compressed(path,A=a,mask=mask,C=c,tau=tau,X=x)
    print(path,x.shape,mask.sum(),flush=True)
modes=['full','hide10','hide20','hide30','instance']
if __name__=='__main__':
    for i in range(3):simulate(i)
    jobs=[('mast',i,m) for i in range(3) for m in modes]+[('small',i,m) for i in range(10) for m in ['full','noise','detect']]
    with get_context('fork').Pool(18) as pool:pool.map(work,jobs,chunksize=1)
