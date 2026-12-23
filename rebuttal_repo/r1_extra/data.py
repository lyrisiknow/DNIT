import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,networkx as nx
from pathlib import Path
from multiprocessing import get_context
root=Path(__file__).resolve().parent
os.chdir(root)
def jobs():
    for case in ['code','two','equal']:
        for i in range(10):
            for m in ([1500,1000,2000] if case=='code' else [1000]):
                yield case,1000,m,i
    for n in (100,150,200,250,300,1000,1500,2000,2500,3000):
        for m in ([50,100,150,200,250] if n==100 else [500,2500] if n==1000 else [100 if n<1000 else 1000]):
            for i in range(5):yield 'code',n,m,i
def folder(t):return Path('runs')/'_'.join(map(str,t))
def simulate(t):
    case,n,m,i=t
    d=folder(t)
    d.mkdir(exist_ok=True)
    if (d/'input.npz').exists():return
    f=np.load(f'../section4/runs/lfr_{n}.npz')
    c,e=f['C'],f['A']
    u,v=np.where(np.triu(e,1))
    same=c[u]==c[v]
    sizes=np.bincount(c)[c]
    z=np.random.RandomState(2023).uniform(size=len(u))
    if case=='code':
        # Include self-loops in the RNG stream of the repository generator.
        g=nx.LFR_benchmark_graph(n,2,2,.1,average_degree=10 if n<1000 else 15,max_degree=30 if n<1000 else 50,min_community=30 if n<1000 else 20,max_community=60 if n<1000 else 50,seed=42,max_iters=100000)
        edges=np.asarray(list(g.edges()))
        w=np.random.RandomState(2023).uniform(size=len(edges))
        a,b=edges.T
        p=np.zeros((n,n))
        p[a,b]=p[b,a]=np.minimum(.4,np.where(c[a]==c[b],.05+.05*w,(.005+.015*w)*np.log1p(sizes[a])*np.log1p(sizes[b])))
        np.fill_diagonal(p,0)
        assert np.array_equal(p>0,e)
    else:
        p=np.zeros((n,n))
        p[u,v]=p[v,u]=(.5+.5*z)*(np.where(same,.2,.1) if case=='two' else .1*(1+same.mean()))
    a,b=np.where(e)
    prob=p[a,b]
    seed=1000000*n+100*m+i
    rng=np.random.default_rng(seed)
    x=np.zeros((m,n),np.uint8)
    seeds=[]
    attempted=0
    while len(seeds)<m:
        k=rng.integers(n)
        live=rng.random(len(a))<prob
        source,target=a[live],b[live]
        row=x[len(seeds)]
        row[k]=1
        while True:
            hit=target[row[source]>0]
            if row[hit].all():break
            row[hit]=1
        attempted+=1
        if case=='code' and row.sum()<3:row.fill(0)
        else:seeds.append(k)
    kw={}
    if m==1000 and n>=1000:
        joint=x.T.astype(float)@x
        np.fill_diagonal(joint,0)
        g=nx.from_numpy_array(joint)
        detected=np.empty_like(c)
        for j,part in enumerate(nx.community.louvain_communities(g,weight='weight',resolution=1,seed=500+i)):
            detected[list(part)]=j
        kw['detected']=detected
    np.savez_compressed(d/'tmp.npz',S=x,C=c,prob=p,seeds=seeds,attempted=attempted,rng=seed,**kw)
    (d/'tmp.npz').rename(d/'input.npz')
    print(t,attempted,x.mean(),flush=True)
if __name__=='__main__':
    with get_context('fork').Pool(10) as pool:pool.map(simulate,list(jobs()),chunksize=1)
