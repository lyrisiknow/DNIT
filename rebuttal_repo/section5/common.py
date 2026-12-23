from pathlib import Path
import os,sys,csv
base=Path(__file__).resolve().parent
os.chdir(base)
sys.path.insert(0,str(base.parent/'scripts'))
import p0
from p0 import np,nx,torch,ci

def save(name,rows):
    with open('tables/'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def graph(n,i,mu):
    small=n==100
    g=nx.LFR_benchmark_graph(n,2,2,mu,average_degree=5 if small else 15,max_degree=20 if small else 50,min_community=30 if small else 20,max_community=60 if small else 50,max_iters=5000 if small else 100000,seed=42+i)
    c=np.array([min(g.nodes[j]['community']) for j in range(n)])
    e=nx.to_numpy_array(g,nodelist=list(range(n)),dtype=bool)
    np.fill_diagonal(e,False)
    return c,e

def simulate(c,e,i,m):
    n=len(c)
    seeds=np.random.default_rng(9021+i).integers(n,size=m)
    u,v=np.where(np.triu(e,1))
    same=c[u]==c[v]
    p=np.zeros(e.shape)
    p[u,v]=p[v,u]=.075*np.where(same,2.,1.)*np.random.default_rng(10042+i).uniform(2/3,4/3,len(u))
    src,dst=np.where(e)
    prob=p[src,dst]
    rng=np.random.default_rng(31000+i)
    s=np.zeros((m,n),np.uint8)
    for k,row in zip(seeds,s):
        live=rng.random(len(src))<prob
        a,b=src[live],dst[live]
        row[k]=1
        while True:
            hit=b[row[a]>0]
            if row[hit].all():break
            row[hit]=1
    return s,p

def threshold(a,c,beta=1.):
    inner=c[:,None]==c
    outer=~inner
    np.fill_diagonal(inner,False)
    ratio=np.clip(a[inner].mean()/(a[outer].mean()+1e-9),1.,5.)
    pred=np.zeros_like(inner)
    grid=np.linspace(1e-6,.9,2000)
    ts=[]
    for dom,b in [(inner,beta*ratio),(outer,beta)]:
        v=a[dom]
        def err(k):
            return np.sum(1.-v[v>=grid[k]])-b*np.sum(v[v<grid[k]])
        l,r=0,len(grid)
        while l<r:
            mid=(l+r)//2
            if err(mid)>0:l=mid+1
            else:r=mid
        k=min(range(max(0,l-1),min(l+1,len(grid))),key=lambda j:abs(err(j)))
        lower=v[v<grid[k]]
        t=grid[np.searchsorted(grid,lower.max(),side='right') if len(lower) else 0]
        ts.append(float(t))
        pred[dom]=v>=t
    return pred|pred.T,ts
