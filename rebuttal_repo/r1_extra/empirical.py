from data import *
import score,stats,train,baselines,variants
from functools import lru_cache
def datasets():
    for case,n,step in [('workplace',92,50),('email',1005,500),('mastodon',1340,500)]:
        for i in range(5):
            for j in [3,1,2,4,5]:yield case,n,step*j,i
@lru_cache(maxsize=3)
def load(case):
    base=root.parents[1]/'DNIT/dataset'
    a,b,cols={'workplace':('contact_in_workplace/department.txt','contact_in_workplace/tij_InVS.dat',(1,2)),'email':('email-Eu-core/email-Eu-core-department-labels.txt','email-Eu-core/email-Eu-core.txt',(0,1)),'mastodon':('mastodon/instance.txt','mastodon/edges.txt',(0,1))}[case]
    pairs=np.loadtxt(base/a,dtype=str)
    order=np.argsort(pairs[:,0].astype(int))
    ids=pairs[order,0].astype(int)
    c=np.unique(pairs[order,1],return_inverse=True)[1]
    u,v=np.loadtxt(base/b,dtype=int,usecols=cols).T
    assert not (set(u)|set(v))-set(ids)
    u=np.searchsorted(ids,u)
    v=np.searchsorted(ids,v)
    n=len(c)
    e=np.zeros((n,n),bool)
    e[u,v]=1
    if case=='workplace':e=e|e.T
    np.fill_diagonal(e,False)
    a,b=np.where(np.triu(e|e.T,1))
    sizes=np.bincount(c)[c]
    z=np.random.RandomState(2023).uniform(size=len(a))
    cross=.01+.04*z if case=='email' else (.005+.015*z)*np.log1p(sizes[a])*np.log1p(sizes[b])
    p=np.zeros((n,n))
    p[a,b]=p[b,a]=np.minimum(.4,np.where(c[a]==c[b],.05+.05*z,cross))
    return ids,c,p*e
def gen(t):
    case,n,m,i=t
    d=folder(t);d.mkdir(exist_ok=True)
    ids,c,p=load(case)
    assert n==len(c)
    if (d/'input.npz').exists():return
    u,v=np.where(p>0)
    prob=p[u,v]
    seed=1000000*n+100*m+i
    rng=np.random.default_rng(seed)
    x=np.zeros((m,n),np.uint8)
    accepted=[]
    attempts=0
    while len(accepted)<m:
        k=rng.integers(n)
        live=rng.random(len(u))<prob
        a,b=u[live],v[live]
        row=x[len(accepted)]
        row[k]=1
        while True:
            hit=b[row[a]>0]
            if row[hit].all():break
            row[hit]=1
        attempts+=1
        if row.sum()<3:row.fill(0)
        else:accepted.append(k)
    np.savez_compressed(d/'input.npz',S=x,C=c,prob=np.maximum(p,p.T),directed=p,seeds=accepted,attempted=attempts,rng=seed,ids=ids)
def run(t):
    case,n,m,i=t
    d=folder(t)
    gen(t)
    f=np.load(d/'input.npz')
    x=f['S'].astype(float)
    c=f['C']
    if not (d/'ComInf.npz').exists():
        if case=='workplace':mask=train.prune(x,c)
        else:
            mat=(x.T@x)/(x.sum(0)[:,None]+1e-12)
            v=mat[np.triu_indices(n,1)]
            v=v[v>0]
            b=v.max()
            for _ in range(500):
                active=abs(v-b)<abs(v)
                u=v[active].mean()
                if abs(u-b)<1e-7:break
                b=u
            mask=mat>(v[~active].max() if (~active).any() else 0)
        z,h,j=train.fit(x,c,mask,False,gamma=.01 if case=='mastodon' else .05)
        np.savez_compressed(d/'ComInf.npz',A=z,mask=mask,loss=h,chosen=j)
    baselines.run(t)
    score.work(t)
    print('done',d,flush=True)
if __name__=='__main__':
    train.torch.optim.AdamW([train.nn.Parameter(train.torch.zeros(1))])
    with get_context('fork').Pool(4) as pool:
        for case in ['workplace','email','mastodon']:
            group=[t for t in datasets() if t[0]==case]
            pool.map(run,group,chunksize=1)
            print('finished',case,flush=True)
