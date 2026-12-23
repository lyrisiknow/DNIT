from data import *
import torch,ast,time,hashlib
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
def load(name):
    p=root.parent.parent/'DNIT/mycode'/name
    tree=ast.parse(p.read_text())
    tree.body=[x for x in tree.body if isinstance(x,ast.ClassDef)]
    ctx=dict(torch=torch,nn=nn,F=F,np=np)
    exec(compile(tree,str(p),'exec'),ctx)
    return ctx['CausalInferenceIC']
models=[load('model1.py'),load('modelc.py')]
def prune(x,c):
    # First return of fast_imi_and_prob
    mat=(x.T@x)/(x.sum(0)[:,None]+1e-12)
    ix=np.triu_indices(len(c),1)
    raw=mat[ix]
    same=c[ix[0]]==c[ix[1]]
    low=[]
    for sel in (same,~same):
        z=raw[sel]
        if not len(z):continue
        v=np.log(np.maximum(z,1e-9))
        a,b=v.min(),v.max()
        while True:
            active=abs(v-b)<abs(v-a)
            u=v[active].mean() if active.any() else b
            if abs(u-b)<1e-7:break
            b=u
        low.append(z[abs(v-u)>=abs(v-a)].max())
    return mat>max(low)
def fit(x,c,mask,ablate,steps=100,gamma=.1):
    n=len(c)
    args=(n,x) if ablate else (n,x,c,gamma)
    model=models[ablate](*args,.001,mask.astype(float))
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=1e-5)
    best=float('inf')
    hist=[]
    for j in range(steps):
        opt.zero_grad()
        loss=model()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        val=loss.item()
        assert np.isfinite(val)
        hist.append(val)
        if val<best-1e-5:
            best=val
            chosen=j
            theta=model.A_param.detach().clone()
        elif j-chosen>=(300 if ablate else 100):break
    with torch.no_grad():
        model.A_param.copy_(theta)
        a=model._get_prob_matrix().numpy()*mask
    return a,hist,chosen+1
def run(t):
    d=folder(t)
    if not (d/'input.npz').exists():return
    f=np.load(d/'input.npz')
    x,c=f['S'].astype(float),f['C']
    items=[('ComInf',c,c,False)]
    zero=np.zeros_like(c)
    if t[2]==(100 if t[1]<1000 else 1000):
        items.append(('Fig5',zero,c,True))
    if 'detected' in f:
        z=f['detected']
        items+=[('Detected',z,z,False),('None',zero,zero,True),('CommonPlant',c,zero,False),('CommonDetect',z,zero,False)]
    cache={}
    for name,label,part,ablate in items:
        path=d/(name+'.npz')
        if path.exists():continue
        start=time.time()
        mask=prune(x,part)
        key=(label.tobytes(),mask.tobytes(),ablate)
        if key in cache:
            os.link(cache[key],path)
            continue
        a,hist,chosen=fit(x,label,mask,ablate)
        np.savez_compressed(d/f'train_{os.getpid()}.tmp.npz',A=a,mask=mask,loss=hist,chosen=chosen)
        (d/f'train_{os.getpid()}.tmp.npz').rename(path)
        cache[key]=path
        print(d,name,mask.mean(),len(hist),chosen,time.time()-start,flush=True)
if __name__=='__main__':
    # Initialize optimizer imports once before CPU workers fork.
    torch.optim.AdamW([nn.Parameter(torch.zeros(1))])
    with get_context('fork').Pool(int(sys.argv[1])) as pool:
        tasks=list(jobs())
        for batch in [tasks[:50],tasks[50:]]:
            pool.map(run,batch,chunksize=1)
