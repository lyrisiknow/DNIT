"""Additional solver variants. Neither is a claim of bitwise baseline replay."""
from data import *
import torch,time
from baselines import info,two_means
torch.set_num_threads(1)
def pind(x,steps=100):
    # Same absolute covariance scores and two classes per target.
    cov=np.abs(np.cov(x,rowvar=False))
    np.fill_diagonal(cov,0)
    mask=np.zeros_like(cov,bool)
    for j,col in enumerate(cov.T):
        mask[:,j]=col>two_means(col)
    m,n=x.shape
    X=torch.from_numpy(x).float()
    active=torch.from_numpy(mask)
    # z=-log(1-x_edge/2) in [0,log(2)]. Direct likelihood on noisy OR.
    z=active*(.1/active.sum(0).clamp_min(1))
    y=z
    rate=1/n
    hist=[]
    for j in range(steps):
        t=X@y
        grad=X.T@(1-X/(-torch.expm1(-t)).clamp_min(1e-10))/m
        f=(t*(1-X)-X*torch.log((-torch.expm1(-t)).clamp_min(1e-10))).sum()/m
        for _ in range(40):
            new=((y-rate*grad).clamp(0,np.log(2.)))*active
            h=X@new
            value=(h*(1-X)-X*torch.log((-torch.expm1(-h)).clamp_min(1e-10))).sum()/m
            delta=new-y
            if value<=f+(grad*delta).sum()+(delta*delta).sum()/(2*rate)+1e-4:break
            rate*=.5
        hist.append(value.item())
        y=(new+(new-z)*(j/(j+3))).clamp(0,np.log(2.))
        z=new
        rate*=1.1
    return (-2*torch.expm1(-z)).numpy(),mask,hist
def dnit(x,steps=100):
    # Unbiased sampled logdet sum, full noninfection term. Uniform independent batches.
    m,n=x.shape
    mi=info(x)*np.log(2)
    v=mi[np.triu_indices(n,1)]
    c=v[v>0].mean()
    for _ in range(300):
        nxt=v[v>c/2].mean()
        if c==nxt:break
        c=nxt
    mask=mi>c/2
    np.fill_diagonal(mask,False)
    neg=torch.tensor(x.T@(1-x),dtype=torch.float32)
    a=torch.nn.Parameter(torch.logit(torch.tensor(np.where(mask,.2,2e-6),dtype=torch.float32)))
    opt=torch.optim.Adam([a],lr=.5)
    active=[torch.from_numpy(np.flatnonzero(r)) for r in x]
    rng=np.random.default_rng(716)
    hist=[]
    # Same sampled indices shared by all settings of a given size.
    b=8 if n<1000 else 2
    for j in range(steps):
        opt.zero_grad()
        q=a.sigmoid()
        ll=(neg*torch.log(1-q+1e-10)).sum()
        for k in rng.integers(m,size=b):
            idx=active[k]
            w=q[idx[:,None],idx]
            lap=torch.diag(w.sum(0))-w
            lap[0,:]=1
            ll=ll+(m/b)*torch.logdet(lap)
        loss=-ll
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        hist.append(loss.item())
    return (a.detach().sigmoid().numpy()*mask),mask,hist
def run(t):
    d=folder(t)
    if not (d/'input.npz').exists():return
    x=np.load(d/'input.npz')['S'].astype(float)
    for name,fn in [('DNIT_sample',dnit),('PIND_proj',pind)]:
        path=d/(name+'.npz')
        if path.exists():continue
        st=time.time()
        a,mask,hist=fn(x)
        assert np.isfinite(a).all()
        np.savez_compressed(path,A=a,mask=mask,loss=hist)
        print(d,name,time.time()-st,hist[0],hist[-1],flush=True)
if __name__=='__main__':
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    with get_context('fork').Pool(int(sys.argv[1])) as pool:
        pool.map(run,[t for t in jobs() if t[0]=='code'],chunksize=1)
