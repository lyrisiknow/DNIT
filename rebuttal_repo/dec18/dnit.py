"""DNIT full-batch implementation with bounded memory. No cascade subsampling."""
from train import root,base,sys,torch,np,digest,save,time
import ast
from torch import nn
def extract(path,names):
    code=ast.parse(path.read_text())
    code.body=[f for f in code.body if getattr(f,'name',None) in names]
    exec(compile(code,str(path),'exec'),globals())
src=root.parent/'DNIT/code'
extract(src/'inverse_sigmod.py',{'torch_solver'})
extract(src/'utils.py',{'calculate_MI','modified_kmeans','not_infected_matrix'})
def prune(x):
    m,n=x.shape
    counts=x.sum(0)
    joint=x.T@x
    mi=np.zeros((n,n))
    for a,b in [(1,1),(1,0),(0,1),(0,0)]:
        f=joint if a==b==1 else (m-counts[:,None]-counts+joint if a==b else
           (counts[:,None] if a else counts)-joint)
        p=f/m
        den=np.outer((counts if a else m-counts)/m,(counts if b else m-counts)/m)
        valid=f>0
        mi[valid]+=p[valid]*np.log(p[valid]/den[valid])
    u,v=np.triu_indices(n,1)
    z=mi[u,v]
    high=z>0
    for _ in range(500):
        c=z[high].mean()
        new=z>abs(z-c)
        if np.array_equal(high,new):break
        high=new
    else:raise RuntimeError('MI clustering failed')
    edges=np.zeros_like(mi)
    edges[u,v]=z>z[~high].max()
    return edges+edges.T
def make(x):
    mask=prune(x)
    neg=x.T@(1-x)
    np.fill_diagonal(neg,0.)
    model=torch_solver(len(mask),x,neg,mask.copy())
    assert model.A.dtype==torch.float64
    return model,mask
def gradient(model,active):
    # Same total loss as torch_solver.forward. Sum gradients before the single Adam update.
    q=model.diag_zero(model.A.sigmoid())
    loss=-(model.non_infected*torch.log(1-q+1e-10)).sum()
    loss.backward()
    neg=loss.item()
    raw=model.A.detach().sigmoid()
    grad=torch.zeros_like(raw)
    total=0.
    for idx in active:
        if len(idx)==1:continue
        sub=raw[idx[:,None],idx]
        sub.fill_diagonal_(0.)
        lap=-sub
        lap.diagonal().copy_(sub.sum(0))
        lap[0]=1.
        lu,piv=torch.linalg.lu_factor(lap)
        signs=(lu.diagonal()<0).sum()+(piv!=torch.arange(1,len(idx)+1)).sum()
        assert signs.item()%2==0
        total+=torch.log(lu.diagonal().abs()).sum().item()
        # d logdet / d Laplacian = inverse transpose; row zero was overwritten.
        g=torch.linalg.lu_solve(lu,piv,torch.eye(len(idx),dtype=raw.dtype)).T
        g[0]=0.
        v=g-g.diagonal()[None,:]
        grad[idx[:,None],idx]+=v
    model.A.grad.add_(grad*raw*(1-raw))
    return neg-total
def verify():
    x=(np.random.default_rng(72).random((60,20))<.4).astype(float)
    x[:,0]=1.
    model,mask=make(x)
    mi,_=calculate_MI(x.T)
    _,low=modified_kmeans(mi)
    np.testing.assert_array_equal(mi>max(low.values()),mask)
    np.testing.assert_array_equal(model.non_infected.numpy(),not_infected_matrix(x))
    for _ in range(3):
        model.zero_grad()
        ref=model()
        ref.backward()
        expected=model.A.grad.clone()
        model.zero_grad()
        val=gradient(model,[torch.from_numpy(np.flatnonzero(z)) for z in x])
        torch.testing.assert_close(model.A.grad,expected,rtol=1e-7,atol=1e-9)
        np.testing.assert_allclose(val,ref.item(),rtol=1e-10)
        print('direct check',ref.item(),val,float((expected-model.A.grad).abs().max()))
        model.A.data.add_(.01*model.A.grad)
def run(i,limit=10000):
    folder=base/'runs'/f'dnit_{i}'
    folder.mkdir(exist_ok=True)
    path=root/f'section3/runs/medium_{i:02}_0/inputs.npz'
    sha=digest(path)
    dest=folder/'scores.npz'
    if dest.exists():return
    x=np.load(path)['S'].astype(float)
    active=[torch.from_numpy(np.flatnonzero(row)) for row in x]
    model,mask=make(x)
    opt=torch.optim.Adam(model.parameters(),lr=.5)
    hist=[]
    best,stale=float('inf'),0
    ck=folder/'state.pt'
    if ck.exists():
        state=torch.load(ck,weights_only=True,map_location='cpu')
        assert state['sha']==sha
        hist,best,stale=state['hist'],state['best'],state['stale']
        model.A.data.copy_(state['current'])
        opt.load_state_dict(state['opt'])
    for step in range(len(hist)+1,limit+1):
        t=time.monotonic()
        opt.zero_grad()
        value=gradient(model,active)
        assert np.isfinite(value) and torch.isfinite(model.A.grad).all()
        opt.step()
        hist.append(value)
        if value<best-1e-4:best,stale=value,0
        else:stale+=1
        print(i,step,value,stale,time.monotonic()-t,flush=True)
        if stale>=10 or step==10000:break
        torch.save(dict(sha=sha,hist=hist,best=best,stale=stale,current=model.A.detach(),opt=opt.state_dict()),folder/'next.pt')
        (folder/'next.pt').replace(ck)
    if len(hist)<10000 and stale<10:return
    a=model.diag_zero(model.A.detach().sigmoid()).numpy()*mask
    a[a<=1e-5]=0.
    save(dest,A=a,mask=mask,sha=sha,loss=hist)
    print('finished',i,len(hist))
if __name__=='__main__':
    verify()
    run(*map(int,sys.argv[1:]))
