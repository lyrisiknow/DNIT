from pathlib import Path
import os,sys,hashlib,inspect,time
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
base=Path(__file__).resolve().parent
root=base.parent
sys.path.insert(0,str(root/'section3'))
from run import np,p0,ci,torch,simulate
from multiprocessing import get_context
torch.set_num_threads(1)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,**values):
    tmp=path.with_suffix('.new.npz')
    np.savez_compressed(tmp,**values)
    tmp.replace(path)
def extend(x,seeds,p,m,seed):
    if m<=len(x):return x[:m],seeds[:m]
    rng=np.random.default_rng(seed)
    extra=rng.integers(len(p),size=m-len(x))
    u,v=np.where(p>0)
    probs=p[u,v]
    new=np.zeros((len(extra),len(p)),np.uint8)
    for row,k in zip(new,extra):
        live=rng.random(len(u))<probs
        a,b=u[live],v[live]
        row[k]=1
        while True:
            hit=b[row[a]>0]
            if row[hit].all():break
            row[hit]=1
    return np.concatenate([x,new]),np.r_[seeds,extra]
def inputs(kind,i,m,r):
    d=base/'runs'/f'{kind}_{i}_{m}_{r}'
    d.mkdir(exist_ok=True)
    dest=d/'inputs.npz'
    if not dest.exists():
        mast=kind=='mast'
        src=root/(f'section4/runs/mast_{i}.npz' if mast else f'section3/runs/medium_{i:02}_{r}/inputs.npz')
        with np.load(src) as f:c,p,x,seeds=[f[k] for k in ('C','prob','S','seeds')]
        if not mast:
            for a,b in zip((c,p,x,seeds),simulate('medium',i,[2,1.5,1,.5][r])):
                np.testing.assert_array_equal(a,b)
        seed=(181000 if mast else 182000)+i
        x,seeds=extend(x,seeds,p,m,seed)
        assert len(x)==m and x[np.arange(m),seeds].all()
        mask,tau=p0.prune(x)
        save(dest,C=c,prob=p,S=x,seeds=seeds,mask=mask,tau=tau,source_sha=digest(src),extension_seed=seed)
    return d

def optimize(model,tag,cap,d,sha):
    # The same optimizer and stopping logic as ComInf._optimize_stage, with restart snapshots.
    ck=d/(tag+'.pt')
    opt=torch.optim.Adam(model.parameters(),lr=.01)
    first=tag.startswith('stage1')
    objective=model.seed_loss if first else model.forward
    monitor=model.marginalized_composite_loss if first else model.forward
    if ck.exists():
        state=torch.load(ck,weights_only=True,map_location='cpu')
        assert state['sha']==sha
        opt.load_state_dict(state['opt'])
        model.A_param.data.copy_(state['current'])
        hist,best,theta,ref,stale=[state[k] for k in ('hist','best','theta','ref','stale')]
    else:
        with torch.no_grad():best=ref=float(monitor())
        theta=model.A_param.detach().clone()
        hist=[best]
        stale=0
    cached=None
    for j in range(len(hist),cap+1):
        if first:model.update_seed_responsibilities()
        opt.zero_grad()
        loss=objective() if cached is None else cached
        if not torch.isfinite(loss):raise FloatingPointError
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if first:
            with torch.no_grad():v=float(monitor())
        else:
            # Stage II monitor and next step objective are identical (frozen responsibilities).
            cached=monitor()
            v=float(cached.detach())
        assert np.isfinite(v)
        hist.append(v)
        if v<best:best,theta=v,model.A_param.detach().clone()
        if v<ref-1e-5:ref,stale=v,0
        else:stale+=1
        if stale>=100:break
        if j%250==0:
            tmp=ck.with_suffix('.new')
            torch.save(dict(sha=sha,current=model.A_param.detach(),opt=opt.state_dict(),hist=hist,
                            best=best,theta=theta,ref=ref,stale=stale),tmp)
            tmp.replace(ck)
            print(d.name,tag,j,v,flush=True)
    model.A_param.data.copy_(theta)
    return hist

def job(task):
    kind,i,m,r,budget=task
    d=inputs(kind,i,m,r)
    cap=5000 if budget in ('post5000','random5000') else 10000
    path=d/(budget+'.npz')
    sha=digest(d/'inputs.npz')
    if path.exists():
        assert str(np.load(path)['sha'])==sha
        return
    with np.load(d/'inputs.npz') as f:x,c,mask=[f[k] for k in ('S','C','mask')]
    torch.manual_seed(21021+i)
    model=ci.LatentSeedInferenceIC(len(c),x,c,.1,.001,mask)
    short=budget=='short'
    tag='stage1_short' if short else 'stage1'
    stage=d/(tag+'.npz')
    if not stage.exists():
        if kind=='lfr' and m==1500 and not short:
            src=root/f'e1/runs/medium_{i:02}_0'
            orig=root/f'section3/runs/medium_{i:02}_0/inputs.npz'
            with np.load(orig) as f,np.load(src/'stage1.npz') as a:
                for k in ('S','C','mask','seeds','prob'):np.testing.assert_array_equal(f[k],np.load(d/'inputs.npz')[k])
                assert str(a['sha256'])==digest(orig)
                save(stage,theta=a['theta'],rho=a['rho'],loss=a['loss'],sha=sha)
            with np.load(src/'ComInf.npz') as f:
                assert str(f['sha256'])==digest(orig)
                save(d/'long.npz',A=f['A'],loss=f['loss'],sha=sha)
        else:
            h=optimize(model,tag,50 if short else 500,d,sha)
            model.update_seed_responsibilities()
            save(stage,sha=sha,theta=model.A_param.detach().numpy(),rho=model.seed_responsibilities.numpy(),loss=h)
        (d/(tag+'.pt')).unlink(missing_ok=True)
    with np.load(stage) as f:
        assert str(f['sha'])==sha
        model.A_param.data.copy_(torch.from_numpy(f['theta']))
        rho=f['rho']
    chosen=np.array([],int)
    if budget in ('random','random5000'):
        chosen=(np.random.default_rng(41000+i).random(x.shape)*x).argmax(1)
        assert x[np.arange(m),chosen].all()
        model.seed_responsibilities.zero_()
        model.seed_responsibilities[torch.arange(m),torch.from_numpy(chosen)]=1.
        model.update_seed_responsibilities=lambda:model.seed_responsibilities
    model.freeze_seeds_and_compute_ipw()
    if budget not in ('random','random5000'):np.testing.assert_array_equal(rho,model.seed_responsibilities.numpy())
    h=optimize(model,budget,100 if short else cap,d,sha)
    a=model._get_prob_matrix().detach().numpy()
    assert np.isfinite(a).all() and not a[~mask].any()
    save(path,A=a,loss=h,sha=sha,chosen=chosen,freq=model.activation_frequency.numpy(),ipw=model.ipw_weights.numpy())
    (d/(budget+'.pt')).unlink(missing_ok=True)
    print('done',d.name,budget,len(h)-1,flush=True)
def jobs(key):
    if key=='q1':return [('lfr',i,1000,0,b) for b in ['short','long'] for i in range(10)]
    if key=='ratios':return [('lfr',i,1000,r,'short') for r in (1,2,3) for i in range(10)]
    if key=='mast':return [('mast',i,m,0,'long') for m in (500,1000,1500,2000,2500) for i in range(3)]
    if key=='seeds':return [('lfr',i,m,0,'random' if m in (1000,1500) else 'both') for m in (500,1000,1500,2000,2500) for i in range(10)]
    raise ValueError(key)
def work(t):
    if t[-1]=='both':
        for k in ['long','random']:job(t[:-1]+(k,))
    else:job(t)
if __name__=='__main__':
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    with get_context('fork').Pool(int(sys.argv[2])) as pool:
        pool.map(work,jobs(sys.argv[1]),chunksize=1)
