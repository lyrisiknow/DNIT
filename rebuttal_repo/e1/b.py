import os,sys,json,hashlib
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'section3'))
from run import base, simulate, ci, design, torch, np, p0
torch.set_num_threads(1)

def save(path,**fields):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**fields)
    tmp.replace(path)

def fit(i,r):
    name=f'medium_{i:02}_{r}'
    src=base/'runs'/name
    dest=here/'runs'/name
    dest.mkdir(exist_ok=True)
    inp=src/'inputs.npz'
    digest=hashlib.sha256(inp.read_bytes()).hexdigest()
    with np.load(inp) as f:
        c,prob,x,seeds,mask=[f[k] for k in ('C','prob','S','seeds','mask')]
    for a,b in zip((c,prob,x,seeds),simulate('medium',i,design['ratios'][r])):
        np.testing.assert_array_equal(a,b)
    torch.manual_seed(21021+i)
    np.testing.assert_array_equal(mask,p0.prune(x)[0])
    print(name,'verified',digest,flush=True)
    n=len(c)
    def fresh(reg):
        return ci.LatentSeedInferenceIC(n,x,c if reg else [None]*n,
                                        design['gamma'] if reg else 0.,design['lambda'],mask)
    def train(model,stage,steps):
        ci._optimize_stage(model,steps,design['lr'],100,1e-5,stage,False)
        hist=model.history[stage]
        print(name,stage,len(hist)-1,hist[-1],flush=True)
        return hist
    first=fresh(False)
    path=dest/'stage1.npz'
    if not path.exists():
        hist=train(first,'stage1',500)
        old=json.loads((src/'done.json').read_text())['stage1']
        np.testing.assert_allclose(hist[:len(old)],old,rtol=1e-6)
        first.freeze_seeds_and_compute_ipw()
        save(path,theta=first.A_param.detach().numpy(),rho=first.seed_responsibilities.numpy(),
             loss=hist,mask=mask,sha256=digest)
    with np.load(path) as f:
        assert str(f['sha256'])==digest
        first.A_param.data.copy_(torch.from_numpy(f['theta']))
        rho=torch.from_numpy(f['rho'])
    for key in ('ComInf','NoReg'):
        path=dest/(key+'.npz')
        if path.exists():continue
        model=fresh(key=='ComInf')
        model.A_param.data.copy_(first.A_param.detach())
        model.freeze_seeds_and_compute_ipw()
        assert torch.equal(model.seed_responsibilities,rho)
        hist=train(model,'stage2',10000)
        save(path,A=model._get_prob_matrix().detach().numpy(),loss=hist,sha256=digest,mask=mask)
if __name__=='__main__':
    j=int(sys.argv[1])
    fit(j//2,2*(j%2))
